// TrafficMinds - CUDA version (GPU vehicles + OpenMP junctions on the CPU).
//
// Per step:
//   GPU  vehicle kernel, one thread per vehicle: Nagel-Schreckenberg speed + position
//   GPU  clear + set kernels: write the new positions into the road cells
//   copy road cells GPU -> CPU (pinned memory)
//   CPU  phase_queues + phase_junctions (OpenMP, same code as tm_omp)
//   copy back only what the junctions changed: the first/last cell of roads that changed,
//        and the cars that crossed, departed or finished (small "patch" lists)
//
// The result must match tm_serial bit for bit (same checksum).
//
// No GPU? Build the emulation target (`make cuda-emu`): the same file compiled with a normal
// C++ compiler, where every "kernel" is a CPU loop. It tests all the host-side logic.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "tm/config.h"
#include "tm/rng.h"
#include "tm/sim.h"
#include "tm/timer.h"

using namespace tmind;

// ---------------------------------------------------------------- device layer
#ifdef TM_EMULATE_GPU
#include <cstring>
#define TM_DEV
template <class F> void gpu_for(int n, F f) { for (int i = 0; i < n; ++i) f(i); }
static void* dmalloc(size_t b) { return std::malloc(b ? b : 1); }
static void dfree(void* p) { std::free(p); }
static void h2d(void* d, const void* h, size_t b) { if (b) std::memcpy(d, h, b); }
static void d2h(void* h, const void* d, size_t b) { if (b) std::memcpy(h, d, b); }
static void dsync() {}
static void pin(void*, size_t) {}
static void unpin(void*) {}
static std::string device_name() { return "CPU emulation (no GPU)"; }
#else
#include <cuda_runtime.h>
#define TM_DEV __device__
#define CK(call)                                                                              \
    do {                                                                                      \
        cudaError_t e_ = (call);                                                              \
        if (e_ != cudaSuccess) {                                                              \
            std::fprintf(stderr, "CUDA error: %s (%s:%d)\n", cudaGetErrorString(e_), __FILE__, \
                         __LINE__);                                                           \
            std::exit(1);                                                                     \
        }                                                                                     \
    } while (0)
template <class F> __global__ void kfor(int n, F f) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) f(i);
}
template <class F> void gpu_for(int n, F f) {
    if (n <= 0) return;
    constexpr int B = 256;
    kfor<<<(n + B - 1) / B, B>>>(n, f);
    CK(cudaGetLastError());
}
static void* dmalloc(size_t b) { void* p = nullptr; CK(cudaMalloc(&p, b ? b : 1)); return p; }
static void dfree(void* p) { cudaFree(p); }
static void h2d(void* d, const void* h, size_t b) { if (b) CK(cudaMemcpy(d, h, b, cudaMemcpyHostToDevice)); }
static void d2h(void* h, const void* d, size_t b) { if (b) CK(cudaMemcpy(h, d, b, cudaMemcpyDeviceToHost)); }
static void dsync() { CK(cudaDeviceSynchronize()); }
static void pin(void* p, size_t b) { if (b) CK(cudaHostRegister(p, b, cudaHostRegisterDefault)); }
static void unpin(void* p) { cudaHostUnregister(p); }
static std::string device_name() {
    int dev = 0;
    CK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, dev));
    char info[96];
    std::snprintf(info, sizeof info, " (sm_%d%d, %d SMs, %.1f GB)", prop.major, prop.minor,
                  prop.multiProcessorCount, prop.totalGlobalMem / 1073741824.0);
    return std::string(prop.name) + info;
}
#endif

namespace {

struct Gpu {
    int *occ = nullptr, *edge = nullptr, *cell = nullptr, *speed = nullptr, *new_cell = nullptr, *wait = nullptr;
    uint8_t* state = nullptr;
    int* changes = nullptr;   // (cell index, value) pairs
    int* patches = nullptr;   // (vehicle, edge, state) triples
};

template <class T> T* alloc_copy(const std::vector<T>& h) {
    T* d = static_cast<T*>(dmalloc(h.size() * sizeof(T)));
    h2d(d, h.data(), h.size() * sizeof(T));
    return d;
}

// One time step of the vehicles on the GPU (same rules as phase_vehicles/phase_occupancy).
void gpu_vehicles(const Simulation& s, Gpu& g) {
    const int n = s.veh.n, L = s.net.L, vmax = s.cfg.vmax, t = s.t;
    const float p = static_cast<float>(s.cfg.p_slow);
    const uint64_t seed = s.cfg.seed;
    int* occ = g.occ;
    int* edge = g.edge;
    int* cell = g.cell;
    int* speed = g.speed;
    int* new_cell = g.new_cell;
    int* wait = g.wait;
    const uint8_t* state = g.state;

    gpu_for(n, [=] TM_DEV(int i) {
        if (state[i] != ACTIVE) return;
        const int c = cell[i];
        int sp = speed[i] + 1;
        if (sp > vmax) sp = vmax;
        if (sp > L - 1 - c) sp = L - 1 - c;
        const int* road = occ + static_cast<size_t>(edge[i]) * L;
        for (int k = 1; k <= sp; ++k)
            if (road[c + k] != -1) { sp = k - 1; break; }
        if (sp > 0 && uniform01(seed, static_cast<uint32_t>(i), static_cast<uint32_t>(t)) < p) --sp;
        speed[i] = sp;
        new_cell[i] = c + sp;
        if (sp == 0) ++wait[i];
    });
    gpu_for(n, [=] TM_DEV(int i) {
        if (state[i] == ACTIVE && new_cell[i] != cell[i]) occ[static_cast<size_t>(edge[i]) * L + cell[i]] = -1;
    });
    gpu_for(n, [=] TM_DEV(int i) {
        if (state[i] == ACTIVE && new_cell[i] != cell[i]) {
            occ[static_cast<size_t>(edge[i]) * L + new_cell[i]] = i;
            cell[i] = new_cell[i];
        }
    });
}

void gpu_apply(Gpu& g, const std::vector<int>& changes, const std::vector<int>& patches) {
    const int nc = static_cast<int>(changes.size() / 2), np = static_cast<int>(patches.size() / 3);
    h2d(g.changes, changes.data(), changes.size() * sizeof(int));
    h2d(g.patches, patches.data(), patches.size() * sizeof(int));
    int* occ = g.occ;
    const int* ch = g.changes;
    const int* pa = g.patches;
    int* edge = g.edge;
    int* cell = g.cell;
    int* speed = g.speed;
    int* new_cell = g.new_cell;
    uint8_t* state = g.state;
    gpu_for(nc, [=] TM_DEV(int k) { occ[ch[2 * k]] = ch[2 * k + 1]; });
    gpu_for(np, [=] TM_DEV(int k) {
        const int id = pa[3 * k];
        const int st = pa[3 * k + 2];
        state[id] = static_cast<uint8_t>(st);
        if (st == ACTIVE) {                 // crossed into / departed onto road pa[3k+1]
            edge[id] = pa[3 * k + 1];
            cell[id] = 0;
            new_cell[id] = 0;
            speed[id] = 0;
        }
    });
}

} // namespace

int main(int argc, char** argv) {
    Config cfg;
    if (!parse_args(argc, argv, cfg)) return 1;

    int threads = 1;
#ifdef _OPENMP
    if (cfg.threads > 0) omp_set_num_threads(cfg.threads);
    omp_sched_t kind = cfg.schedule == "dynamic" ? omp_sched_dynamic
                     : cfg.schedule == "guided" ? omp_sched_guided : omp_sched_static;
    omp_set_schedule(kind, cfg.chunk);
    threads = omp_get_max_threads();
#endif

    Simulation sim;
    try {
        init_simulation(sim, cfg);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    const std::string gpu_name = device_name();   // also creates the CUDA context outside the timing
    if (!cfg.quiet)
        std::printf("TrafficMinds cuda on %s: %dx%d grid, %d vehicles, %d s, %d CPU thread(s)\n",
                    gpu_name.c_str(), cfg.rows, cfg.cols, sim.veh.n, cfg.duration, threads);

    const int L = sim.net.L;
    Vehicles& v = sim.veh;

    // Junction cells: first and last cell of every road. Only these change on the CPU.
    std::vector<int> bidx;
    for (int e = 0; e < sim.net.num_edge_slots(); ++e)
        if (sim.net.edge_valid[e]) { bidx.push_back(e * L); bidx.push_back(e * L + L - 1); }
    std::vector<int> before(bidx.size()), changes, patches;
    changes.reserve(2 * bidx.size());
    patches.reserve(3 * bidx.size());

    Gpu g;
    g.occ = alloc_copy(sim.occ);
    g.edge = alloc_copy(v.edge);
    g.cell = alloc_copy(v.cell);
    g.speed = alloc_copy(v.speed);
    g.new_cell = alloc_copy(v.new_cell);
    g.wait = alloc_copy(v.wait);
    g.state = alloc_copy(v.state);
    g.changes = static_cast<int*>(dmalloc(2 * bidx.size() * sizeof(int)));
    g.patches = static_cast<int*>(dmalloc(3 * bidx.size() * sizeof(int)));
    const size_t occ_bytes = sim.occ.size() * sizeof(int);
    pin(sim.occ.data(), occ_bytes);

    double t_kernels = 0, t_down = 0, t_up = 0;
    dsync();
    const double t0 = now_seconds();
    for (int t = 0; t < cfg.duration; ++t) {
        const double a = now_seconds();
        gpu_vehicles(sim, g);
        dsync();
        const double b = now_seconds();
        d2h(sim.occ.data(), g.occ, occ_bytes);
        const double c = now_seconds();
        phase_queues(sim);
        const double d = now_seconds();
        for (size_t k = 0; k < bidx.size(); ++k) before[k] = sim.occ[bidx[k]];
        phase_junctions(sim);
        const double e = now_seconds();

        changes.clear();
        patches.clear();
        for (size_t k = 0; k < bidx.size(); ++k) {
            const int now = sim.occ[bidx[k]];
            if (now == before[k]) continue;
            changes.push_back(bidx[k]);
            changes.push_back(now);
            if (bidx[k] % L == 0) {                       // first cell: a car entered this road
                if (now != -1) patches.insert(patches.end(), {now, bidx[k] / L, ACTIVE});
            } else if (before[k] != -1 && v.state[before[k]] == DONE) {  // last cell: car left the city
                patches.insert(patches.end(), {before[k], -1, DONE});
            }
        }
        gpu_apply(g, changes, patches);
        dsync();
        const double f = now_seconds();

        t_kernels += b - a;
        t_down += c - b;
        sim.times.queues += d - c;
        sim.times.junctions += e - d;
        t_up += f - e;
        ++sim.t;
        if (!cfg.quiet && sim.t % 600 == 0)
            std::printf("  t=%5d s  driving=%lld  done=%lld  wall=%.2f s\n", sim.t,
                        sim.cnt.inserted - sim.cnt.completed, sim.cnt.completed, now_seconds() - t0);
    }
    const double sim_seconds = now_seconds() - t0;

    // Final vehicle state back to the CPU for the summary and checksum.
    d2h(v.edge.data(), g.edge, v.edge.size() * sizeof(int));
    d2h(v.cell.data(), g.cell, v.cell.size() * sizeof(int));
    d2h(v.speed.data(), g.speed, v.speed.size() * sizeof(int));
    d2h(v.wait.data(), g.wait, v.wait.size() * sizeof(int));
    sim.cnt.sum_wait = 0;                                  // the CPU copy of `wait` was stale during the run
    for (int i = 0; i < v.n; ++i)
        if (v.state[i] == DONE) sim.cnt.sum_wait += v.wait[i];

    sim.times.vehicles = t_kernels;
    sim.times.occupancy = 0;
    const Summary sum = summarize(sim);
    print_summary(sim, sum, "cuda", threads, sim_seconds);
    std::printf("cuda        kernels %.3f s | cells GPU->CPU %.3f s | changes CPU->GPU %.3f s\n", t_kernels,
                t_down, t_up);
    if (!cfg.csv_out.empty()) append_csv(sim, sum, "cuda", threads, sim_seconds);

    unpin(sim.occ.data());
    for (void* p : {static_cast<void*>(g.occ), static_cast<void*>(g.edge), static_cast<void*>(g.cell),
                    static_cast<void*>(g.speed), static_cast<void*>(g.new_cell), static_cast<void*>(g.wait),
                    static_cast<void*>(g.state), static_cast<void*>(g.changes), static_cast<void*>(g.patches)})
        dfree(p);
    return 0;
}
