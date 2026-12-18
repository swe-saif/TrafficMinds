// TrafficMinds - CUDA version (GPU vehicles + OpenMP junctions on the CPU).
//
// Per step:
//   GPU  vehicle kernel, one thread per vehicle: Nagel-Schreckenberg speed + position
//   GPU  clear + set kernels: write the new positions into the road cells
//   copy road cells GPU -> CPU (pinned memory)
//   CPU  phase_queues + phase_junctions (OpenMP, same code as tm_omp)
//   copy back only what the junctions changed: the first/last cell of roads that changed,
//        and the cars that crossed, departed or finished, in ONE asynchronous copy from
//        pinned memory followed by ONE kernel (no extra synchronisation)
//
// Kernels only visit the window of cars that can be on the road (see update_window).
//
// The result must match tm_serial bit for bit (same checksum).
//
// No GPU? Build the emulation target (`make cuda-emu`): the same file compiled with a normal
// C++ compiler, where every "kernel" is a CPU loop. It tests all the host-side logic.
#include <algorithm>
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
static void* hmalloc(size_t b) { return std::malloc(b ? b : 1); }
static void hfree(void* p) { std::free(p); }
static void h2d_async(void* d, const void* h, size_t b) { h2d(d, h, b); }
using Event = double;                       // kernels run synchronously: wall clock is exact
static void ev_create(Event* e) { *e = 0; }
static void ev_destroy(Event) {}
static void ev_record(Event& e) { e = now_seconds(); }
static double ev_seconds(const Event& a, const Event& b) { return b - a; }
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
static void* hmalloc(size_t b) { void* p = nullptr; CK(cudaMallocHost(&p, b ? b : 1)); return p; }
static void hfree(void* p) { cudaFreeHost(p); }
static void h2d_async(void* d, const void* h, size_t b) {
    if (b) CK(cudaMemcpyAsync(d, h, b, cudaMemcpyHostToDevice, 0));
}
using Event = cudaEvent_t;
static void ev_create(Event* e) { CK(cudaEventCreate(e)); }
static void ev_destroy(Event e) { cudaEventDestroy(e); }
static void ev_record(Event& e) { CK(cudaEventRecord(e, 0)); }
static double ev_seconds(const Event& a, const Event& b) {   // both events must have completed
    float ms = 0;
    CK(cudaEventElapsedTime(&ms, a, b));
    return ms * 1e-3;
}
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
    int* updates = nullptr;   // nc (cell index, value) pairs, then np (vehicle, edge, state) triples
};

template <class T> T* alloc_copy(const std::vector<T>& h) {
    T* d = static_cast<T*>(dmalloc(h.size() * sizeof(T)));
    h2d(d, h.data(), h.size() * sizeof(T));
    return d;
}

// One time step of the vehicles on the GPU (same rules as phase_vehicles/phase_occupancy).
void gpu_vehicles(const Simulation& s, Gpu& g) {
    const int n = s.win_hi - s.win_lo, first = s.win_lo;
    const int L = s.net.L, vmax = s.cfg.vmax, t = s.t;
    const float p = static_cast<float>(s.cfg.p_slow);
    const uint64_t seed = s.cfg.seed;
    int* occ = g.occ;
    int* edge = g.edge;
    int* cell = g.cell;
    int* speed = g.speed;
    int* new_cell = g.new_cell;
    int* wait = g.wait;
    const uint8_t* state = g.state;

    gpu_for(n, [=] TM_DEV(int k) {
        const int i = first + k;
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
    gpu_for(n, [=] TM_DEV(int k) {
        const int i = first + k;
        if (state[i] == ACTIVE && new_cell[i] != cell[i]) occ[static_cast<size_t>(edge[i]) * L + cell[i]] = -1;
    });
    gpu_for(n, [=] TM_DEV(int k) {
        const int i = first + k;
        if (state[i] == ACTIVE && new_cell[i] != cell[i]) {
            occ[static_cast<size_t>(edge[i]) * L + new_cell[i]] = i;
            cell[i] = new_cell[i];
        }
    });
}

// Junction results -> GPU: one async copy of the pinned buffer, one kernel. No sync needed:
// the next step's kernels run after it in the same stream.
void gpu_apply(Gpu& g, const int* host_buf, int nc, int np) {
    if (nc == 0 && np == 0) return;
    h2d_async(g.updates, host_buf, (2 * static_cast<size_t>(nc) + 3 * static_cast<size_t>(np)) * sizeof(int));
    int* occ = g.occ;
    const int* ch = g.updates;
    const int* pa = g.updates + 2 * nc;
    int* edge = g.edge;
    int* cell = g.cell;
    int* speed = g.speed;
    int* new_cell = g.new_cell;
    uint8_t* state = g.state;
    gpu_for(nc > np ? nc : np, [=] TM_DEV(int k) {
        if (k < nc) occ[ch[2 * k]] = ch[2 * k + 1];
        if (k < np) {
            const int id = pa[3 * k];
            const int st = pa[3 * k + 2];
            state[id] = static_cast<uint8_t>(st);
            if (st == ACTIVE) {             // crossed into / departed onto road pa[3k+1]
                edge[id] = pa[3 * k + 1];
                cell[id] = 0;
                new_cell[id] = 0;
                speed[id] = 0;
            }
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
    std::vector<int> before(bidx.size()), pbuf(3 * bidx.size());
    int* upd = static_cast<int*>(hmalloc(5 * bidx.size() * sizeof(int)));   // pinned

    Gpu g;
    g.occ = alloc_copy(sim.occ);
    g.edge = alloc_copy(v.edge);
    g.cell = alloc_copy(v.cell);
    g.speed = alloc_copy(v.speed);
    g.new_cell = alloc_copy(v.new_cell);
    g.wait = alloc_copy(v.wait);
    g.state = alloc_copy(v.state);
    g.updates = static_cast<int*>(dmalloc(5 * bidx.size() * sizeof(int)));
    const size_t occ_bytes = sim.occ.size() * sizeof(int);
    pin(sim.occ.data(), occ_bytes);

    Event k0, k1, u0, u1;
    ev_create(&k0); ev_create(&k1); ev_create(&u0); ev_create(&u1);
    bool pending_update = false;
    double t_kernels = 0, t_down = 0, t_up = 0, t_host = 0;
    dsync();
    const double t0 = now_seconds();
    for (int t = 0; t < cfg.duration; ++t) {
        update_window(sim);
        ev_record(k0);
        gpu_vehicles(sim, g);
        ev_record(k1);
        const double a = now_seconds();
        d2h(sim.occ.data(), g.occ, occ_bytes);   // blocking: waits for the update + kernels, then copies
        const double b = now_seconds();
        const double kern = ev_seconds(k0, k1);
        const double upd_gpu = pending_update ? ev_seconds(u0, u1) : 0.0;
        t_kernels += kern;
        t_up += upd_gpu;
        t_down += std::max(0.0, (b - a) - (kern + upd_gpu)) ;
#ifdef TM_EMULATE_GPU
        t_down = 0;  // emulation: "copies" are memcpy, kernels already counted
#endif
        phase_queues(sim);
        const double c = now_seconds();
        const int nb = static_cast<int>(bidx.size());
#pragma omp parallel for schedule(static)
        for (int k = 0; k < nb; ++k) before[k] = sim.occ[bidx[k]];
        phase_junctions(sim);
        const double d = now_seconds();

        // What did the junctions change?  cells -> upd[0..2nc), cars -> pbuf. Each thread
        // collects its own part, then reserves space with an atomic counter (order does not
        // matter: every cell and every car appears at most once).
        int nc = 0, np = 0;
#pragma omp parallel
        {
            std::vector<int> lc, lp;
#pragma omp for schedule(static) nowait
            for (int k = 0; k < nb; ++k) {
                const int now = sim.occ[bidx[k]];
                if (now == before[k]) continue;
                lc.push_back(bidx[k]);
                lc.push_back(now);
                if (bidx[k] % L == 0) {                   // first cell: a car entered this road
                    if (now != -1) lp.insert(lp.end(), {now, bidx[k] / L, ACTIVE});
                } else if (before[k] != -1 && v.state[before[k]] == DONE) {  // last cell: car left the city
                    lp.insert(lp.end(), {before[k], -1, DONE});
                }
            }
            int oc, op;
            const int mc = static_cast<int>(lc.size() / 2), mp = static_cast<int>(lp.size() / 3);
#pragma omp atomic capture
            { oc = nc; nc += mc; }
#pragma omp atomic capture
            { op = np; np += mp; }
            std::copy(lc.begin(), lc.end(), upd + 2 * oc);
            std::copy(lp.begin(), lp.end(), pbuf.begin() + 3 * op);
        }
        std::copy(pbuf.begin(), pbuf.begin() + 3 * np, upd + 2 * nc);
        ev_record(u0);
        gpu_apply(g, upd, nc, np);
        ev_record(u1);
        pending_update = true;
        const double e = now_seconds();

        sim.times.queues += c - b;
        sim.times.junctions += d - c;
        t_host += e - d;
        ++sim.t;
        if (!cfg.quiet && sim.t % 600 == 0)
            std::printf("  t=%5d s  driving=%lld  done=%lld  wall=%.2f s\n", sim.t,
                        sim.cnt.inserted - sim.cnt.completed, sim.cnt.completed, now_seconds() - t0);
    }
    dsync();
    if (pending_update) t_up += ev_seconds(u0, u1);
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
    std::printf("cuda        kernels %.3f s | cells GPU->CPU %.3f s | updates CPU->GPU %.3f s | find changes %.3f s\n",
                t_kernels, t_down, t_up, t_host);
    if (!cfg.csv_out.empty()) append_csv(sim, sum, "cuda", threads, sim_seconds);

    unpin(sim.occ.data());
    hfree(upd);
    ev_destroy(k0); ev_destroy(k1); ev_destroy(u0); ev_destroy(u1);
    for (void* p : {static_cast<void*>(g.occ), static_cast<void*>(g.edge), static_cast<void*>(g.cell),
                    static_cast<void*>(g.speed), static_cast<void*>(g.new_cell), static_cast<void*>(g.wait),
                    static_cast<void*>(g.state), static_cast<void*>(g.updates)})
        dfree(p);
    return 0;
}
