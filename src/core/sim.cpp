// TrafficMinds - the simulation step.
//
// Every loop here is written so that iterations never write the same memory:
//   * phase_vehicles: vehicle i writes only its own fields and reads the old cells.
//   * phase_occupancy: two separate loops (clear old cells, then set new cells).
//   * phase_queues / phase_junctions: junction j touches only the last cell of its
//     incoming edges and the first cell of its outgoing edges (needs L >= 2).
// So the same code runs serially or with OpenMP and gives identical results.
#include "tm/sim.h"

#include <algorithm>
#include <cstdio>
#include <stdexcept>

#include "tm/demand.h"
#include "tm/rng.h"
#include "tm/timer.h"

namespace tmind {

void init_simulation(Simulation& s, const Config& cfg) {
    const double t0 = now_seconds();
    s.cfg = cfg;
    s.net = make_grid(cfg.rows, cfg.cols, cfg.edge_cells);
    const int J = s.net.num_junctions();
    const int slots = s.net.num_edge_slots();
    const int L = s.net.L;

    std::vector<Trip> trips = cfg.trips_file.empty() ? synthetic_trips(cfg, s.net)
                                                     : load_trips_csv(cfg.trips_file, s.net);
    // Number cars by departure time: the cars on the road then form a compact id window.
    std::stable_sort(trips.begin(), trips.end(),
                     [](const Trip& a, const Trip& b) { return a.depart < b.depart; });
    build_vehicles(trips, s.net, cfg.seed, s.veh);

    s.occ.assign(static_cast<size_t>(slots) * L, -1);
    s.queue.assign(slots, 0);

    // Departures grouped by origin junction (CSR), each group sorted by depart time.
    s.pend_off.assign(J + 1, 0);
    for (int i = 0; i < s.veh.n; ++i) ++s.pend_off[s.veh.origin[i] + 1];
    for (int j = 0; j < J; ++j) s.pend_off[j + 1] += s.pend_off[j];
    s.pend_ids.assign(s.veh.n, 0);
    std::vector<int> fill(s.pend_off.begin(), s.pend_off.end() - 1);
    for (int i = 0; i < s.veh.n; ++i) s.pend_ids[fill[s.veh.origin[i]]++] = i;
    for (int j = 0; j < J; ++j)
        std::stable_sort(s.pend_ids.begin() + s.pend_off[j], s.pend_ids.begin() + s.pend_off[j + 1],
                         [&](int a, int b) { return s.veh.depart[a] < s.veh.depart[b]; });
    s.pend_ptr.assign(s.pend_off.begin(), s.pend_off.end() - 1);

    // Neighbouring junctions start in opposite phases (checkerboard).
    s.sig.phase.assign(J, 0);
    s.sig.t_in_phase.assign(J, 0);
    for (int j = 0; j < J; ++j) s.sig.phase[j] = static_cast<uint8_t>(((j / cfg.cols) + (j % cfg.cols)) & 1);

    s.cnt = Counters{};
    s.times = PhaseTimes{};
    s.t = 0;
    s.win_lo = s.win_hi = 0;
    s.setup_seconds = now_seconds() - t0;
}

void update_window(Simulation& s) {
    const Vehicles& v = s.veh;
    while (s.win_hi < v.n && v.depart[s.win_hi] <= s.t) ++s.win_hi;
    while (s.win_lo < s.win_hi && v.state[s.win_lo] == DONE) ++s.win_lo;
}

// 1. Nagel-Schreckenberg update: accelerate, keep the gap, random slow-down.
//    Vehicles stop at the last cell of a road; crossing is done by the junction.
void phase_vehicles(Simulation& s, const int* ids, int count) {
    Vehicles& v = s.veh;
    const int n = ids ? count : s.win_hi - s.win_lo, first = s.win_lo;
    const int L = s.net.L, vmax = s.cfg.vmax, t = s.t;
    const float p = static_cast<float>(s.cfg.p_slow);
    const uint64_t seed = s.cfg.seed;
    const int* occ = s.occ.data();
    const uint8_t* state = v.state.data();
    const int* edge = v.edge.data();
    const int* cell = v.cell.data();
    int* speed = v.speed.data();
    int* new_cell = v.new_cell.data();
    int* wait = v.wait.data();

#pragma omp parallel for schedule(static)
    for (int k = 0; k < n; ++k) {
        const int i = ids ? ids[k] : first + k;
        if (state[i] != ACTIVE) continue;
        const int c = cell[i];
        int sp = speed[i] + 1;
        if (sp > vmax) sp = vmax;
        if (sp > L - 1 - c) sp = L - 1 - c;               // stop line at the end of the road
        const int* road = occ + static_cast<size_t>(edge[i]) * L;
        for (int k = 1; k <= sp; ++k)
            if (road[c + k] != -1) { sp = k - 1; break; }   // car ahead
        if (sp > 0 && uniform01(seed, static_cast<uint32_t>(i), static_cast<uint32_t>(t)) < p) --sp;
        speed[i] = sp;
        new_cell[i] = c + sp;
        if (sp == 0) ++wait[i];
    }
}

// 2. Move vehicles in the cell array: clear every old cell first, then set the new ones.
void phase_occupancy(Simulation& s, const int* ids, int count) {
    Vehicles& v = s.veh;
    const int n = ids ? count : s.win_hi - s.win_lo, first = s.win_lo, L = s.net.L;
    int* occ = s.occ.data();
    const uint8_t* state = v.state.data();
    const int* edge = v.edge.data();
    int* cell = v.cell.data();
    const int* new_cell = v.new_cell.data();

#pragma omp parallel for schedule(static)
    for (int k = 0; k < n; ++k) {
        const int i = ids ? ids[k] : first + k;
        if (state[i] == ACTIVE && new_cell[i] != cell[i])
            occ[static_cast<size_t>(edge[i]) * L + cell[i]] = -1;
    }

#pragma omp parallel for schedule(static)
    for (int k = 0; k < n; ++k) {
        const int i = ids ? ids[k] : first + k;
        if (state[i] == ACTIVE && new_cell[i] != cell[i]) {
            occ[static_cast<size_t>(edge[i]) * L + new_cell[i]] = i;
            cell[i] = new_cell[i];
        }
    }
}

// 3. Queue length on each incoming road = cars standing back-to-back from the stop line.
//    Work per junction grows with congestion, so static vs dynamic schedule matters here.
void phase_queues(Simulation& s, const int* junctions, int count) {
    const Network& net = s.net;
    const int J = junctions ? count : net.num_junctions(), L = net.L;
    const int* occ = s.occ.data();
    int* queue = s.queue.data();

#pragma omp parallel for schedule(runtime)
    for (int k = 0; k < J; ++k) {
        const int j = junctions ? junctions[k] : k;
        for (int d = 0; d < 4; ++d) {
            const int e = net.in_edge(j, d);
            if (e < 0) continue;
            const int* road = occ + static_cast<size_t>(e) * L;
            int q = 0;
            for (int c = L - 1; c >= 0 && road[c] != -1; --c) ++q;
            queue[e] = q;
        }
    }
}

// 4. Per junction: choose the signal phase, let cars cross or finish, release departures.
void phase_junctions(Simulation& s, const int* junctions, int count) {
    const Network& net = s.net;
    Vehicles& v = s.veh;
    const int J = junctions ? count : net.num_junctions(), L = net.L, t = s.t;
    const bool fixed = s.cfg.signal == SignalMode::Fixed;
    const int fixed_green = s.cfg.fixed_green, min_green = s.cfg.min_green;
    int* occ = s.occ.data();
    const int* queue = s.queue.data();
    uint8_t* phase = s.sig.phase.data();
    int* t_in = s.sig.t_in_phase.data();
    int* pend_ptr = s.pend_ptr.data();
    const int* pend_off = s.pend_off.data();
    const int* pend_ids = s.pend_ids.data();
    const int* route_edges = v.route_edges.data();

    long long done = 0, travel = 0, waited = 0, inserted = 0, switches = 0;

#pragma omp parallel for schedule(runtime) reduction(+ : done, travel, waited, inserted, switches)
    for (int k = 0; k < J; ++k) {
        const int j = junctions ? junctions[k] : k;
        // --- signal plan ---
        int ph = phase[j];
        int tip = ++t_in[j];
        bool sw = false;
        if (fixed) {
            sw = tip >= fixed_green;
        } else if (tip >= min_green) {
            // Max-pressure: pressure of a phase = queued cars waiting for it - cars queued downstream.
            int pressure[2] = {0, 0};
            for (int d = 0; d < 4; ++d) {
                const int in = net.in_edge(j, d);
                const int out = net.out_edge(j, d);
                if (in >= 0) pressure[dir_group(d)] += queue[in];
                if (out >= 0) pressure[dir_group(d)] -= queue[out];
            }
            sw = pressure[ph ^ 1] > pressure[ph];
        }
        if (sw) { ph ^= 1; tip = 0; ++switches; }
        phase[j] = static_cast<uint8_t>(ph);
        t_in[j] = tip;

        // --- crossings: the car at the stop line of each incoming road ---
        for (int d = 0; d < 4; ++d) {
            const int in = net.in_edge(j, d);
            if (in < 0) continue;
            int& head = occ[static_cast<size_t>(in) * L + L - 1];
            const int h = head;
            if (h < 0) continue;
            if (v.route_pos[h] == v.route_len[h] - 1) {      // arrived at destination
                head = -1;
                v.state[h] = DONE;
                v.finish[h] = t;
                ++done;
                travel += t - v.depart[h];
                waited += v.wait[h];
                continue;
            }
            if (dir_group(d) != ph) continue;                // red light
            const int next = route_edges[v.route_off[h] + v.route_pos[h] + 1];
            int& entry = occ[static_cast<size_t>(next) * L];
            if (entry != -1) continue;                       // next road is blocked
            head = -1;
            entry = h;
            v.edge[h] = next;
            v.cell[h] = 0;
            v.speed[h] = 0;
            ++v.route_pos[h];
        }

        // --- departures from this junction ---
        int& ptr = pend_ptr[j];
        const int end = pend_off[j + 1];
        while (ptr < end) {
            const int id = pend_ids[ptr];
            if (v.depart[id] > t) break;
            const int first = route_edges[v.route_off[id]];
            int& entry = occ[static_cast<size_t>(first) * L];
            if (entry != -1) break;                          // wait until the road has space
            entry = id;
            v.edge[id] = first;
            v.cell[id] = 0;
            v.speed[id] = 0;
            v.route_pos[id] = 0;
            v.state[id] = ACTIVE;
            ++ptr;
            ++inserted;
        }
    }

    s.cnt.completed += done;
    s.cnt.sum_travel += travel;
    s.cnt.sum_wait += waited;
    s.cnt.inserted += inserted;
    s.cnt.switches += switches;
}

void step(Simulation& s) {
    update_window(s);
    double a = now_seconds();
    phase_vehicles(s);
    double b = now_seconds();
    phase_occupancy(s);
    double c = now_seconds();
    phase_queues(s);
    double d = now_seconds();
    phase_junctions(s);
    double e = now_seconds();
    s.times.vehicles += b - a;
    s.times.occupancy += c - b;
    s.times.queues += d - c;
    s.times.junctions += e - d;
    ++s.t;
}

} // namespace tmind
