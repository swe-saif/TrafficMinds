// TrafficMinds - MPI version (optionally MPI + OpenMP inside each process).
//
// Zones: process r owns a strip of junction columns [col_lo[r], col_lo[r+1]).
// A road belongs to the zone of the junction it leads to, together with every car on it.
// Static data (grid, trips, routes) is built identically on every process; the moving
// state (cars, signals, departures) is updated only by its owner.
//
// One step:
//   1. move my cars                         (phase_vehicles / phase_occupancy on my list)
//   2. measure queues at my junctions       (phase_queues)
//   3. halo: for every border road that starts in my zone but belongs to a neighbour,
//      get its queue length and whether its first cell is free           (Isend/Irecv)
//   4. signals, crossings and departures at my junctions                  (phase_junctions)
//   5. cars that entered a neighbour's road are sent to that neighbour    (Isend/Probe/Recv)
//   6. every --rebalance steps: Allreduce the load per column; if one zone is too busy,
//      move border columns (cars + signal state) between zones           (Alltoallv)
//
// Because a junction only ever writes the first cell of its own outgoing roads, this gives
// exactly the same result as tm_serial: the final checksum must match.
#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <exception>
#include <map>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "tm/config.h"
#include "tm/sim.h"
#include "tm/timer.h"

using namespace tmind;

namespace {

constexpr int kTagHalo = 11;
constexpr int kTagCars = 12;
constexpr long long kJunctionWeight = 4;  // load of one junction, in "cars"

struct Zone {
    int rank = 0, size = 1;
    std::vector<int> col_lo;            // size + 1 column bounds
    std::vector<int> owner;             // owner rank of each junction
    std::vector<int> my_junctions;
    std::vector<int> mine;              // active cars on my roads
    std::vector<int> done_mine;         // cars that finished in my zone
    std::vector<int> nbrs;              // ranks I share border roads with
    std::map<int, std::vector<int>> out_roads;  // start in my zone, owned by rank q
    std::map<int, std::vector<int>> in_roads;   // owned by me, start in rank q's zone
    std::map<int, std::vector<int>> halo_occ0;  // first-cell value received for out_roads[q]
    int rebalances = 0;

    int road_owner(const Network& net, int e) const { return owner[net.edge_to(e)]; }
};

void build_zone(Zone& z, const Network& net, const std::vector<int>& bounds) {
    z.col_lo = bounds;
    const int J = net.num_junctions();
    z.owner.assign(J, 0);
    for (int j = 0; j < J; ++j) {
        const int c = j % net.cols;
        int r = 0;
        while (c >= bounds[r + 1]) ++r;
        z.owner[j] = r;
    }
    z.my_junctions.clear();
    z.out_roads.clear();
    z.in_roads.clear();
    z.halo_occ0.clear();
    for (int j = 0; j < J; ++j) {
        if (z.owner[j] != z.rank) continue;
        z.my_junctions.push_back(j);
        for (int d = 0; d < 4; ++d) {
            const int out = net.out_edge(j, d);
            if (out >= 0 && z.owner[net.edge_to(out)] != z.rank) z.out_roads[z.owner[net.edge_to(out)]].push_back(out);
            const int in = net.in_edge(j, d);
            if (in >= 0 && z.owner[Network::edge_from(in)] != z.rank) z.in_roads[z.owner[Network::edge_from(in)]].push_back(in);
        }
    }
    z.nbrs.clear();
    for (auto& kv : z.out_roads) { std::sort(kv.second.begin(), kv.second.end()); z.nbrs.push_back(kv.first); }
    for (auto& kv : z.in_roads) { std::sort(kv.second.begin(), kv.second.end()); z.nbrs.push_back(kv.first); }
    std::sort(z.nbrs.begin(), z.nbrs.end());
    z.nbrs.erase(std::unique(z.nbrs.begin(), z.nbrs.end()), z.nbrs.end());
    for (int q : z.nbrs) { z.out_roads[q]; z.in_roads[q]; }   // make sure both lists exist
}

// Step 3: neighbours tell me the queue and first cell of roads I may drive cars into.
void exchange_halo(Simulation& s, Zone& z) {
    const int L = s.net.L;
    const size_t m = z.nbrs.size();
    std::vector<std::vector<int>> sendb(m), recvb(m);
    std::vector<MPI_Request> req;
    req.reserve(2 * m);
    for (size_t k = 0; k < m; ++k) {
        const int q = z.nbrs[k];
        const auto& in = z.in_roads[q];
        sendb[k].resize(2 * in.size());
        for (size_t i = 0; i < in.size(); ++i) {
            sendb[k][2 * i] = s.queue[in[i]];
            sendb[k][2 * i + 1] = s.occ[static_cast<size_t>(in[i]) * L];
        }
        recvb[k].resize(2 * z.out_roads[q].size());
        req.emplace_back();
        MPI_Irecv(recvb[k].data(), static_cast<int>(recvb[k].size()), MPI_INT, q, kTagHalo, MPI_COMM_WORLD, &req.back());
        req.emplace_back();
        MPI_Isend(sendb[k].data(), static_cast<int>(sendb[k].size()), MPI_INT, q, kTagHalo, MPI_COMM_WORLD, &req.back());
    }
    MPI_Waitall(static_cast<int>(req.size()), req.data(), MPI_STATUSES_IGNORE);
    for (size_t k = 0; k < m; ++k) {
        const int q = z.nbrs[k];
        const auto& out = z.out_roads[q];
        auto& h = z.halo_occ0[q];
        h.resize(out.size());
        for (size_t i = 0; i < out.size(); ++i) {
            s.queue[out[i]] = recvb[k][2 * i];
            h[i] = recvb[k][2 * i + 1];
            s.occ[static_cast<size_t>(out[i]) * L] = h[i];  // junction code sees "free" or "blocked"
        }
    }
}

// Step 5: cars my junctions put on a neighbour's road go to that neighbour.
void exchange_cars(Simulation& s, Zone& z) {
    const int L = s.net.L;
    Vehicles& v = s.veh;
    const size_t m = z.nbrs.size();
    std::vector<std::vector<int>> sendb(m);
    std::vector<MPI_Request> req(m);
    for (size_t k = 0; k < m; ++k) {
        const int q = z.nbrs[k];
        const auto& out = z.out_roads[q];
        const auto& h = z.halo_occ0[q];
        for (size_t i = 0; i < out.size(); ++i) {
            int& c0 = s.occ[static_cast<size_t>(out[i]) * L];
            if (h[i] == -1 && c0 != -1) {
                const int id = c0;
                sendb[k].insert(sendb[k].end(), {id, out[i], v.route_pos[id], v.wait[id]});
            }
            c0 = -1;  // not my road: leave it clean
        }
        MPI_Isend(sendb[k].data(), static_cast<int>(sendb[k].size()), MPI_INT, q, kTagCars, MPI_COMM_WORLD, &req[k]);
    }
    std::vector<int> buf;
    for (size_t k = 0; k < m; ++k) {
        MPI_Status st;
        MPI_Probe(z.nbrs[k], kTagCars, MPI_COMM_WORLD, &st);
        int n = 0;
        MPI_Get_count(&st, MPI_INT, &n);
        buf.resize(n);
        MPI_Recv(buf.data(), n, MPI_INT, z.nbrs[k], kTagCars, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        for (int i = 0; i + 3 < n; i += 4) {
            const int id = buf[i], e = buf[i + 1];
            s.occ[static_cast<size_t>(e) * L] = id;
            v.edge[id] = e;
            v.cell[id] = 0;
            v.speed[id] = 0;
            v.route_pos[id] = buf[i + 2];
            v.wait[id] = buf[i + 3];
            v.state[id] = ACTIVE;
            z.mine.push_back(id);
        }
    }
    MPI_Waitall(static_cast<int>(m), req.data(), MPI_STATUSES_IGNORE);
}

// Keep only cars still driving on my roads; remember finished ones; add new departures.
void refresh_mine(Simulation& s, Zone& z, const std::vector<int>& old_ptr) {
    Vehicles& v = s.veh;
    size_t w = 0;
    for (int id : z.mine) {
        if (v.state[id] == DONE) z.done_mine.push_back(id);
        else if (z.road_owner(s.net, v.edge[id]) == z.rank) z.mine[w++] = id;
    }
    z.mine.resize(w);
    for (size_t k = 0; k < z.my_junctions.size(); ++k) {
        const int j = z.my_junctions[k];
        for (int p = old_ptr[k]; p < s.pend_ptr[j]; ++p) {
            const int id = s.pend_ids[p];
            if (z.road_owner(s.net, v.edge[id]) == z.rank) z.mine.push_back(id);
        }
    }
}

// Step 6: dynamic load balancing by moving whole columns between neighbouring zones.
void rebalance(Simulation& s, Zone& z) {
    const Network& net = s.net;
    const int C = net.cols, P = z.size, L = net.L;
    Vehicles& v = s.veh;

    std::vector<long long> w(C, 0), load(C, 0);
    for (int id : z.mine) w[net.edge_to(v.edge[id]) % C] += 1;
    for (int c = z.col_lo[z.rank]; c < z.col_lo[z.rank + 1]; ++c) w[c] += kJunctionWeight * net.rows;
    MPI_Allreduce(w.data(), load.data(), C, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);

    std::vector<long long> pre(C + 1, 0);
    for (int c = 0; c < C; ++c) pre[c + 1] = pre[c] + load[c];
    const double avg = static_cast<double>(pre[C]) / P;
    auto max_load = [&](const std::vector<int>& b) {
        long long mx = 0;
        for (int r = 0; r < P; ++r) mx = std::max(mx, pre[b[r + 1]] - pre[b[r]]);
        return mx;
    };
    const long long cur = max_load(z.col_lo);
    if (cur <= s.cfg.rebalance_threshold * avg) return;

    std::vector<int> nb(P + 1, 0);
    nb[P] = C;
    for (int k = 1; k < P; ++k) {
        const double target = avg * k;
        int best = nb[k - 1] + 1;
        for (int b = nb[k - 1] + 1; b <= C - (P - k); ++b)
            if (std::fabs(pre[b] - target) < std::fabs(pre[best] - target)) best = b;
        nb[k] = best;
    }
    if (nb == z.col_lo || max_load(nb) >= cur) return;

    // Pack what leaves my zone: cars on roads that change owner, and junction state.
    auto new_owner_col = [&](int col) { int r = 0; while (col >= nb[r + 1]) ++r; return r; };
    std::vector<std::vector<int>> cars(P), juncs(P);
    size_t keep = 0;
    for (int id : z.mine) {
        const int dst = new_owner_col(net.edge_to(v.edge[id]) % C);
        if (dst == z.rank) { z.mine[keep++] = id; continue; }
        cars[dst].insert(cars[dst].end(), {id, v.edge[id], v.cell[id], v.speed[id], v.route_pos[id], v.wait[id]});
        s.occ[static_cast<size_t>(v.edge[id]) * L + v.cell[id]] = -1;
    }
    z.mine.resize(keep);
    for (int j : z.my_junctions) {
        const int dst = new_owner_col(j % C);
        if (dst != z.rank)
            juncs[dst].insert(juncs[dst].end(), {j, s.sig.phase[j], s.sig.t_in_phase[j], s.pend_ptr[j]});
    }

    std::vector<int> scount(P), rcount(P), sdisp(P), rdisp(P), sendb;
    for (int r = 0; r < P; ++r) {
        sdisp[r] = static_cast<int>(sendb.size());
        sendb.push_back(static_cast<int>(cars[r].size() / 6));
        sendb.insert(sendb.end(), cars[r].begin(), cars[r].end());
        sendb.push_back(static_cast<int>(juncs[r].size() / 4));
        sendb.insert(sendb.end(), juncs[r].begin(), juncs[r].end());
        scount[r] = static_cast<int>(sendb.size()) - sdisp[r];
    }
    MPI_Alltoall(scount.data(), 1, MPI_INT, rcount.data(), 1, MPI_INT, MPI_COMM_WORLD);
    int total = 0;
    for (int r = 0; r < P; ++r) { rdisp[r] = total; total += rcount[r]; }
    std::vector<int> recvb(total);
    MPI_Alltoallv(sendb.data(), scount.data(), sdisp.data(), MPI_INT, recvb.data(), rcount.data(),
                  rdisp.data(), MPI_INT, MPI_COMM_WORLD);

    for (int r = 0; r < P; ++r) {
        if (rcount[r] == 0) continue;
        const int* p = recvb.data() + rdisp[r];
        const int nc = *p++;
        for (int i = 0; i < nc; ++i, p += 6) {
            const int id = p[0];
            v.edge[id] = p[1];
            v.cell[id] = p[2];
            v.speed[id] = p[3];
            v.route_pos[id] = p[4];
            v.wait[id] = p[5];
            v.state[id] = ACTIVE;
            s.occ[static_cast<size_t>(p[1]) * L + p[2]] = id;
            z.mine.push_back(id);
        }
        const int nj = *p++;
        for (int i = 0; i < nj; ++i, p += 4) {
            s.sig.phase[p[0]] = static_cast<uint8_t>(p[1]);
            s.sig.t_in_phase[p[0]] = p[2];
            s.pend_ptr[p[0]] = p[3];
        }
    }
    build_zone(z, net, nb);
    ++z.rebalances;
}

// Rank 0 collects every car's final state so it can print the same summary and checksum.
void gather_final(Simulation& s, Zone& z) {
    Vehicles& v = s.veh;
    std::vector<int> mine_rec;
    auto pack = [&](int id) {
        mine_rec.insert(mine_rec.end(), {id, v.state[id], v.edge[id], v.cell[id], v.speed[id], v.finish[id], v.wait[id]});
    };
    for (int id : z.mine) pack(id);
    for (int id : z.done_mine) pack(id);

    int n = static_cast<int>(mine_rec.size());
    std::vector<int> counts(z.size), disp(z.size);
    MPI_Gather(&n, 1, MPI_INT, counts.data(), 1, MPI_INT, 0, MPI_COMM_WORLD);
    std::vector<int> all;
    if (z.rank == 0) {
        int tot = 0;
        for (int r = 0; r < z.size; ++r) { disp[r] = tot; tot += counts[r]; }
        all.resize(tot);
    }
    MPI_Gatherv(mine_rec.data(), n, MPI_INT, all.data(), counts.data(), disp.data(), MPI_INT, 0, MPI_COMM_WORLD);
    if (z.rank != 0) return;
    for (int id = 0; id < v.n; ++id) {          // everything not reported is still waiting to depart
        v.state[id] = PENDING; v.edge[id] = -1; v.cell[id] = 0; v.speed[id] = 0; v.finish[id] = -1; v.wait[id] = 0;
    }
    for (size_t i = 0; i + 6 < all.size() + 1; i += 7) {
        const int id = all[i];
        v.state[id] = static_cast<uint8_t>(all[i + 1]);
        v.edge[id] = all[i + 2];
        v.cell[id] = all[i + 3];
        v.speed[id] = all[i + 4];
        v.finish[id] = all[i + 5];
        v.wait[id] = all[i + 6];
    }
}

} // namespace

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    Zone z;
    MPI_Comm_rank(MPI_COMM_WORLD, &z.rank);
    MPI_Comm_size(MPI_COMM_WORLD, &z.size);

    Config cfg;
    bool ok = true;
    if (z.rank == 0) ok = parse_args(argc, argv, cfg);
    else { cfg.quiet = true; ok = parse_args(argc, argv, cfg); }  // same flags, no duplicate messages
    if (ok && cfg.cols < z.size) {
        if (z.rank == 0) std::fprintf(stderr, "error: need at least one column per process (--cols >= %d)\n", z.size);
        ok = false;
    }
    if (!ok) { MPI_Finalize(); return 1; }

    int threads = 1;
#ifdef _OPENMP
    omp_set_num_threads(cfg.threads > 0 ? cfg.threads : 1);
    omp_sched_t kind = cfg.schedule == "dynamic" ? omp_sched_dynamic
                     : cfg.schedule == "guided" ? omp_sched_guided : omp_sched_static;
    omp_set_schedule(kind, cfg.chunk);
    threads = omp_get_max_threads();
#endif
    const std::string version = "mpi";

    Simulation sim;
    try {
        init_simulation(sim, cfg);
    } catch (const std::exception& e) {
        if (z.rank == 0) std::fprintf(stderr, "error: %s\n", e.what());
        MPI_Finalize();
        return 1;
    }

    std::vector<int> bounds(z.size + 1);
    for (int r = 0; r <= z.size; ++r) bounds[r] = static_cast<int>(static_cast<long long>(cfg.cols) * r / z.size);
    build_zone(z, sim.net, bounds);

    if (z.rank == 0 && !cfg.quiet)
        std::printf("TrafficMinds mpi: %dx%d grid, %d vehicles, %d s, %d processes x %d threads\n", cfg.rows,
                    cfg.cols, sim.veh.n, cfg.duration, z.size, threads);

    double t_comm = 0, t_balance = 0;
    std::vector<int> old_ptr;
    MPI_Barrier(MPI_COMM_WORLD);
    const double t0 = now_seconds();
    for (int t = 0; t < cfg.duration; ++t) {
        double a = now_seconds();
        phase_vehicles(sim, z.mine.data(), static_cast<int>(z.mine.size()));
        double b = now_seconds();
        phase_occupancy(sim, z.mine.data(), static_cast<int>(z.mine.size()));
        double c = now_seconds();
        phase_queues(sim, z.my_junctions.data(), static_cast<int>(z.my_junctions.size()));
        double d = now_seconds();
        exchange_halo(sim, z);
        double e = now_seconds();
        old_ptr.resize(z.my_junctions.size());
        for (size_t k = 0; k < z.my_junctions.size(); ++k) old_ptr[k] = sim.pend_ptr[z.my_junctions[k]];
        phase_junctions(sim, z.my_junctions.data(), static_cast<int>(z.my_junctions.size()));
        double f = now_seconds();
        refresh_mine(sim, z, old_ptr);   // before receiving: incoming cars are added by exchange_cars
        exchange_cars(sim, z);
        double g = now_seconds();
        sim.times.vehicles += b - a;
        sim.times.occupancy += c - b;
        sim.times.queues += d - c;
        sim.times.junctions += f - e;
        t_comm += (e - d) + (g - f);
        ++sim.t;

        if (cfg.rebalance_every > 0 && z.size > 1 && sim.t % cfg.rebalance_every == 0) {
            const double h = now_seconds();
            rebalance(sim, z);
            t_balance += now_seconds() - h;
        }
        if (!cfg.quiet && sim.t % 600 == 0) {
            long long local[2] = {sim.cnt.inserted, sim.cnt.completed}, glob[2] = {0, 0};
            MPI_Reduce(local, glob, 2, MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
            if (z.rank == 0)
                std::printf("  t=%5d s  driving=%lld  done=%lld  wall=%.2f s\n", sim.t, glob[0] - glob[1], glob[1],
                            now_seconds() - t0);
        }
    }
    MPI_Barrier(MPI_COMM_WORLD);
    const double sim_seconds = now_seconds() - t0;

    // Global counters and the slowest process's phase times.
    long long loc[5] = {sim.cnt.completed, sim.cnt.sum_travel, sim.cnt.sum_wait, sim.cnt.inserted, sim.cnt.switches};
    long long glo[5];
    MPI_Reduce(loc, glo, 5, MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
    double tl[6] = {sim.times.vehicles, sim.times.occupancy, sim.times.queues, sim.times.junctions, t_comm, t_balance};
    double tg[6];
    MPI_Reduce(tl, tg, 6, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    long long cars_local = static_cast<long long>(z.mine.size()), cars_min = 0, cars_max = 0;
    MPI_Reduce(&cars_local, &cars_min, 1, MPI_LONG_LONG, MPI_MIN, 0, MPI_COMM_WORLD);
    MPI_Reduce(&cars_local, &cars_max, 1, MPI_LONG_LONG, MPI_MAX, 0, MPI_COMM_WORLD);

    gather_final(sim, z);

    if (z.rank == 0) {
        sim.cnt.completed = glo[0];
        sim.cnt.sum_travel = glo[1];
        sim.cnt.sum_wait = glo[2];
        sim.cnt.inserted = glo[3];
        sim.cnt.switches = glo[4];
        sim.times = PhaseTimes{tg[0], tg[1], tg[2], tg[3]};
        const Summary sum = summarize(sim);
        print_summary(sim, sum, version + " " + std::to_string(z.size) + " procs", threads, sim_seconds);
        std::printf("mpi         communication %.3f s | rebalancing %.3f s (%d moves) | cars per zone at end %lld..%lld\n",
                    tg[4], tg[5], z.rebalances, cars_min, cars_max);
        std::printf("zones       columns:");
        for (int r = 0; r <= z.size; ++r) std::printf(" %d", z.col_lo[r]);
        std::printf("\n");
        if (!cfg.csv_out.empty())
            append_csv(sim, sum, version + "-" + std::to_string(z.size) + "x" + std::to_string(threads),
                       z.size * threads, sim_seconds);
    }
    MPI_Finalize();
    return 0;
}
