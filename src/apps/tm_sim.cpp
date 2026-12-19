// TrafficMinds - CPU driver.
// Built twice from the same source:
//   tm_serial  (no -fopenmp: pragmas ignored, the baseline for every speedup)
//   tm_omp     (-fopenmp: parallel loops, junction schedule chosen with --schedule)
#include <cstdio>
#include <exception>
#include <string>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "tm/config.h"
#include "tm/sim.h"
#include "tm/snapshot.h"
#include "tm/timer.h"

int main(int argc, char** argv) {
    tmind::Config cfg;
    if (!tmind::parse_args(argc, argv, cfg)) return 1;

#ifdef _OPENMP
    const std::string version = "openmp";
    if (cfg.threads > 0) omp_set_num_threads(cfg.threads);
    omp_sched_t kind = omp_sched_static;
    if (cfg.schedule == "dynamic") kind = omp_sched_dynamic;
    else if (cfg.schedule == "guided") kind = omp_sched_guided;
    omp_set_schedule(kind, cfg.chunk);  // used by the schedule(runtime) junction loops
    const int threads = omp_get_max_threads();
#else
    const std::string version = "serial";
    const int threads = 1;
    cfg.schedule = "-";
#endif

    tmind::Simulation sim;
    try {
        tmind::init_simulation(sim, cfg);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    if (!cfg.quiet)
        std::printf("TrafficMinds %s: %dx%d grid, %d vehicles, %d s, %d thread(s)\n", version.c_str(),
                    cfg.rows, cfg.cols, sim.veh.n, cfg.duration, threads);

    // Snapshots for the viewer (off unless --snapshots). Frame 0 is the initial state.
    tmind::SnapshotWriter snap;
    if (!cfg.snapshots_file.empty()) {
        if (!snap.open(cfg.snapshots_file, sim)) return 1;
        snap.write_frame(sim);
    }
    const double snap_before_loop = snap.seconds();

    const double t0 = tmind::now_seconds();
    for (int t = 0; t < cfg.duration; ++t) {
        tmind::step(sim);
        if (snap.is_open() && (sim.t % cfg.snap_every == 0 || t == cfg.duration - 1))
            snap.write_frame(sim);  // timed by the writer, subtracted from sim_seconds below
        if (!cfg.quiet && sim.t % 600 == 0) {
            const double el = tmind::now_seconds() - t0;
            std::printf("  t=%5d s  driving=%lld  done=%lld  wall=%.2f s\n", sim.t,
                        sim.cnt.inserted - sim.cnt.completed, sim.cnt.completed, el);
        }
    }
    const double sim_seconds = tmind::now_seconds() - t0 - (snap.seconds() - snap_before_loop);
    if (snap.is_open()) {
        const bool snap_ok = snap.close();
        std::printf("snapshots   %d frames, %.3f s writing (excluded from timing) -> %s\n",
                    snap.frames(), snap.seconds(), snap.path().c_str());
        if (!snap_ok) return 1;
    }

    const tmind::Summary sum = tmind::summarize(sim);
    tmind::print_summary(sim, sum, version, threads, sim_seconds);
    if (!cfg.csv_out.empty()) tmind::append_csv(sim, sum, version, threads, sim_seconds);
    return 0;
}
