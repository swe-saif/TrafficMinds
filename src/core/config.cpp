#include "tm/config.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace tmind {

const char* signal_name(SignalMode m) {
    return m == SignalMode::Fixed ? "fixed" : "maxpressure";
}

void print_usage(const char* prog) {
    std::printf(
        "Usage: %s [options]\n"
        "City\n"
        "  --rows N          junction rows                 (default 20)\n"
        "  --cols N          junction columns              (default 20)\n"
        "  --cells N         cells per road segment, >= 2  (default 27, 7.5 m each)\n"
        "Vehicles\n"
        "  --vmax N          max speed in cells/step       (default 2)\n"
        "  --pslow P         random slow-down probability  (default 0.2)\n"
        "Demand\n"
        "  --vehicles N      number of synthetic trips     (default 20000)\n"
        "  --duration S      simulated seconds             (default 3600)\n"
        "  --window S        departures spread over [0,S)  (default 2400)\n"
        "  --hotspot F       share of trips around centre  (default 0.5)\n"
        "  --sigma F         hotspot spread, grid fraction (default 0.15)\n"
        "  --trips FILE      read trips from CSV instead of generating them\n"
        "  --seed N          random seed                   (default 42)\n"
        "Signals\n"
        "  --signal MODE     fixed | maxpressure           (default maxpressure)\n"
        "  --green S         fixed-time green per phase    (default 30)\n"
        "  --min-green S     max-pressure minimum green    (default 10)\n"
        "Parallel\n"
        "  --threads N       OpenMP threads                (default: runtime)\n"
        "  --schedule KIND   static | dynamic | guided     (default static)\n"
        "  --chunk N         schedule chunk size           (default 0 = OpenMP default)\n"
        "MPI\n"
        "  --rebalance N     check zone loads every N steps, 0 = off (default 100)\n"
        "  --imbalance F     rebalance when max load > F x average   (default 1.15)\n"
        "Output\n"
        "  --csv FILE        append one result row to FILE\n"
        "  --label TEXT      tag written to the CSV row\n"
        "  --quiet           no progress lines\n"
        "Snapshots (replay with tools/viewer.html; tm_serial / tm_omp only)\n"
        "  --snapshots FILE  write JSON Lines snapshots to FILE (default off)\n"
        "  --snap-every N    one frame every N simulated seconds (default 10)\n"
        "  --snap-max-cars N cars per frame, sampled if more  (default 20000)\n"
        "  --help\n",
        prog);
}

namespace {

bool need_value(int i, int argc, const char* flag) {
    if (i + 1 >= argc) {
        std::fprintf(stderr, "error: %s needs a value\n", flag);
        return false;
    }
    return true;
}

bool to_int(const char* s, int& out) {
    char* end = nullptr;
    long v = std::strtol(s, &end, 10);
    if (end == s || *end != '\0') return false;
    out = static_cast<int>(v);
    return true;
}

bool to_double(const char* s, double& out) {
    char* end = nullptr;
    out = std::strtod(s, &end);
    return end != s && *end == '\0';
}

} // namespace

bool parse_args(int argc, char** argv, Config& cfg) {
    for (int i = 1; i < argc; ++i) {
        const char* a = argv[i];
        auto is = [&](const char* f) { return std::strcmp(a, f) == 0; };
        bool ok = true;

        if (is("--help") || is("-h")) { print_usage(argv[0]); return false; }
        else if (is("--quiet")) { cfg.quiet = true; continue; }

        if (!need_value(i, argc, a)) return false;
        const char* v = argv[++i];

        if (is("--rows")) ok = to_int(v, cfg.rows);
        else if (is("--cols")) ok = to_int(v, cfg.cols);
        else if (is("--cells")) ok = to_int(v, cfg.edge_cells);
        else if (is("--vmax")) ok = to_int(v, cfg.vmax);
        else if (is("--pslow")) ok = to_double(v, cfg.p_slow);
        else if (is("--vehicles")) ok = to_int(v, cfg.vehicles);
        else if (is("--duration")) ok = to_int(v, cfg.duration);
        else if (is("--window")) ok = to_int(v, cfg.demand_window);
        else if (is("--hotspot")) ok = to_double(v, cfg.hotspot);
        else if (is("--sigma")) ok = to_double(v, cfg.hotspot_sigma);
        else if (is("--trips")) cfg.trips_file = v;
        else if (is("--seed")) cfg.seed = std::strtoull(v, nullptr, 10);
        else if (is("--signal")) {
            if (std::strcmp(v, "fixed") == 0) cfg.signal = SignalMode::Fixed;
            else if (std::strcmp(v, "maxpressure") == 0) cfg.signal = SignalMode::MaxPressure;
            else ok = false;
        }
        else if (is("--green")) ok = to_int(v, cfg.fixed_green);
        else if (is("--min-green")) ok = to_int(v, cfg.min_green);
        else if (is("--threads")) ok = to_int(v, cfg.threads);
        else if (is("--schedule")) {
            cfg.schedule = v;
            ok = cfg.schedule == "static" || cfg.schedule == "dynamic" || cfg.schedule == "guided";
        }
        else if (is("--chunk")) ok = to_int(v, cfg.chunk);
        else if (is("--rebalance")) ok = to_int(v, cfg.rebalance_every);
        else if (is("--imbalance")) ok = to_double(v, cfg.rebalance_threshold);
        else if (is("--csv")) cfg.csv_out = v;
        else if (is("--label")) cfg.label = v;
        else if (is("--snapshots")) cfg.snapshots_file = v;
        else if (is("--snap-every")) ok = to_int(v, cfg.snap_every);
        else if (is("--snap-max-cars")) ok = to_int(v, cfg.snap_max_cars);
        else {
            std::fprintf(stderr, "error: unknown option %s (try --help)\n", a);
            return false;
        }
        if (!ok) {
            std::fprintf(stderr, "error: bad value '%s' for %s\n", v, a);
            return false;
        }
    }

    const char* problem = nullptr;
    if (cfg.rows < 1 || cfg.cols < 1 || cfg.rows * cfg.cols < 2) problem = "grid needs at least 2 junctions";
    else if (cfg.edge_cells < 2) problem = "--cells must be >= 2";
    else if (cfg.vmax < 1) problem = "--vmax must be >= 1";
    else if (cfg.p_slow < 0 || cfg.p_slow > 1) problem = "--pslow must be in [0,1]";
    else if (cfg.vehicles < 0) problem = "--vehicles must be >= 0";
    else if (cfg.duration < 1) problem = "--duration must be >= 1";
    else if (cfg.demand_window < 1) problem = "--window must be >= 1";
    else if (cfg.fixed_green < 1 || cfg.min_green < 1) problem = "green times must be >= 1";
    else if (cfg.rebalance_every < 0) problem = "--rebalance must be >= 0";
    else if (cfg.rebalance_threshold < 1.0) problem = "--imbalance must be >= 1.0";
    else if (cfg.snap_every < 1) problem = "--snap-every must be >= 1";
    else if (cfg.snap_max_cars < 0) problem = "--snap-max-cars must be >= 0";
    if (problem) {
        std::fprintf(stderr, "error: %s\n", problem);
        return false;
    }
    return true;
}

} // namespace tmind
