// TrafficMinds - run configuration (shared by every version: serial, OpenMP, CUDA, MPI)
#pragma once
#include <cstdint>
#include <string>

namespace tmind {

enum class SignalMode { Fixed, MaxPressure };

struct Config {
    // --- city (synthetic Manhattan grid) ---
    int rows = 20;            // junction rows
    int cols = 20;            // junction columns
    int edge_cells = 27;      // cells per road segment (1 cell = 7.5 m -> ~200 m blocks)

    // --- vehicle model (Nagel-Schreckenberg cellular automaton) ---
    int vmax = 2;             // max speed in cells/step (2 cells/s = 15 m/s = 54 km/h)
    double p_slow = 0.2;      // random slow-down probability

    // --- demand ---
    int vehicles = 20000;     // number of trips (synthetic mode)
    int duration = 3600;      // simulated seconds (1 step = 1 s)
    int demand_window = 2400; // departures spread uniformly over [0, demand_window)
    double hotspot = 0.5;     // share of origins/destinations drawn around the city centre
    double hotspot_sigma = 0.15; // spread of the hotspot, as a fraction of the grid size
    std::string trips_file;   // optional CSV of trips instead of synthetic demand
    uint64_t seed = 42;

    // --- signal control ---
    SignalMode signal = SignalMode::MaxPressure;
    int fixed_green = 30;     // fixed-time: seconds per phase
    int min_green = 10;       // max-pressure: minimum green before a switch is allowed

    // --- parallel settings ---
    int threads = 0;              // OpenMP threads (0 = runtime default)
    std::string schedule = "static"; // junction loops: static | dynamic | guided
    int chunk = 0;                // schedule chunk size (0 = OpenMP default)
    int rebalance_every = 100;    // MPI: check zone load every N steps (0 = never)
    double rebalance_threshold = 1.15; // MPI: rebalance when max zone load > this x average

    // --- output ---
    std::string csv_out;      // append one result row to this CSV
    std::string label;        // free text written to the CSV row
    bool quiet = false;

    // --- snapshots for the replay viewer (tools/viewer.html; serial/OpenMP driver only) ---
    std::string snapshots_file;  // JSON Lines output; empty = off
    int snap_every = 10;         // write a frame every N simulated seconds
    int snap_max_cars = 20000;   // more cars driving than this: write an evenly spaced sample
};

// Parses command-line flags into cfg. Returns false if the program should exit
// (after --help or an invalid flag; a message has already been printed).
bool parse_args(int argc, char** argv, Config& cfg);
void print_usage(const char* prog);
const char* signal_name(SignalMode m);

} // namespace tmind
