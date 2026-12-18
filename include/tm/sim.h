// TrafficMinds - simulation state and the four phases of one time step.
//
//   1. phase_vehicles   move every vehicle along its road     (CUDA: 1 thread per vehicle)
//   2. phase_occupancy  write the new positions into the road cells
//   3. phase_queues     measure queues at every junction       (OpenMP, runtime schedule)
//   4. phase_junctions  signal plans, crossings, new departures (OpenMP, runtime schedule)
#pragma once
#include <cstdint>
#include <string>
#include <vector>
#include "tm/config.h"
#include "tm/model.h"

namespace tmind {

struct Signals {
    std::vector<uint8_t> phase;   // 0 = north-south green, 1 = east-west green
    std::vector<int> t_in_phase;  // seconds since the last switch
};

struct Counters {
    long long completed = 0;
    long long sum_travel = 0;     // seconds, completed trips
    long long sum_wait = 0;       // stopped seconds, completed trips
    long long inserted = 0;
    long long switches = 0;       // signal phase changes
};

struct PhaseTimes {
    double vehicles = 0, occupancy = 0, queues = 0, junctions = 0;
    double total() const { return vehicles + occupancy + queues + junctions; }
};

struct Simulation {
    Config cfg;
    Network net;
    Vehicles veh;
    Signals sig;
    std::vector<int> occ;         // edge slot * L + cell -> vehicle id, or -1
    std::vector<int> queue;       // per edge slot: vehicles queued at its downstream end
    std::vector<int> pend_off;    // per junction: CSR offsets into pend_ids
    std::vector<int> pend_ids;    // waiting departures, sorted by depart time
    std::vector<int> pend_ptr;    // next departure to release, per junction
    Counters cnt;
    PhaseTimes times;
    double setup_seconds = 0;
    int t = 0;                    // current step
    // Cars are numbered by departure time, so every car that is driving has an id in
    // [win_lo, win_hi): win_hi = cars allowed to depart by now, win_lo = first car not finished.
    // The vehicle loops (and CUDA kernels) only visit this window instead of all cars.
    int win_lo = 0, win_hi = 0;
};

// Builds network, demand, routes and initial signal state. Throws on bad input.
void init_simulation(Simulation& s, const Config& cfg);

// By default the vehicle phases visit the active window and the junction phases every junction.
// The MPI version passes the list it owns instead (ids = list, count = its length).
void phase_vehicles(Simulation& s, const int* ids = nullptr, int count = -1);
void phase_occupancy(Simulation& s, const int* ids = nullptr, int count = -1);
void phase_queues(Simulation& s, const int* junctions = nullptr, int count = -1);
void phase_junctions(Simulation& s, const int* junctions = nullptr, int count = -1);

// Moves the [win_lo, win_hi) window for step s.t. Called at the start of each step.
void update_window(Simulation& s);

// One full time step (all four phases, timed). Advances s.t.
void step(Simulation& s);

struct Summary {
    long long completed = 0, active = 0, pending = 0;
    double mean_travel = 0, mean_wait = 0;
    uint64_t checksum = 0;
};
Summary summarize(const Simulation& s);

void print_summary(const Simulation& s, const Summary& sum, const std::string& version,
                   int threads, double sim_seconds);
void append_csv(const Simulation& s, const Summary& sum, const std::string& version,
                int threads, double sim_seconds);

} // namespace tmind
