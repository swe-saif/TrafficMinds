# TrafficMinds

Smart city traffic simulation and signal control, written for the CCP (Project 2).

A city control room has to watch congestion and set green-light timings for hundreds of junctions.
TrafficMinds simulates every vehicle in a city grid faster than real time and controls the signals,
with three parallel versions:

| Part   | What it does                                                                 | Status |
|--------|------------------------------------------------------------------------------|--------|
| OpenMP | Updates junction queues and computes signal plans in parallel; compares static, dynamic and guided scheduling | done |
| CUDA   | Updates the position and speed of every vehicle each step, one thread per vehicle | next |
| MPI    | One city zone per process; exchanges vehicles crossing zone borders and rebalances busy zones | next |

## Build (Linux or WSL)

```bash
make            # builds bin/tm_serial and bin/tm_omp
make check      # serial and OpenMP must print the same checksum
```

CMake also works (`cmake -B build && cmake --build build`); with MSVC on Windows it uses `/openmp:llvm`.

## Run

```bash
./bin/tm_serial                                   # 20x20 city, 20k vehicles, 1 hour
./bin/tm_omp --threads 4 --schedule dynamic --chunk 4
./bin/tm_omp --rows 40 --cols 40 --vehicles 120000 --signal fixed
./bin/tm_serial --help                            # every option
scripts/bench_omp.sh                              # threads x schedule experiment -> results/omp.csv
```

Each run prints completed trips, mean travel and stopped time, the real-time factor
(simulated seconds / wall seconds), the time spent in each phase, and a checksum of the final state.

## Why one checksum is enough to test correctness

Random numbers come from a counter-based hash of (seed, vehicle id, step), and no two loop
iterations ever write the same memory. So the serial, OpenMP, CUDA and MPI versions produce
**bit-identical** results, and comparing checksums proves a parallel version is correct.

## Project layout

```
include/tm/      shared headers (config, model, demand, simulation, RNG)
src/core/        simulation core used by every version
src/apps/        tm_sim.cpp: serial / OpenMP driver
src/cuda/        (next) vehicle kernel
src/mpi/         (next) zone decomposition driver
scripts/         correctness check and benchmarks
tools/           (later) TLC/SUMO data converters, replay viewer
docs/design.md   model, phases, data structures, roadmap
data/raw/        datasets (not committed)
results/         benchmark CSVs (not committed)
```

## Team

| Member | Area |
|--------|------|
| Member 1 | CUDA vehicle kernel |
| Member 2 | MPI zones, border exchange, load balancing |
| Member 3 | Data (NYC TLC / SUMO), OpenMP signal control, viewer and plots |
