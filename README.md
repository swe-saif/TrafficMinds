# TrafficMinds

Smart city traffic simulation and signal control, written for the CCP (Project 2).

A city control room has to watch congestion and set green-light timings for hundreds of junctions.
TrafficMinds simulates every vehicle in a city grid faster than real time and controls the signals,
with three parallel versions:

| Part   | What it does                                                                 | Status |
|--------|------------------------------------------------------------------------------|--------|
| OpenMP | Updates junction queues and computes signal plans in parallel; compares static, dynamic and guided scheduling | done |
| CUDA   | Updates the position and speed of every vehicle each step, one thread per vehicle | done (verified in CPU emulation; needs a GPU run) |
| MPI    | One city zone per process; exchanges vehicles crossing zone borders and rebalances busy zones | done |

## Build (Linux or WSL)

```bash
make              # bin/tm_serial and bin/tm_omp
make mpi          # bin/tm_mpi       (needs mpicxx, e.g. sudo apt install libopenmpi-dev openmpi-bin)
make cuda         # bin/tm_cuda      (needs nvcc + NVIDIA GPU; CUDA_ARCH=sm_86 etc. to pick the GPU)
make cuda-emu     # bin/tm_cuda_emu  (the CUDA code with kernels run on the CPU: no GPU needed)
make check        # every built version must print the serial checksum
```

CMake builds whatever your machine supports: `cmake -B build && cmake --build build`
(with MSVC on Windows it uses `/openmp:llvm`; MS-MPI and the CUDA toolkit are picked up if installed).

## Run

```bash
./bin/tm_serial                                   # 20x20 city, 20k vehicles, 1 hour
./bin/tm_omp --threads 4 --schedule dynamic --chunk 4
./bin/tm_omp --rows 40 --cols 40 --vehicles 120000 --signal fixed
mpirun -np 4 ./bin/tm_mpi --rows 40 --cols 40 --vehicles 120000 --rebalance 100
./bin/tm_cuda --rows 160 --cols 160 --vehicles 1000000 --threads 8
./bin/tm_serial --help                            # every option
bash scripts/bench_omp.sh                         # threads x schedule        -> results/omp.csv
bash scripts/bench_mpi.sh 8                       # processes x rebalancing   -> results/mpi.csv
bash scripts/bench_cuda.sh 8                      # OpenMP vs CUDA, 50k-1M cars -> results/cuda.csv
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
