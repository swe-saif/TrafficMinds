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

## Setup on our laptop (Windows + GeForce MX150)

The MX150 is a Pascal GPU (compute capability 6.1). **CUDA 13 no longer supports Pascal, so use
CUDA 12.x** (12.6 is used below). The easiest route is WSL2:

1. On Windows: update the NVIDIA GeForce driver, then in PowerShell run `wsl --install -d Ubuntu`.
2. In Ubuntu (WSL): `cd /mnt/x/7A/Pr/FSP/TrafficMinds` and run `bash scripts/setup_wsl.sh` once.
   It installs g++, CMake, OpenMPI and the CUDA 12.6 toolkit. Do not install a Linux NVIDIA driver.
3. Build and test:
   ```bash
   make everything CUDA_ARCH=sm_61
   make check            # the "cuda (gpu)" line must say OK
   ```

If `make cuda` says *unsupported GNU version*, run `sudo apt install g++-13`
(the Makefile finds a g++ that nvcc accepts automatically; with CMake add `-DCMAKE_CUDA_HOST_COMPILER=g++-13`).

If `make cuda` says *exception specification is incompatible* (cospi / sinpi / rsqrt), your
Ubuntu's glibc is newer than CUDA 12 expects. Run `bash scripts/patch_cuda_glibc.sh` once: it adds
the missing `noexcept` to six declarations in the CUDA headers (backups kept, `--undo` reverts).

Tip: building is faster from the Linux file system (`cp -r` the repo to `~/TrafficMinds`) than
from `/mnt/x`, but then remember the git repo you commit from.

The MX150 has 3 SMs and 2-4 GB of memory, which is plenty for 1M cars (about 40 MB on the GPU).
Expect the GPU to win on the vehicle phase for large cities, while the CPU junction phase and the
per-step copies limit the overall speedup; the report should show both.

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
bash scripts/bench_signals.sh 8                   # fixed vs adaptive signals -> results/signals.csv
python3 tools/plot_results.py                     # every CSV in results/ -> results/plots/*.png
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
