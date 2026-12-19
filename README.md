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

## Viewer

The serial and OpenMP programs can save snapshots while they run, and `tools/viewer.html` replays
them in the browser: cars moving along their roads, roads coloured by load (green -> yellow -> red),
and the green direction at every junction.

```bash
./bin/tm_omp --rows 20 --cols 20 --vehicles 20000 --duration 1800 \
             --snapshots out/run.jsonl --snap-every 10
```

Then open `tools/viewer.html` in a browser (straight from disk, no server needed) and pick
`out/run.jsonl` with **Open .jsonl…** or drag it onto the page. Controls: play/pause (Space),
speed 1x/2x/5x/10x (1x = 30 simulated seconds per second), the time slider, and the left/right
arrow keys to step one frame.

| Option | Meaning |
|--------|---------|
| `--snapshots FILE` | write snapshots to FILE (default off); the folder is created if missing |
| `--snap-every N` | one frame every N simulated seconds (default 10), plus the first and last state |
| `--snap-max-cars N` | at most N cars per frame (default 20000); with more cars driving, an evenly spaced sample is written |

Snapshots only read the simulation, so the checksum is the same with or without them. The time spent
writing them is measured on its own and left out of the simulation timing and the CSV (the
`snapshots` line of the output shows it). Leave snapshots off for benchmark runs anyway: a 20x20
city with 20k cars every 10 s gives a file of a few tens of MB. Snapshot files (`*.jsonl`) are not
committed.

The file is JSON Lines: a header `{"rows","cols","cells","vehicles","duration","signal_mode","snap_every"}`,
then one line per frame `{"t","driving","done","signal":[phase per junction],"density":[cars per road slot],"cars":[[edge,cell],...]}`.
A car at `cell` is drawn `cell / (cells-1)` of the way along its road.

![Viewer screenshot](docs/viewer.png) <!-- TODO: add screenshot -->

## Real data (NYC TLC)

Instead of random trips, the simulator can be driven by real taxi trips from the
[NYC TLC trip record data](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page).
Every pickup and drop-off zone is placed on the grid at its zone centre, scaled so the borough
fills the grid (north = row 0, west = column 0).

Download into `data/raw/` (ignored by git, never commit raw data):

* a trip file, e.g. yellow taxi January 2024:
  [yellow_tripdata_2024-01.parquet](https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2024-01.parquet)
  (green taxi files work too)
* the taxi zones: [taxi_zones.zip](https://d37ci6vzurychx.cloudfront.net/misc/taxi_zones.zip)
  (on the TLC page: "Taxi Zone Shapefile"; it may be labelled PARQUET but downloads as
  `taxi_zones.zip`; only needed to remake `data/taxi_zone_centroids.csv`, which is committed)

```bash
pip install -r tools/requirements.txt

# once: zone shapes -> data/taxi_zone_centroids.csv (x/y in feet, NY State Plane)
python3 tools/make_zone_centroids.py --shapefile data/raw/taxi_zones.zip

# one hour of Manhattan trips -> trips CSV; prints a summary and the simulator command
python3 tools/tlc_to_trips.py --input data/raw/yellow_tripdata_2024-01.parquet \
        --date 2024-01-17 --start 17:30 --minutes 60 --borough Manhattan \
        --out data/trips_manhattan_1730.csv
```

Without `--rows/--cols` the converter suggests a grid of about 400 junctions (`--junctions`) with
the borough's aspect ratio and prints it. `--borough all` keeps the whole city. `--sample 0.5`
keeps a random half of the trips, `--sample 3` makes three copies of each with departures shifted
by up to `--jitter` seconds (default 60), so the same morning can be replayed with more traffic
(`--seed` makes it repeatable). Trips with unknown zones (264/265) or with both ends in the same
grid cell are dropped and counted in the summary.

Run the simulator with the grid and `--duration` the converter prints (window + 30 minutes;
`--vehicles` is ignored with `--trips`):

```bash
./bin/tm_omp --rows 27 --cols 15 --trips data/trips_manhattan_1730.csv --duration 5400
./bin/tm_omp --rows 27 --cols 15 --trips data/sample_trips.csv --duration 5400 --signal maxpressure
./bin/tm_omp --rows 27 --cols 15 --trips data/sample_trips.csv --duration 5400 \
             --snapshots out/tlc.jsonl --snap-every 10      # then open tools/viewer.html
```

`data/sample_trips.csv` is a small committed example: 7,585 Manhattan yellow-taxi trips on
Wednesday 2024-01-17, 17:30-18:30 (evening rush), on the suggested 27 x 15 grid; its second line
says how it was made. Avoid public holidays when picking a day (2024-01-15 was Martin Luther King
Jr. Day: only about a third of a normal weekday's morning trips).

Taxis are only part of real traffic, so `--sample` is useful for stress tests. On this sample:

| Load | Signals | Trips completed | Mean stopped time per trip |
|------|---------|-----------------|----------------------------|
| taxis (7,585 trips) | fixed-time | 7,585 | 27.8 s |
| taxis (7,585 trips) | max-pressure | 7,585 | 7.1 s |
| x5 (37,925 trips) | fixed-time | 6,655 (29k could not even depart) | 69.3 s |
| x5 (37,925 trips) | max-pressure | 35,270 | 59.6 s | In trip files the header must be the first line,
because the simulator only skips a header on line 1; comment lines (`#`) can come after it.
For `tm_mpi`, the number of columns must be at least the number of processes.
