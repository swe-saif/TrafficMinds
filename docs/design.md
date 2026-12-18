# TrafficMinds design

## City model

* **Grid of junctions** `rows x cols`. Junction id `j = r * cols + c`.
* **Roads** are directed edges between neighbouring junctions. Edge slot id = `j * 4 + d`,
  where `d` is the direction it leaves in (N=0, E=1, S=2, W=3). Border slots are invalid.
* Each road has `L` cells of 7.5 m (default 27 cells = about 200 m). `occ[e * L + c]` holds the
  vehicle id in that cell or -1.

## Vehicle model: Nagel-Schreckenberg cellular automaton

Each step (1 s), every active vehicle:

1. accelerates by 1, up to `vmax` (default 2 cells/s = 54 km/h);
2. slows down to keep the gap to the car ahead, and stops at the stop line (last cell);
3. with probability `p_slow`, slows by 1 more (driver randomness);
4. moves `speed` cells.

All vehicles decide from the same old positions, so the update is naturally parallel and
collision-free. That is why it fits CUDA with one thread per vehicle.

## Junctions and signals

Two phases per junction: north-south green or east-west green. Neighbouring junctions start
in opposite phases.

* **Fixed-time:** switch every `--green` seconds.
* **Max-pressure (adaptive):** after `--min-green` seconds, switch if the other phase has more
  pressure. Pressure = cars queued on its incoming roads minus cars queued on its outgoing roads.

The car at the stop line crosses when its light is green and the first cell of its next road is
free. Cars that reach the end of their last road leave the city. New trips start at their origin
junction when the first cell of their first road is free.

Routes are shortest Manhattan paths (half the drivers go east-west first, half north-south first).

## One time step

| Phase             | Loop over  | Parallel with                 | Notes |
|-------------------|------------|-------------------------------|-------|
| `phase_vehicles`  | vehicles   | OpenMP static now, CUDA next  | reads old cells, writes only its own vehicle |
| `phase_occupancy` | vehicles   | OpenMP static, CUDA next      | clear old cells, then set new cells (two loops) |
| `phase_queues`    | junctions  | OpenMP `schedule(runtime)`    | work grows with the queue, uneven across the city |
| `phase_junctions` | junctions  | OpenMP `schedule(runtime)`    | signal plan, crossings, departures, reductions |

Junction `j` only touches the last cell of its incoming roads and the first cell of its
outgoing roads, so junctions never conflict (this needs `L >= 2`).

`--schedule static|dynamic|guided --chunk N` picks the schedule for the two junction loops.
The demand hotspot (`--hotspot`, `--sigma`) puts more traffic downtown, so the junction work is
uneven on purpose: that is what makes the static vs dynamic comparison meaningful.

## Determinism

The random slow-down uses `uniform01(seed, vehicle_id, step)` (counter-based hash, `rng.h`),
not a shared generator. Results therefore do not depend on thread or process order, and every
version must print the same checksum as `tm_serial`. `make check` tests this.

## Active window

Cars are numbered by departure time. Every car that can be on the road then has an id in
`[win_lo, win_hi)`: `win_hi` = cars allowed to depart by now, `win_lo` = first car that has not
finished. The vehicle loops and CUDA kernels only visit this window instead of all cars (in the
80x80 / 200k benchmark the window averages 67% of all cars and 79% of it is really driving).

## Data structures (structure of arrays)

`Vehicles` stores one array per field (`edge`, `cell`, `speed`, `route_off`, `route_pos`, ...).
Routes are flattened into one `route_edges` array. This layout is coalesced on the GPU and easy
to pack into MPI messages.

## MPI version (`src/mpi/tm_mpi.cpp`)

* **Zones:** process r owns a strip of junction columns `[col_lo[r], col_lo[r+1])`. A road
  belongs to the zone of the junction it leads to, with every car on it. Only east-west roads
  cross zone borders.
* **Replicated vs distributed:** the grid, trips and routes are built identically on every
  process (cheap, read-only). Cars, signals and departure queues are updated only by their owner.
* **Each step:** move my cars, measure queues at my junctions, then a halo exchange
  (`MPI_Isend`/`MPI_Irecv`) of the queue length and first cell of every border road that starts
  in my zone but belongs to a neighbour. Junctions then run unchanged. Cars that entered a
  neighbour's road are sent to it (`MPI_Isend` + `MPI_Probe`/`MPI_Recv`, 4 ints per car).
* **Load balancing:** every `--rebalance` steps the load per column (cars + junction work) is
  summed with `MPI_Allreduce`. If the busiest zone is above `--imbalance` x average, new column
  bounds are chosen from the prefix sums and cars, signal state and departure pointers of the
  moved columns are exchanged with `MPI_Alltoallv`. Rebalancing never changes the result, only who
  computes it.
* **End:** counters with `MPI_Reduce`, every car's final state with `MPI_Gatherv` to rank 0,
  which prints the summary and the checksum.
* Hybrid: `--threads N` runs OpenMP inside each process.

## CUDA version (`src/cuda/tm_cuda.cu`)

* Vehicle arrays and road cells live on the GPU. The vehicle kernel (one thread per car) does the
  Nagel-Schreckenberg update; two more kernels clear old cells and set new ones.
* The road cells are copied to pinned host memory; `phase_queues` and `phase_junctions` run on
  the CPU with OpenMP (same code as `tm_omp`).
* Junctions only change the first and last cell of roads, so only those changes, plus small
  patches for cars that crossed, departed or finished, are copied back to the GPU: one
  asynchronous copy from pinned memory and one kernel per step, with no extra synchronisation
  (the next step's kernels follow in the same stream).
* Timings use CUDA events: kernels, road cells GPU->CPU, updates CPU->GPU, and the CPU time
  spent finding what changed.
* Kernels are written as device lambdas run by a generic `gpu_for(n, f)` launcher
  (`--extended-lambda`). Compiling the same file with `TM_EMULATE_GPU` (`tm_cuda_emu`) turns every
  launch into a CPU loop, so the host logic can be tested without a GPU.

## Roadmap

1. **Done:** core model, serial baseline, OpenMP, MPI with load balancing, CUDA (+ emulation),
   `make check` across all versions, benchmark scripts.
2. **Run on real hardware:** `make cuda && make check` on a machine with an NVIDIA GPU; MPI on
   several cores or lab nodes. Collect `results/*.csv`.
3. **Data (Member 3):** `tools/tlc_to_trips.py` converting NYC TLC trips into the trips CSV
   (`depart,origin_row,origin_col,dest_row,dest_col`) read by `--trips`.
4. **Viewer:** the simulator writes snapshots every N steps (off during timing runs); a
   separate Python or HTML viewer replays them.
5. **Experiments:** speedup and efficiency, static vs dynamic vs guided, real-time factor,
   load imbalance before and after rebalancing, fixed vs max-pressure signals, OpenMP vs CUDA
   as the number of cars grows.
