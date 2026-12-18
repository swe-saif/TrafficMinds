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

## Data structures (structure of arrays)

`Vehicles` stores one array per field (`edge`, `cell`, `speed`, `route_off`, `route_pos`, ...).
Routes are flattened into one `route_edges` array. This layout is coalesced on the GPU and easy
to pack into MPI messages.

## Roadmap

1. **Done:** core model, serial baseline, OpenMP version, checksum test, OpenMP benchmark script.
2. **CUDA (Member 1):** `src/cuda/vehicles.cu` with kernels for `phase_vehicles` and
   `phase_occupancy`; arrays stay on the GPU and only the junction data goes back and forth.
   Target: the same checksum as serial.
3. **MPI (Member 2):** split the grid into zones (one block of junctions per rank). Each step,
   send vehicles that crossed into a neighbour's zone (`MPI_Isend`/`MPI_Irecv`) and exchange
   boundary-road queues for max-pressure. Every N steps, `MPI_Allgather` the load and move
   border columns from busy zones to neighbours. `MPI_Reduce` the statistics.
4. **Data (Member 3):** `tools/tlc_to_trips.py` converting NYC TLC trips into the trips CSV
   (`depart,origin_row,origin_col,dest_row,dest_col`) read by `--trips`.
5. **Viewer:** the simulator writes snapshots every N steps (off during timing runs); a
   separate Python or HTML viewer replays them.
6. **Experiments:** speedup and efficiency, static vs dynamic vs guided, real-time factor,
   load imbalance before and after rebalancing, fixed vs max-pressure signals.
