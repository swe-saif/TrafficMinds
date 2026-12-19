#!/usr/bin/env bash
# OpenMP experiment: threads x schedule, results appended to results/omp.csv
# Usage: scripts/bench_omp.sh [extra simulator flags]
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results
OUT=results/omp.csv
SIZE="--rows 40 --cols 40 --vehicles 120000 --duration 3600 --window 2400 --quiet"
MAXT=$(nproc)

./bin/tm_serial $SIZE --csv $OUT --label baseline "$@" | tail -n 4
# Thread counts to test (override: THREADS="1 2 3" bash scripts/bench_omp.sh). Counts above
# the number of logical CPUs are skipped; 6 / 12 cover a 6-core / 12-thread laptop.
for th in ${THREADS:-1 2 4 6 8 12 16 24 32}; do
  (( th > MAXT )) && continue
  for sch in static dynamic guided; do
    ./bin/tm_omp $SIZE --threads $th --schedule $sch --chunk 4 --csv $OUT --label sched "$@" \
      | grep -E '^(time|checksum)' | tr '\n' ' '
    echo " <- $th threads, $sch"
  done
done
echo "results in $OUT"
