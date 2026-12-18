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
for th in 1 2 4 8 16 32; do
  (( th > MAXT )) && break
  for sch in static dynamic guided; do
    ./bin/tm_omp $SIZE --threads $th --schedule $sch --chunk 4 --csv $OUT --label sched "$@" \
      | grep -E '^(time|checksum)' | tr '\n' ' '
    echo " <- $th threads, $sch"
  done
done
echo "results in $OUT"
