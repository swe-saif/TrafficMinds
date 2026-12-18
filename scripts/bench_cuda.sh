#!/usr/bin/env bash
# CUDA vs OpenMP for growing numbers of vehicles, results appended to results/cuda.csv
# Usage: scripts/bench_cuda.sh [cpu_threads]
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results
OUT=results/cuda.csv
TH=${1:-$(nproc)}
# grid size grows with the number of vehicles so the city is not just gridlocked
for spec in "40 50000" "80 200000" "120 500000" "160 1000000"; do
  set -- $spec
  SIZE="--rows $1 --cols $1 --vehicles $2 --duration 1800 --window 1200 --quiet"
  echo "--- ${1}x${1} grid, $2 vehicles"
  ./bin/tm_omp  $SIZE --threads $TH --csv $OUT --label "n$2" | grep -E '^(time|phases|checksum)'
  ./bin/tm_cuda $SIZE --threads $TH --csv $OUT --label "n$2" | grep -E '^(time|phases|cuda |checksum)'
done
echo "results in $OUT"
