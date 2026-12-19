#!/usr/bin/env bash
# MPI experiment: processes x (rebalancing off / on), results appended to results/mpi.csv
# Usage: scripts/bench_mpi.sh [max_procs] [extra simulator flags]
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results
OUT=results/mpi.csv
MAXP=${1:-$(nproc)}; shift || true
MPIRUN=${MPIRUN:-"mpirun --oversubscribe"}
SIZE="--rows 40 --cols 40 --vehicles 120000 --duration 3600 --window 2400 --quiet"

./bin/tm_serial $SIZE --csv $OUT --label baseline "$@" | grep -E '^(time|checksum)'
# Process counts to test (override: PROCS="1 2 3" bash scripts/bench_mpi.sh). Counts above
# max_procs are skipped.
for np in ${PROCS:-1 2 4 6 8 12 16}; do
  (( np > MAXP )) && continue
  for rb in 0 100; do
    echo "--- $np processes, rebalance every $rb steps"
    $MPIRUN -np $np ./bin/tm_mpi $SIZE --rebalance $rb --csv $OUT --label "rebalance$rb" "$@" \
      | grep -E '^(time|mpi |zones|checksum)'
  done
done
echo "results in $OUT"
