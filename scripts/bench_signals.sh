#!/usr/bin/env bash
# Signal control experiment: fixed-time vs max-pressure at growing demand -> results/signals.csv
# Usage: bash scripts/bench_signals.sh [threads]
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results
OUT=results/signals.csv
TH=${1:-$(nproc)}
for n in 40000 80000 120000; do
  for sig in fixed maxpressure; do
    ./bin/tm_omp --rows 40 --cols 40 --vehicles $n --duration 3600 --window 2400 --signal $sig \
      --threads $TH --quiet --csv $OUT --label "signals" | grep -E '^(result|            mean)' | tr -s ' ' | tr '\n' ' '
    echo " <- $n cars, $sig"
  done
done
echo "results in $OUT"
