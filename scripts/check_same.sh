#!/usr/bin/env bash
# Runs the same small scenario with every built version and checks the checksums match.
set -euo pipefail
cd "$(dirname "$0")/.."

ARGS="--rows 12 --cols 12 --vehicles 6000 --duration 1200 --window 800 --quiet"
ref=$(./bin/tm_serial $ARGS | awk '/^checksum/ {print $2}')
echo "serial                  $ref"
status=0
for th in 1 2 4; do
  for sch in static dynamic guided; do
    got=$(./bin/tm_omp $ARGS --threads $th --schedule $sch | awk '/^checksum/ {print $2}')
    mark="OK"; [[ "$got" == "$ref" ]] || { mark="MISMATCH"; status=1; }
    printf "openmp %d thr %-8s %s  %s\n" "$th" "$sch" "$got" "$mark"
  done
done
exit $status
