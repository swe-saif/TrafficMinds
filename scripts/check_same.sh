#!/usr/bin/env bash
# Runs one small scenario with every version that is built and checks that all of them
# print the serial checksum. Set MPIRUN to change the launcher (default: mpirun --oversubscribe).
set -uo pipefail
cd "$(dirname "$0")/.."

ARGS="--rows 12 --cols 12 --vehicles 6000 --duration 1200 --window 800 --quiet"
MPIRUN=${MPIRUN:-"mpirun --oversubscribe"}
[[ -x bin/tm_serial ]] || { echo "build first: make"; exit 1; }

# Warn when a binary is older than the sources (e.g. after `make cuda` only).
for b in bin/tm_*; do
  if [[ -n "$(find src include -newer "$b" -name '*.[ch]*' -print -quit)" ]]; then
    echo "WARNING: $b is older than the source code; run 'make everything CUDA_ARCH=...' first"
  fi
done

ref=$(./bin/tm_serial $ARGS | awk '/^checksum/ {print $2}')
printf "%-28s %s\n" "serial (reference)" "$ref"
status=0
check() {  # label, command...
  local label=$1; shift
  local got
  got=$("$@" 2>&1 | awk '/^checksum/ {print $2}')
  local mark="OK"
  [[ "$got" == "$ref" ]] || { mark="MISMATCH"; status=1; }
  printf "%-28s %s  %s\n" "$label" "${got:-<no output>}" "$mark"
}

if [[ -x bin/tm_omp ]]; then
  for th in 1 2 4; do for sch in static dynamic guided; do
    check "openmp $th thr $sch" ./bin/tm_omp $ARGS --threads $th --schedule $sch
  done; done
fi
if [[ -x bin/tm_cuda_emu ]]; then
  check "cuda (cpu emulation)" ./bin/tm_cuda_emu $ARGS --threads 2
fi
if [[ -x bin/tm_cuda ]]; then
  if nvidia-smi >/dev/null 2>&1; then check "cuda (gpu)" ./bin/tm_cuda $ARGS --threads 2
  else echo "cuda (gpu)                   skipped: no NVIDIA GPU visible"; fi
fi
if [[ -x bin/tm_mpi ]]; then
  for np in 1 2 3 4; do
    check "mpi $np procs" $MPIRUN -np $np ./bin/tm_mpi $ARGS --rebalance 50
  done
  check "mpi 2 procs x 2 thr" $MPIRUN -np 2 ./bin/tm_mpi $ARGS --threads 2 --rebalance 50
fi
exit $status
