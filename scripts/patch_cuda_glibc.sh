#!/usr/bin/env bash
# Fixes CUDA 12.x headers for glibc >= 2.41/2.42 (Ubuntu 25.04 and newer).
#
# Newer glibc declares cospi, sinpi, rsqrt (+ float versions) as noexcept; CUDA 12.x declares
# them without it, so nvcc stops with "exception specification is incompatible". NVIDIA only
# fixed this in CUDA 13, which no longer supports Pascal GPUs (MX150), so we patch the six
# declarations in crt/math_functions.h. A backup is kept as math_functions.h.orig.
#
# Usage: bash scripts/patch_cuda_glibc.sh            (finds the header from nvcc on PATH)
#        bash scripts/patch_cuda_glibc.sh --undo
#        bash scripts/patch_cuda_glibc.sh /path/to/crt/math_functions.h
set -euo pipefail

H=""
UNDO=0
for a in "$@"; do
  if [[ "$a" == "--undo" ]]; then UNDO=1; else H="$a"; fi
done
if [[ -z "$H" ]]; then
  nvcc_path=$(command -v nvcc) || { echo "nvcc not found on PATH"; exit 1; }
  cuda_home=$(dirname "$(dirname "$(readlink -f "$nvcc_path")")")
  H=$(find "$cuda_home" -path '*include/crt/math_functions.h' 2>/dev/null | head -n 1)
fi
[[ -f "$H" ]] || { echo "cannot find crt/math_functions.h (pass its path as an argument)"; exit 1; }
SUDO=""; [[ -w "$H" ]] || SUDO=sudo

D=$(dirname "$H")
FILES=("$H")
[[ -f "$D/math_functions.hpp" ]] && FILES+=("$D/math_functions.hpp")

if (( UNDO )); then
  for f in "${FILES[@]}"; do
    [[ -f "$f.orig" ]] && { $SUDO cp "$f.orig" "$f"; echo "restored $f"; }
  done
  exit 0
fi
if grep -q "TrafficMinds glibc fix" "$H"; then echo "already patched: $H"; exit 0; fi

FN='(?:sinpi|sinpif|cospi|cospif|rsqrt|rsqrtf)'
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
decl=0; defs=0
for f in "${FILES[@]}"; do
  out="$work/$(basename "$f")"
  {
    if [[ "$f" == "$H" ]]; then
      printf '/* TrafficMinds glibc fix: match glibc >= 2.41 noexcept math declarations */\n'
      printf '#if defined(__cplusplus) && !defined(TM_GLIBC_NOEXCEPT)\n#define TM_GLIBC_NOEXCEPT noexcept(true)\n'
      printf '#elif !defined(TM_GLIBC_NOEXCEPT)\n#define TM_GLIBC_NOEXCEPT\n#endif\n'
    fi
    # device declarations:  extern ... double sinpi(double x);
    # host definitions:     __func__(double sinpi(double a))   (used by the host compiler pass)
    perl -pe "s/^(extern __DEVICE_FUNCTIONS_DECL__ __device_builtin__ (?:double|float)\s+$FN\((?:double|float) x\));/\$1 TM_GLIBC_NOEXCEPT;/;
              s/^(__func__\((?:double|float) $FN\((?:const )?(?:double|float) a\))\)/\$1 TM_GLIBC_NOEXCEPT)/" "$f"
  } > "$out"
  decl=$(( decl + $(grep -c ') TM_GLIBC_NOEXCEPT;' "$out" || true) ))
  defs=$(( defs + $(grep -c ') TM_GLIBC_NOEXCEPT)' "$out" || true) ))
done
if [[ "$decl" != 6 || "$defs" -lt 6 ]]; then
  echo "expected 6 declarations + at least 6 definitions, found $decl + $defs: nothing changed"; exit 1
fi
for f in "${FILES[@]}"; do
  [[ -f "$f.orig" ]] || $SUDO cp "$f" "$f.orig"
  $SUDO cp "$work/$(basename "$f")" "$f"
done
echo "patched $decl declarations + $defs definitions in $D (backups: *.orig; undo with --undo)"
