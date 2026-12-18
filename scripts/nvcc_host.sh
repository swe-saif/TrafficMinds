#!/usr/bin/env bash
# Prints the "-ccbin <compiler>" flag nvcc needs, or nothing if the default g++ works.
# CUDA 12.x rejects host compilers that are too new (e.g. CUDA 12.6 accepts GCC <= 13).
NVCC=${1:-nvcc}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
echo 'int main() { return 0; }' > "$tmp/t.cu"
for cc in "" g++-13 g++-12 g++-11 g++-10; do
  if [[ -n "$cc" ]] && ! command -v "$cc" >/dev/null 2>&1; then continue; fi
  if "$NVCC" ${cc:+-ccbin "$cc"} -E "$tmp/t.cu" -o /dev/null >/dev/null 2>&1; then
    [[ -n "$cc" ]] && echo "-ccbin $cc"
    exit 0
  fi
done
echo "nvcc_host.sh: no g++ accepted by $NVCC; install an older one, e.g. sudo apt install g++-13" >&2
