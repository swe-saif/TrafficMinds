#!/usr/bin/env bash
# One-time setup of the build tools inside WSL2 Ubuntu (run it yourself: bash scripts/setup_wsl.sh).
#
# GPU notes for the GeForce MX150 (Pascal, sm_61):
#   * Install only the normal NVIDIA driver on WINDOWS. Never install a Linux NVIDIA driver in WSL.
#   * CUDA 13.x dropped Pascal, so this installs the CUDA 12.6 toolkit (WSL build, no driver).
set -euo pipefail
CUDA_VER=${CUDA_VER:-12-6}

sudo apt-get update
sudo apt-get install -y build-essential cmake git openmpi-bin libopenmpi-dev python3-matplotlib wget

# CUDA 12.x only accepts GCC <= 13 as host compiler; newer Ubuntu releases ship GCC 14+.
gcc_major=$(gcc -dumpversion | cut -d. -f1)
if (( gcc_major > 13 )); then
  sudo apt-get install -y g++-13 || sudo apt-get install -y g++-12
  echo "Installed an older g++ for nvcc; the Makefile picks it automatically."
fi

if ! command -v nvcc >/dev/null 2>&1; then
  tmp=$(mktemp -d)
  wget -q -O "$tmp/cuda-keyring.deb" \
    https://developer.download.nvidia.com/compute/cuda/repos/wsl-ubuntu/x86_64/cuda-keyring_1.1-1_all.deb
  sudo dpkg -i "$tmp/cuda-keyring.deb"
  sudo apt-get update
  sudo apt-get install -y "cuda-toolkit-$CUDA_VER"
  rm -rf "$tmp"
  dir="/usr/local/cuda-${CUDA_VER/-/.}"
  grep -q "$dir/bin" ~/.bashrc || echo "export PATH=$dir/bin:\$PATH" >> ~/.bashrc
  echo "CUDA installed in $dir. Open a new terminal (or: source ~/.bashrc)."
fi

# glibc >= 2.41 (Ubuntu 25.04+) clashes with CUDA 12.x math headers: patch them once.
glibc_minor=$(ldd --version | head -n 1 | grep -oE '[0-9]+\.[0-9]+$' | cut -d. -f2)
if [[ -n "$glibc_minor" ]] && (( glibc_minor >= 41 )) && command -v nvcc >/dev/null 2>&1; then
  bash "$(dirname "$0")/patch_cuda_glibc.sh"
fi

echo
echo "Check the GPU is visible from WSL:"
nvidia-smi || echo "nvidia-smi failed: update the NVIDIA driver on Windows, then run 'wsl --shutdown' and reopen."
