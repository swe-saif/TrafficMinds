# TrafficMinds - Linux / WSL build.
#   make            serial + OpenMP
#   make mpi        MPI (+ OpenMP inside each process)        needs mpicxx
#   make cuda       CUDA (+ OpenMP for junctions)              needs nvcc and an NVIDIA GPU
#                   GeForce MX150 / GTX 10xx (Pascal): CUDA 12.x only, e.g. make cuda CUDA_ARCH=sm_61
#   make cuda-emu   CUDA code with kernels run on the CPU      no GPU needed
#   make check      every built version must give the serial checksum
CXX       ?= g++
MPICXX    ?= mpicxx
NVCC      ?= nvcc
CUDA_ARCH ?= native
# CUDA 12.x rejects too-new GCC versions: pick a g++ that nvcc accepts (only when building CUDA).
NVCC_HOST ?= $(shell bash scripts/nvcc_host.sh $(NVCC))
CXXFLAGS  ?= -O3 -march=native -std=c++17 -Wall -Wextra
CPPFLAGS  += -Iinclude

CORE    := $(wildcard src/core/*.cpp)
HEADERS := $(wildcard include/tm/*.h)
APP     := src/apps/tm_sim.cpp

.PHONY: all serial omp mpi cuda cuda-emu everything clean check
all: serial omp
serial: bin/tm_serial
omp: bin/tm_omp
mpi: bin/tm_mpi
cuda: bin/tm_cuda
cuda-emu: bin/tm_cuda_emu
everything: all mpi cuda cuda-emu

bin/tm_serial: $(CORE) $(APP) $(HEADERS) | bin
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -Wno-unknown-pragmas $(CORE) $(APP) -o $@

bin/tm_omp: $(CORE) $(APP) $(HEADERS) | bin
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -fopenmp $(CORE) $(APP) -o $@

bin/tm_mpi: $(CORE) src/mpi/tm_mpi.cpp $(HEADERS) | bin
	$(MPICXX) $(CPPFLAGS) $(CXXFLAGS) -fopenmp -DOMPI_SKIP_MPICXX -DMPICH_SKIP_MPICXX $(CORE) src/mpi/tm_mpi.cpp -o $@

bin/tm_cuda: $(CORE) src/cuda/tm_cuda.cu $(HEADERS) | bin
	$(NVCC) $(NVCC_HOST) -O3 -std=c++17 --extended-lambda -Wno-deprecated-gpu-targets -arch=$(CUDA_ARCH) -Xcompiler -fopenmp $(CPPFLAGS) $(CORE) src/cuda/tm_cuda.cu -o $@ -lgomp

bin/tm_cuda_emu: $(CORE) src/cuda/tm_cuda.cu src/cuda/tm_cuda_emu.cpp $(HEADERS) | bin
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -fopenmp $(CORE) src/cuda/tm_cuda_emu.cpp -o $@

bin:
	mkdir -p bin

check:
	@bash scripts/check_same.sh

clean:
	rm -rf bin build
