# TrafficMinds - Linux / WSL build.  `make` builds the serial and OpenMP versions.
CXX      ?= g++
CXXFLAGS ?= -O3 -march=native -std=c++17 -Wall -Wextra
CPPFLAGS += -Iinclude

CORE    := $(wildcard src/core/*.cpp)
HEADERS := $(wildcard include/tm/*.h)
APP     := src/apps/tm_sim.cpp

.PHONY: all serial omp clean check
all: serial omp
serial: bin/tm_serial
omp: bin/tm_omp

bin/tm_serial: $(CORE) $(APP) $(HEADERS) | bin
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -Wno-unknown-pragmas $(CORE) $(APP) -o $@

bin/tm_omp: $(CORE) $(APP) $(HEADERS) | bin
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -fopenmp $(CORE) $(APP) -o $@

bin:
	mkdir -p bin

# Quick correctness test: serial and OpenMP must print the same checksum.
check: all
	@./scripts/check_same.sh

clean:
	rm -rf bin build
