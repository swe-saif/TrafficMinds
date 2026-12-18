// TrafficMinds - counter-based random numbers.
//
// The random slow-down of vehicle i at step t depends only on (seed, i, t),
// never on thread or process order. That makes every version (serial, OpenMP,
// CUDA, MPI) produce bit-identical results, so a single checksum proves the
// parallel versions are correct.
#pragma once
#include <cstdint>

#if defined(__CUDACC__)
#define TM_HD __host__ __device__ __forceinline__
#else
#define TM_HD inline
#endif

namespace tmind {

TM_HD uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

// Uniform float in [0, 1) for vehicle `vid` at step `step`.
TM_HD float uniform01(uint64_t seed, uint32_t vid, uint32_t step) {
    uint64_t h = splitmix64(seed ^ splitmix64((static_cast<uint64_t>(vid) << 32) | step));
    return static_cast<float>(h >> 40) * (1.0f / 16777216.0f);
}

} // namespace tmind
