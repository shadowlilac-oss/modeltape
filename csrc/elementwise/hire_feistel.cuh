#pragma once
// Bijective 4-round cycle-walking Feistel permutation on [0, V) for GPU-only HiRE sampling (0 duplicates, 0 CPU sync).

#include <stdint.h>

__device__ __forceinline__ uint32_t mt_feistel_round(uint32_t x, uint32_t k) {
    uint32_t h = (x ^ k) * 0x9e3779b1u;
    h ^= h >> 16;
    h *= 0x85ebca6bu;
    h ^= h >> 13;
    return h;
}

__device__ __forceinline__ uint32_t mt_feistel_perm(
    uint32_t i, uint32_t V, uint32_t half_bits, uint32_t half_mask, uint32_t seed
) {
    uint32_t x = i;
    do {
        uint32_t L = (x >> half_bits) & half_mask;
        uint32_t R = x & half_mask;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            uint32_t f = mt_feistel_round(R, seed + (uint32_t)r * 0x7f4a7c15u) & half_mask;
            uint32_t nL = R;
            uint32_t nR = L ^ f;
            L = nL;
            R = nR;
        }
        x = (L << half_bits) | R;
    } while (x >= V);
    return x;
}
