#pragma once
// Alignment-guarded 256-bit, 128-bit & 64-bit global load/store wrappers.

#include <stdint.h>
#include "common/ptx/mem/global_vec.cuh"

// ----------------------------------------------------------------------------
// Alignment-Guarded 256-Bit / 128-Bit / 64-Bit Global Load & Store Helpers
// ----------------------------------------------------------------------------

__device__ __forceinline__ u32x8 ld_global_256_safe(const void* ptr) {
    if ((reinterpret_cast<uintptr_t>(ptr) & 31u) == 0u) return ld_global_256_ef(ptr);
    u32x8 v;
    if ((reinterpret_cast<uintptr_t>(ptr) & 3u) == 0u) {
        const uint32_t* pu = reinterpret_cast<const uint32_t*>(ptr);
        v.x0 = pu[0];
        v.x1 = pu[1];
        v.x2 = pu[2];
        v.x3 = pu[3];
        v.x4 = pu[4];
        v.x5 = pu[5];
        v.x6 = pu[6];
        v.x7 = pu[7];
    } else {
        const uint16_t* p16 = reinterpret_cast<const uint16_t*>(ptr);
        v.x0 = (uint32_t)p16[0]  | ((uint32_t)p16[1]  << 16);
        v.x1 = (uint32_t)p16[2]  | ((uint32_t)p16[3]  << 16);
        v.x2 = (uint32_t)p16[4]  | ((uint32_t)p16[5]  << 16);
        v.x3 = (uint32_t)p16[6]  | ((uint32_t)p16[7]  << 16);
        v.x4 = (uint32_t)p16[8]  | ((uint32_t)p16[9]  << 16);
        v.x5 = (uint32_t)p16[10] | ((uint32_t)p16[11] << 16);
        v.x6 = (uint32_t)p16[12] | ((uint32_t)p16[13] << 16);
        v.x7 = (uint32_t)p16[14] | ((uint32_t)p16[15] << 16);
    }
    return v;
}

__device__ __forceinline__ u32x8 ld_global_256_nc_safe(const void* ptr) {
    if ((reinterpret_cast<uintptr_t>(ptr) & 31u) == 0u) return ld_global_256_nc(ptr);
    return ld_global_256_safe(ptr);
}

__device__ __forceinline__ void st_global_256_safe(void* ptr, const u32x8& v) {
    if ((reinterpret_cast<uintptr_t>(ptr) & 31u) == 0u) {
        st_global_256_ef(ptr, v);
        return;
    }
    if ((reinterpret_cast<uintptr_t>(ptr) & 3u) == 0u) {
        uint32_t* pu = reinterpret_cast<uint32_t*>(ptr);
        pu[0] = v.x0;
        pu[1] = v.x1;
        pu[2] = v.x2;
        pu[3] = v.x3;
        pu[4] = v.x4;
        pu[5] = v.x5;
        pu[6] = v.x6;
        pu[7] = v.x7;
    } else {
        uint16_t* p16 = reinterpret_cast<uint16_t*>(ptr);
        p16[0]  = (uint16_t)(v.x0 & 0xffffu);
        p16[1]  = (uint16_t)(v.x0 >> 16);
        p16[2]  = (uint16_t)(v.x1 & 0xffffu);
        p16[3]  = (uint16_t)(v.x1 >> 16);
        p16[4]  = (uint16_t)(v.x2 & 0xffffu);
        p16[5]  = (uint16_t)(v.x2 >> 16);
        p16[6]  = (uint16_t)(v.x3 & 0xffffu);
        p16[7]  = (uint16_t)(v.x3 >> 16);
        p16[8]  = (uint16_t)(v.x4 & 0xffffu);
        p16[9]  = (uint16_t)(v.x4 >> 16);
        p16[10] = (uint16_t)(v.x5 & 0xffffu);
        p16[11] = (uint16_t)(v.x5 >> 16);
        p16[12] = (uint16_t)(v.x6 & 0xffffu);
        p16[13] = (uint16_t)(v.x6 >> 16);
        p16[14] = (uint16_t)(v.x7 & 0xffffu);
        p16[15] = (uint16_t)(v.x7 >> 16);
    }
}

__device__ __forceinline__ u32x4 ld_global_128_safe(const void* ptr) {
    if ((reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u) return ld_global_128_ef(ptr);
    const uint8_t* pb = reinterpret_cast<const uint8_t*>(ptr);
    u32x4 v;
    v.x0 = (uint32_t)pb[0]  | ((uint32_t)pb[1]  << 8) | ((uint32_t)pb[2]  << 16) | ((uint32_t)pb[3]  << 24);
    v.x1 = (uint32_t)pb[4]  | ((uint32_t)pb[5]  << 8) | ((uint32_t)pb[6]  << 16) | ((uint32_t)pb[7]  << 24);
    v.x2 = (uint32_t)pb[8]  | ((uint32_t)pb[9]  << 8) | ((uint32_t)pb[10] << 16) | ((uint32_t)pb[11] << 24);
    v.x3 = (uint32_t)pb[12] | ((uint32_t)pb[13] << 8) | ((uint32_t)pb[14] << 16) | ((uint32_t)pb[15] << 24);
    return v;
}

__device__ __forceinline__ void st_global_128_safe(void* ptr, const u32x4& v) {
    uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
    if ((addr & 15u) == 0u) {
        st_global_128_ef(ptr, v);
        return;
    }
    if ((addr & 3u) == 0u) {
        uint32_t* pu = reinterpret_cast<uint32_t*>(ptr);
        pu[0] = v.x0;
        pu[1] = v.x1;
        pu[2] = v.x2;
        pu[3] = v.x3;
    } else if ((addr & 1u) == 0u) {
        uint16_t* p16 = reinterpret_cast<uint16_t*>(ptr);
        p16[0] = static_cast<uint16_t>(v.x0 & 0xffffu);
        p16[1] = static_cast<uint16_t>(v.x0 >> 16);
        p16[2] = static_cast<uint16_t>(v.x1 & 0xffffu);
        p16[3] = static_cast<uint16_t>(v.x1 >> 16);
        p16[4] = static_cast<uint16_t>(v.x2 & 0xffffu);
        p16[5] = static_cast<uint16_t>(v.x2 >> 16);
        p16[6] = static_cast<uint16_t>(v.x3 & 0xffffu);
        p16[7] = static_cast<uint16_t>(v.x3 >> 16);
    } else {
        uint8_t* pb = reinterpret_cast<uint8_t*>(ptr);
        uint32_t ws[4] = {v.x0, v.x1, v.x2, v.x3};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            pb[4 * i + 0] = static_cast<uint8_t>(ws[i] >> 0);
            pb[4 * i + 1] = static_cast<uint8_t>(ws[i] >> 8);
            pb[4 * i + 2] = static_cast<uint8_t>(ws[i] >> 16);
            pb[4 * i + 3] = static_cast<uint8_t>(ws[i] >> 24);
        }
    }
}

__device__ __forceinline__ uint64_t ld_global_64_safe(const uint8_t* p) {
    if ((reinterpret_cast<uintptr_t>(p) & 7u) == 0u) return *reinterpret_cast<const uint64_t*>(p);
    uint32_t lo = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
    uint32_t hi = (uint32_t)p[4] | ((uint32_t)p[5] << 8) | ((uint32_t)p[6] << 16) | ((uint32_t)p[7] << 24);
    return (uint64_t)lo | ((uint64_t)hi << 32);
}

__device__ __forceinline__ void st_global_64_safe(uint8_t* p, uint64_t v) {
    if ((reinterpret_cast<uintptr_t>(p) & 7u) == 0u) {
        *reinterpret_cast<uint64_t*>(p) = v;
        return;
    }
    p[0] = (uint8_t)(v >> 0);
    p[1] = (uint8_t)(v >> 8);
    p[2] = (uint8_t)(v >> 16);
    p[3] = (uint8_t)(v >> 24);
    p[4] = (uint8_t)(v >> 32);
    p[5] = (uint8_t)(v >> 40);
    p[6] = (uint8_t)(v >> 48);
    p[7] = (uint8_t)(v >> 56);
}
