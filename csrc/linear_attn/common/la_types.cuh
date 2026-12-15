#pragma once
// Shared SM121A constants, common PTX includes, and native F32/BF16 scalar I/O helpers
// for GDN (MODE=0), KDA (MODE=1), and SSD/GLA (MODE=2) chunkwise linear-attention kernels.

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>

#include "common/ptx/ptx_mem.cuh"
#include "common/ptx/ptx_math.cuh"
#include "common/ptx/ptx_quant.cuh"
#include "common/swizzle.cuh"
#include "common/ptx/ptx_mma.cuh"
#include "common/reduce.cuh"

static constexpr int BT = 64;

// Bitflags for io_flags parameter (native BF16 or FP32 scalar/gate I/O without intermediate casts)
static constexpr int IO_G_BF16  = 1 << 0;
static constexpr int IO_B_BF16  = 1 << 1;
static constexpr int IO_DG_BF16 = 1 << 2;
static constexpr int IO_DB_BF16 = 1 << 3;

__device__ __forceinline__ float read_f32_or_bf16(const void* ptr, int64_t idx, int is_bf16) {
    return is_bf16
        ? __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(ptr)[idx])
        : reinterpret_cast<const float*>(ptr)[idx];
}

__device__ __forceinline__ void write_f32_or_bf16(void* ptr, int64_t idx, float val, int is_bf16) {
    if (is_bf16) reinterpret_cast<__nv_bfloat16*>(ptr)[idx] = __float2bfloat16(val);
    else         reinterpret_cast<float*>(ptr)[idx] = val;
}
