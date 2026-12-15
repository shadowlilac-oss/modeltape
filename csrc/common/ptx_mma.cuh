#pragma once
// Shared SM121A LDSM + HMMA / QMMA.SF / OMMA.SF Tensor Core primitives.

#include <cuda_bf16.h>
#include <stdint.h>
#include "swizzle.cuh"

__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr) {
    uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(saddr));
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr) {
    uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(saddr));
}

__device__ __forceinline__ void ldmatrix_x2(uint32_t& r0, uint32_t& r1, const void* ptr) {
    uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(saddr));
}

__device__ __forceinline__ void ldmatrix_x2_trans(uint32_t& r0, uint32_t& r1, const void* ptr) {
    uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(saddr));
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ void qmma_sf_16832(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb
) {
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb)
    );
}

__device__ __forceinline__ void omma_sf_16864(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb
) {
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb)
    );
}

template <int K_BYTES>
__device__ __forceinline__ void load_frag_A_fp8_nn(
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3,
    const uint8_t* s_A, int r0, int k0_bytes, int lane
) {
    int mat = lane >> 3, rin = lane & 7;
    ldmatrix_x4(a0, a1, a2, a3, s_A + swz_fp8<K_BYTES>(r0 + (mat & 1) * 8 + rin, k0_bytes + (mat >> 1) * 16));
}

template <int K_BYTES>
__device__ __forceinline__ void load_frag_B_fp8_nt(
    uint32_t& b0, uint32_t& b1,
    const uint8_t* s_B, int n0, int k0_bytes, int lane
) {
    int mat = (lane >> 3) & 1, rin = lane & 7;
    ldmatrix_x2(b0, b1, s_B + swz_fp8<K_BYTES>(n0 + rin, k0_bytes + mat * 16));
}

template <int K_STRIDE>
__device__ __forceinline__ void load_frag_A_nn(
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3,
    const __nv_bfloat16* s_A, int r0, int k0, int lane
) {
    int mat = lane >> 3, rin = lane & 7;
    ldmatrix_x4(a0, a1, a2, a3, s_A + swz_idx<K_STRIDE>(r0 + (mat & 1) * 8 + rin, k0 + (mat >> 1) * 8));
}

template <int M_STRIDE>
__device__ __forceinline__ void load_frag_A_tn(
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3,
    const __nv_bfloat16* s_A, int m0, int k0, int lane
) {
    int mat = lane >> 3, rin = lane & 7;
    ldmatrix_x4_trans(a0, a1, a2, a3, s_A + swz_idx<M_STRIDE>(k0 + (mat >> 1) * 8 + rin, m0 + (mat & 1) * 8));
}

template <int K_STRIDE>
__device__ __forceinline__ void load_frag_B_nt(
    uint32_t& b0, uint32_t& b1,
    const __nv_bfloat16* s_B, int n0, int k0, int lane
) {
    int mat = (lane >> 3) & 1, rin = lane & 7;
    ldmatrix_x2(b0, b1, s_B + swz_idx<K_STRIDE>(n0 + rin, k0 + mat * 8));
}

template <int N_STRIDE>
__device__ __forceinline__ void load_frag_B_nn(
    uint32_t& b0, uint32_t& b1,
    const __nv_bfloat16* s_B, int k0, int n0, int lane
) {
    int mat = (lane >> 3) & 1, rin = lane & 7;
    ldmatrix_x2_trans(b0, b1, s_B + swz_idx<N_STRIDE>(k0 + mat * 8 + rin, n0));
}
