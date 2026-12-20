#pragma once
// Shared SM121A LDSM / STSM + HMMA / QMMA.SF / QMMA.SF.SP / OMMA.SF / OMMA.SF.SP Tensor Core primitives.

#include <cuda_bf16.h>
#include <stdint.h>
#include "common/swizzle.cuh"

// ----------------------------------------------------------------------------
// Matrix Shared-Memory Load / Store (LDSM x1/x2/x4 + STSM x4)
// ----------------------------------------------------------------------------

__device__ __forceinline__ void ldmatrix_x1(uint32_t& r0, const void* ptr) {
    uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x1.shared.b16 {%0}, [%1];\n"
                 : "=r"(r0) : "r"(saddr));
}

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

// Direct uint32_t shared-address LDSM / STSM (zero cvta overhead in TMA GEMM/MoE inner loops).
// MUST be `asm volatile` so NVCC/LLVM never hoists/CSEs or sinks SMEM loads across mbarrier.wait/arrive!
__device__ __forceinline__ void ptx_ldmatrix_x1_saddr(uint32_t& r0, uint32_t saddr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x1.shared::cta.b16 {%0}, [%1];\n"
                 : "=r"(r0) : "r"(saddr));
}

__device__ __forceinline__ void ptx_ldmatrix_x2_saddr(uint32_t& r0, uint32_t& r1, uint32_t saddr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared::cta.b16 {%0, %1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(saddr));
}

__device__ __forceinline__ void ptx_ldmatrix_x2_trans_saddr(uint32_t& r0, uint32_t& r1, uint32_t saddr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared::cta.b16 {%0, %1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(saddr));
}

__device__ __forceinline__ void ptx_ldmatrix_x4_saddr(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t saddr
) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared::cta.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(saddr));
}

__device__ __forceinline__ void ptx_ldmatrix_x4_trans_saddr(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t saddr
) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared::cta.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(saddr));
}

// SM120/SM121A native 8-bit matrix transpose load (LDSM.8.MT1616.2):
// Zero-transpose FP8 B-operand loader for QMMA.SF.16832 (pair (r0, r2) for N=0..7 and (r1, r3) for N=8..15).
__device__ __forceinline__ void ptx_ldmatrix_m16n16_x2_trans_b8_saddr(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t saddr
) {
    asm volatile(
        "ldmatrix.sync.aligned.m16n16.x2.trans.shared::cta.b8 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(saddr)
    );
}

__device__ __forceinline__ void ptx_stmatrix_x4_saddr(
    uint32_t saddr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3
) {
    asm volatile("stmatrix.sync.aligned.m8n8.x4.shared::cta.b16 [%0], {%1, %2, %3, %4};\n"
                 :: "r"(saddr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}

__device__ __forceinline__ void ptx_stmatrix_x4_trans_saddr(
    uint32_t saddr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3
) {
    asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared::cta.b16 [%0], {%1, %2, %3, %4};\n"
                 :: "r"(saddr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}

__device__ __forceinline__ void ptx_stmatrix_m16n8_x2_trans_b8_saddr(
    uint32_t saddr, uint32_t r0, uint32_t r1
) {
    asm volatile("stmatrix.sync.aligned.m16n8.x2.trans.shared::cta.b8 [%0], {%1, %2};\n"
                 :: "r"(saddr), "r"(r0), "r"(r1) : "memory");
}

// ----------------------------------------------------------------------------
// BF16 HMMA.16816.F32
// ----------------------------------------------------------------------------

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

// ----------------------------------------------------------------------------
// Per-Tensor FP8 E4M3 Tensor Core MMA (QMMA.16832 — zero block-scale overhead)
// ----------------------------------------------------------------------------

__device__ __forceinline__ void ptx_qmma_16832(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

// ----------------------------------------------------------------------------
// Block-Scaled MXFP8 & NVFP4 / MXFP4 Tensor Core MMAs (Dense & Structured Sparse)
// ----------------------------------------------------------------------------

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

// Compile-time {BID, TID} parameterized QMMA.SF.16832 (Dense MXFP8 E4M3 + UE8M0 1X).
template <int BID_A, int TID_A, int BID_B, int TID_B>
__device__ __forceinline__ void ptx_qmma_sf_16832(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb
) {
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%12,%13}, {%11}, {%14,%15};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(sfa), "r"(sfb), "n"(BID_A), "n"(TID_A), "n"(BID_B), "n"(TID_B)
    );
}

// Compile-time {BID, TID} parameterized QMMA.SF.SP.16864 (2:4 Sparse MXFP8 E4M3 + UE8M0 1X).
template <int BID_A, int TID_A, int BID_B, int TID_B>
__device__ __forceinline__ void ptx_qmma_sf_sp_16864(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3,
    uint32_t e_meta, uint32_t sfa, uint32_t sfb
) {
    asm volatile(
        "mma.sp::ordered_metadata.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X"
        ".m16n8k64.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9,%10,%11}, {%0,%1,%2,%3}, "
        "%12, 0x0, {%13}, {%15,%16}, {%14}, {%17,%18};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1), "r"(b2), "r"(b3),
          "r"(e_meta), "r"(sfa), "r"(sfb),
          "n"(BID_A), "n"(TID_A), "n"(BID_B), "n"(TID_B)
    );
}

// Compile-time {BID, TID} parameterized OMMA.SF.16864 (Dense NVFP4 E2M1 + UE4M3 4X).
template <int BID_A, int TID_A, int BID_B, int TID_B>
__device__ __forceinline__ void ptx_omma_sf_16864(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb
) {
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%12,%13}, {%11}, {%14,%15};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(sfa), "r"(sfb), "n"(BID_A), "n"(TID_A), "n"(BID_B), "n"(TID_B)
    );
}

// Compile-time {BID, TID} parameterized OMMA.SF.16864.E8.4X (PTX 9.1 Block-16 FP4 E2M1 + UE8M0 4X:
// full FP32 exponent range per 16-elem block, ZERO per-tensor amax / outer scale, full 500 TF on GB10!).
template <int BID_A, int TID_A, int BID_B, int TID_B>
__device__ __forceinline__ void ptx_omma_sf_16864_e8(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb
) {
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%12,%13}, {%11}, {%14,%15};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(sfa), "r"(sfb), "n"(BID_A), "n"(TID_A), "n"(BID_B), "n"(TID_B)
    );
}

// Compile-time {BID, TID} parameterized OMMA.SF.SP.168128.E8.4X (PTX 9.1 sm_121a 4:8 Sparse FP4 + UE8M0 4X).
template <int BID_A, int TID_A, int BID_B, int TID_B>
__device__ __forceinline__ void ptx_omma_sf_sp_168128_e8(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3,
    uint32_t e_meta, uint32_t sfa, uint32_t sfb
) {
    asm volatile(
        "mma.sp::ordered_metadata.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X"
        ".m16n8k128.row.col.f32.e2m1.e2m1.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9,%10,%11}, {%0,%1,%2,%3}, "
        "%12, 0x0, {%13}, {%15,%16}, {%14}, {%17,%18};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1), "r"(b2), "r"(b3),
          "r"(e_meta), "r"(sfa), "r"(sfb),
          "n"(BID_A), "n"(TID_A), "n"(BID_B), "n"(TID_B)
    );
}

// Compile-time {BID, TID} parameterized OMMA.SF.16864 (Dense OCP MXFP4 E2M1 + UE8M0 2X).
template <int BID_A, int TID_A, int BID_B, int TID_B>
__device__ __forceinline__ void ptx_omma_sf_16864_mxfp4(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb
) {
    asm volatile(
        "mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%12,%13}, {%11}, {%14,%15};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(sfa), "r"(sfb), "n"(BID_A), "n"(TID_A), "n"(BID_B), "n"(TID_B)
    );
}

// Compile-time {BID, TID} parameterized OMMA.SF.SP.168128 (4:8 Sparse NVFP4 E2M1 + UE4M3 4X).
template <int BID_A, int TID_A, int BID_B, int TID_B>
__device__ __forceinline__ void ptx_omma_sf_sp_168128(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3,
    uint32_t e_meta, uint32_t sfa, uint32_t sfb
) {
    asm volatile(
        "mma.sp::ordered_metadata.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X"
        ".m16n8k128.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9,%10,%11}, {%0,%1,%2,%3}, "
        "%12, 0x0, {%13}, {%15,%16}, {%14}, {%17,%18};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1), "r"(b2), "r"(b3),
          "r"(e_meta), "r"(sfa), "r"(sfb),
          "n"(BID_A), "n"(TID_A), "n"(BID_B), "n"(TID_B)
    );
}

// ----------------------------------------------------------------------------
// Swizzled Fragment Loaders (FP8 & BF16)
// ----------------------------------------------------------------------------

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
