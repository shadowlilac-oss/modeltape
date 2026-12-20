#pragma once
// Shared SM121A (Blackwell GB10) 1-op hardware MUFU math & BF16x2 arithmetic primitives.

#include <math.h>
#include <stdint.h>

static constexpr float LOG2E_F = 1.44269504088896340736f;
static constexpr float LN2_F = 0.69314718055994530942f;
static constexpr float SQRT_2_OVER_PI_F = 0.79788456080286535588f;

// ----------------------------------------------------------------------------
// Hardware MUFU Transcendentals & Reciprocal / Sqrt
// ----------------------------------------------------------------------------

__device__ __forceinline__ float fast_ex2_f32(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ float fast_tanh_f32(float x) {
    float r;
    asm("tanh.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ float fast_rsqrt_f32(float x) {
    float r;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ float fast_sin_f32(float x) {
    float r;
    asm("sin.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ float fast_cos_f32(float x) {
    float r;
    asm("cos.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

// PTX 9.5 1-op MUFU .2pi trig (cycles = angle / (2*pi)) for zero-range-reduce RoPE.
__device__ __forceinline__ float fast_sin_2pi_f32(float cycles) {
    float r;
    asm("sin.approx.2pi.ftz.f32 %0, %1;" : "=f"(r) : "f"(cycles));
    return r;
}

__device__ __forceinline__ float fast_cos_2pi_f32(float cycles) {
    float r;
    asm("cos.approx.2pi.ftz.f32 %0, %1;" : "=f"(r) : "f"(cycles));
    return r;
}

__device__ __forceinline__ float ptx_rcp_f32(float x) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ float ptx_sqrt_f32(float x) {
    float r;
    asm("sqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ float ptx_lg2_f32(float x) {
    float r;
    asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

// Non-FTZ variants for subnormal-sensitive log-domain variance (e.g. BL4-SR).
__device__ __forceinline__ float ptx_lg2_noftz_f32(float x) {
    float r;
    asm("lg2.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ float ptx_ex2_noftz_f32(float x) {
    float r;
    asm("ex2.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

// ----------------------------------------------------------------------------
// Hardware 3-Input Abs-Max Primitives
// ----------------------------------------------------------------------------

__device__ __forceinline__ float fast_amax4_f32(float a0, float a1, float a2, float a3) {
    float r;
    asm(
        "{\n"
        "  .reg .f32 x0, x1, x2, x3, t0, t1;\n"
        "  abs.f32 x0, %1;\n"
        "  abs.f32 x1, %2;\n"
        "  abs.f32 x2, %3;\n"
        "  abs.f32 x3, %4;\n"
        "  max.f32 t0, x0, x1;\n"
        "  max.f32 t1, x2, x3;\n"
        "  max.f32 %0, t0, t1;\n"
        "}\n"
        : "=f"(r) : "f"(a0), "f"(a1), "f"(a2), "f"(a3)
    );
    return r;
}

__device__ __forceinline__ float fast_amax8_f32(
    float a0, float a1, float a2, float a3,
    float a4, float a5, float a6, float a7
) {
    float r;
    asm(
        "{\n"
        "  .reg .f32 m0, m1, m2;\n"
        "  max.abs.f32 m0, %1, %2, %3;\n"
        "  max.abs.f32 m1, %4, %5, %6;\n"
        "  max.abs.f32 m2, %7, %8, m0;\n"
        "  max.f32 %0, m1, m2;\n"
        "}\n"
        : "=f"(r)
        : "f"(a0), "f"(a1), "f"(a2), "f"(a3), "f"(a4), "f"(a5), "f"(a6), "f"(a7)
    );
    return r;
}

// ----------------------------------------------------------------------------
// Fast Elementwise Activations & Derivatives
// ----------------------------------------------------------------------------

__device__ __forceinline__ float fast_sigmoid_f32(float x) {
    return 0.5f + 0.5f * fast_tanh_f32(0.5f * x);
}

__device__ __forceinline__ float fast_silu_f32(float x) {
    return x * fast_sigmoid_f32(x);
}

__device__ __forceinline__ void fast_silu_val_and_bwd_f32(float x, float& act_out, float& dact_out) {
    float sig = fast_sigmoid_f32(x);
    act_out = x * sig;
    dact_out = sig * (1.0f + x * (1.0f - sig));
}

__device__ __forceinline__ float fast_gelu_f32(float x) {
    float inner = SQRT_2_OVER_PI_F * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + fast_tanh_f32(inner));
}

__device__ __forceinline__ float fast_gelu_bwd_f32(float x) {
    float x2 = x * x;
    float t = fast_tanh_f32(SQRT_2_OVER_PI_F * (x + 0.044715f * x2 * x));
    float sech2 = 1.0f - t * t;
    float d_inner = SQRT_2_OVER_PI_F * (1.0f + 0.134145f * x2);
    return 0.5f * (1.0f + t) + 0.5f * x * sech2 * d_inner;
}

__device__ __forceinline__ void fast_gelu_val_and_bwd_f32(float x, float& act_out, float& dact_out) {
    float x2 = x * x;
    float t = fast_tanh_f32(SQRT_2_OVER_PI_F * (x + 0.044715f * x2 * x));
    float sech2 = 1.0f - t * t;
    float d_inner = SQRT_2_OVER_PI_F * (1.0f + 0.134145f * x2);
    act_out = 0.5f * x * (1.0f + t);
    dact_out = 0.5f * (1.0f + t) + 0.5f * x * sech2 * d_inner;
}

__device__ __forceinline__ float safe_softplus_f32(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

// ----------------------------------------------------------------------------
// Fast 1-Op Packed BF16x2 SIMD Arithmetic (HFMA2.BF16_V2 / F2FP.RELU.BF16)
// ----------------------------------------------------------------------------

__device__ __forceinline__ uint32_t ptx_f32x2_to_bf16x2_relu(float a, float b) {
    uint32_t r;
    asm("cvt.rn.relu.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ uint32_t ptx_bf16x2_add(uint32_t a, uint32_t b) {
    uint32_t r;
    asm("add.rn.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}

__device__ __forceinline__ uint32_t ptx_bf16x2_sub(uint32_t a, uint32_t b) {
    uint32_t r;
    asm("sub.rn.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}

__device__ __forceinline__ uint32_t ptx_bf16x2_mul(uint32_t a, uint32_t b) {
    uint32_t r;
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}

__device__ __forceinline__ uint32_t ptx_bf16x2_fma(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t r;
    asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}

// SM90+/SM121A 2-way packed BF16x2 MUFU transcendentals (2x SFU throughput)
__device__ __forceinline__ uint32_t ptx_ex2_bf16x2(uint32_t a) {
    uint32_t r;
    asm("ex2.approx.ftz.bf16x2 %0, %1;" : "=r"(r) : "r"(a));
    return r;
}

__device__ __forceinline__ uint32_t ptx_tanh_bf16x2(uint32_t a) {
    uint32_t r;
    asm("tanh.approx.bf16x2 %0, %1;" : "=r"(r) : "r"(a));
    return r;
}

__device__ __forceinline__ uint32_t ptx_bf16x2_scale_f32(uint32_t pk, float sc) {
    float a = __uint_as_float((pk & 0xffffu) << 16) * sc;
    float b = __uint_as_float(pk & 0xffff0000u) * sc;
    uint32_t r;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(a), "f"(b));
    return r;
}

// SM12x-exclusive PTX 9.2 4-way packed byte saturating SIMD (1-cycle VIADD.U8 / VIMNMX)
__device__ __forceinline__ uint32_t ptx_sub_sat_u8x4(uint32_t a, uint32_t b) {
    uint32_t r;
    asm("sub.sat.u8x4 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}

__device__ __forceinline__ uint32_t ptx_add_sat_u8x4(uint32_t a, uint32_t b) {
    uint32_t r;
    asm("add.sat.u8x4 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}

__device__ __forceinline__ uint32_t ptx_max_u8x4(uint32_t a, uint32_t b) {
    uint32_t r;
    asm("max.u8x4 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}

// PTX 8.6 (sm_100+ / sm_121a): scalar mixed-precision BF16 -> FP32 FMA (1-op FHFMA.BF16)
__device__ __forceinline__ float ptx_fma_f32_bf16(uint16_t a, uint16_t b, float c) {
    float r;
    asm("fma.rn.f32.bf16 %0, %1, %2, %3;" : "=f"(r) : "h"(a), "h"(b), "f"(c));
    return r;
}

__device__ __forceinline__ float ptx_bf16x2_dot_acc_f32(uint32_t a, uint32_t b, float acc) {
    float r;
    asm(
        "{\n"
        "  .reg .b16 a0, a1, b0, b1;\n"
        "  .reg .f32 t;\n"
        "  mov.b32 {a0, a1}, %1;\n"
        "  mov.b32 {b0, b1}, %2;\n"
        "  fma.rn.f32.bf16 t, a0, b0, %3;\n"
        "  fma.rn.f32.bf16 %0, a1, b1, t;\n"
        "}\n"
        : "=f"(r) : "r"(a), "r"(b), "f"(acc)
    );
    return r;
}
