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
    asm("sin.approx.ftz.2pi.f32 %0, %1;" : "=f"(r) : "f"(cycles));
    return r;
}

__device__ __forceinline__ float fast_cos_2pi_f32(float cycles) {
    float r;
    asm("cos.approx.ftz.2pi.f32 %0, %1;" : "=f"(r) : "f"(cycles));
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
        "  .reg .f32 m0;\n"
        "  max.abs.f32 m0, %1, %2, %3;\n"
        "  max.abs.f32 %0, m0, %4, 0f00000000;\n"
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

__device__ __forceinline__ uint32_t ptx_bf16x2_scale_f32(uint32_t pk, float sc) {
    float a = __uint_as_float((pk & 0xffffu) << 16) * sc;
    float b = __uint_as_float(pk & 0xffff0000u) * sc;
    uint32_t r;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(a), "f"(b));
    return r;
}
