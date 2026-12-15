#pragma once
// Shared SM121A (Blackwell GB10) 1-op hardware MUFU math primitives.

#include <math.h>

static constexpr float LOG2E_F = 1.44269504088896340736f;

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

__device__ __forceinline__ float fast_sigmoid_f32(float x) {
    return 0.5f + 0.5f * fast_tanh_f32(0.5f * x);
}

__device__ __forceinline__ float fast_silu_f32(float x) {
    return x * fast_sigmoid_f32(x);
}

__device__ __forceinline__ float fast_gelu_f32(float x) {
    constexpr float K = 0.7978845608028654f; // sqrt(2 / pi)
    float inner = K * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + fast_tanh_f32(inner));
}

__device__ __forceinline__ float fast_gelu_bwd_f32(float x) {
    constexpr float K = 0.7978845608028654f;
    float x2 = x * x;
    float t = fast_tanh_f32(K * (x + 0.044715f * x2 * x));
    float sech2 = 1.0f - t * t;
    float d_inner = K * (1.0f + 0.134145f * x2);
    return 0.5f * (1.0f + t) + 0.5f * x * sech2 * d_inner;
}

__device__ __forceinline__ float safe_softplus_f32(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}
