 // SM121A (Blackwell GB10) Stage B4: Vectorized GVA Head-Reduce + L2Norm-Bwd (launched only when H_v > H_k).

#include "linear_attn/common/la_quant_tiles.cuh"

extern "C" __global__ void linear_gva_l2norm_bwd_kernel(
    const __nv_bfloat16* __restrict__ q_raw,
    const __nv_bfloat16* __restrict__ k_raw,
    const float* __restrict__ q_rstd,
    const float* __restrict__ k_rstd,
    const __nv_bfloat16* __restrict__ dq_hv,
    const __nv_bfloat16* __restrict__ dk_hv,
    __nv_bfloat16* __restrict__ dq_out,
    __nv_bfloat16* __restrict__ dk_out,
    int T_total, int H_k, int H_v, int D_k, int do_l2norm
) {
    int t = blockIdx.x;
    int hk = blockIdx.y;
    if (t >= T_total || hk >= H_k) return;
    int lane = threadIdx.x;
    int G = H_v / H_k;
    int hv0 = hk * G;
    const __nv_bfloat16* qr = q_raw + ((int64_t)t * H_k + hk) * D_k;
    const __nv_bfloat16* kr = k_raw + ((int64_t)t * H_k + hk) * D_k;
    __nv_bfloat16* dqo = dq_out + ((int64_t)t * H_k + hk) * D_k;
    __nv_bfloat16* dko = dk_out + ((int64_t)t * H_k + hk) * D_k;

    float rq = (do_l2norm && q_rstd != nullptr) ? q_rstd[(int64_t)t * H_k + hk] : 1.0f;
    float rk = (do_l2norm && k_rstd != nullptr) ? k_rstd[(int64_t)t * H_k + hk] : 1.0f;

    int n_v8 = (D_k + 7) >> 3;
    float dot_q = 0.0f, dot_k = 0.0f;
    if (do_l2norm) {
        for (int blk = lane; blk < n_v8; blk += 32) {
            int c0 = blk * 8;
            float gq[8] = {0,0,0,0,0,0,0,0}, gk[8] = {0,0,0,0,0,0,0,0};
            for (int g = 0; g < G; ++g) {
                u32x4 pq = load_bf16_vec8(dq_hv + ((int64_t)t * H_v + (hv0 + g)) * D_k, c0, D_k);
                u32x4 pk = load_bf16_vec8(dk_hv + ((int64_t)t * H_v + (hv0 + g)) * D_k, c0, D_k);
                float a, b;
                bf16x2_to_f32x2(pq.x0, a, b);
                gq[0]+=a;
                gq[1]+=b;
                bf16x2_to_f32x2(pq.x1, a, b);
                gq[2]+=a;
                gq[3]+=b;
                bf16x2_to_f32x2(pq.x2, a, b);
                gq[4]+=a;
                gq[5]+=b;
                bf16x2_to_f32x2(pq.x3, a, b);
                gq[6]+=a;
                gq[7]+=b;
                bf16x2_to_f32x2(pk.x0, a, b);
                gk[0]+=a;
                gk[1]+=b;
                bf16x2_to_f32x2(pk.x1, a, b);
                gk[2]+=a;
                gk[3]+=b;
                bf16x2_to_f32x2(pk.x2, a, b);
                gk[4]+=a;
                gk[5]+=b;
                bf16x2_to_f32x2(pk.x3, a, b);
                gk[6]+=a;
                gk[7]+=b;
            }
            u32x4 prq = load_bf16_vec8(qr, c0, D_k);
            u32x4 prk = load_bf16_vec8(kr, c0, D_k);
            float qv[8], kv[8];
            bf16x2_to_f32x2(prq.x0, qv[0], qv[1]);
            bf16x2_to_f32x2(prq.x1, qv[2], qv[3]);
            bf16x2_to_f32x2(prq.x2, qv[4], qv[5]);
            bf16x2_to_f32x2(prq.x3, qv[6], qv[7]);
            bf16x2_to_f32x2(prk.x0, kv[0], kv[1]);
            bf16x2_to_f32x2(prk.x1, kv[2], kv[3]);
            bf16x2_to_f32x2(prk.x2, kv[4], kv[5]);
            bf16x2_to_f32x2(prk.x3, kv[6], kv[7]);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                dot_q = __fmaf_rn(gq[i], qv[i] * rq, dot_q);
                dot_k = __fmaf_rn(gk[i], kv[i] * rk, dot_k);
            }
        }
        dot_q = warp_reduce_sum(dot_q);
        dot_k = warp_reduce_sum(dot_k);
    }
    for (int blk = lane; blk < n_v8; blk += 32) {
        int c0 = blk * 8;
        float gq[8] = {0,0,0,0,0,0,0,0}, gk[8] = {0,0,0,0,0,0,0,0};
        for (int g = 0; g < G; ++g) {
            u32x4 pq = load_bf16_vec8(dq_hv + ((int64_t)t * H_v + (hv0 + g)) * D_k, c0, D_k);
            u32x4 pk = load_bf16_vec8(dk_hv + ((int64_t)t * H_v + (hv0 + g)) * D_k, c0, D_k);
            float a, b;
            bf16x2_to_f32x2(pq.x0, a, b);
            gq[0]+=a;
            gq[1]+=b;
            bf16x2_to_f32x2(pq.x1, a, b);
            gq[2]+=a;
            gq[3]+=b;
            bf16x2_to_f32x2(pq.x2, a, b);
            gq[4]+=a;
            gq[5]+=b;
            bf16x2_to_f32x2(pq.x3, a, b);
            gq[6]+=a;
            gq[7]+=b;
            bf16x2_to_f32x2(pk.x0, a, b);
            gk[0]+=a;
            gk[1]+=b;
            bf16x2_to_f32x2(pk.x1, a, b);
            gk[2]+=a;
            gk[3]+=b;
            bf16x2_to_f32x2(pk.x2, a, b);
            gk[4]+=a;
            gk[5]+=b;
            bf16x2_to_f32x2(pk.x3, a, b);
            gk[6]+=a;
            gk[7]+=b;
        }
        if (do_l2norm) {
            u32x4 prq = load_bf16_vec8(qr, c0, D_k);
            u32x4 prk = load_bf16_vec8(kr, c0, D_k);
            float qv[8], kv[8];
            bf16x2_to_f32x2(prq.x0, qv[0], qv[1]);
            bf16x2_to_f32x2(prq.x1, qv[2], qv[3]);
            bf16x2_to_f32x2(prq.x2, qv[4], qv[5]);
            bf16x2_to_f32x2(prq.x3, qv[6], qv[7]);
            bf16x2_to_f32x2(prk.x0, kv[0], kv[1]);
            bf16x2_to_f32x2(prk.x1, kv[2], kv[3]);
            bf16x2_to_f32x2(prk.x2, kv[4], kv[5]);
            bf16x2_to_f32x2(prk.x3, kv[6], kv[7]);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                gq[i] = (gq[i] - dot_q * (qv[i] * rq)) * rq;
                gk[i] = (gk[i] - dot_k * (kv[i] * rk)) * rk;
            }
        }
        u32x4 oq = {f32x2_to_bf16x2(gq[0], gq[1]), f32x2_to_bf16x2(gq[2], gq[3]),
                    f32x2_to_bf16x2(gq[4], gq[5]), f32x2_to_bf16x2(gq[6], gq[7])};
        u32x4 ok = {f32x2_to_bf16x2(gk[0], gk[1]), f32x2_to_bf16x2(gk[2], gk[3]),
                    f32x2_to_bf16x2(gk[4], gk[5]), f32x2_to_bf16x2(gk[6], gk[7])};
        if (dq_out != nullptr) store_bf16_vec8(dqo, c0, D_k, oq);
        if (dk_out != nullptr) store_bf16_vec8(dko, c0, D_k, ok);
    }
}
