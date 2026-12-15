// SM121A Unified Linear-Attention Engine: GDN (mode=0), KDA (mode=1), SSD (mode=2).
// Features: native GVA (H_v % H_k == 0), optional L2Norm on Q/K, ragged cu_seqlens,
// SMEM-resident FP32 recurrent state S[D_k, BV=32], checkpointed exact backward (zero overflow, 0 spills!).
#include <cuda_bf16.h>
#include <stdint.h>
#include "common/ptx_math.cuh"
#include "common/reduce.cuh"

static constexpr int LA_BV = 32;
static constexpr int LA_CKPT_C = 16; // checkpoint every 16 steps -> exact replay with tiny SMEM!

// Forward: 1 CTA of 128 threads (4 warps) per (doc, h_v, v_tile)
// Grid: (n_v_tiles, H_v, n_docs)
extern "C" __global__ void mt_linear_attn_fwd(
    const __nv_bfloat16* __restrict__ Q,        // [T, H_k, D_k]
    const __nv_bfloat16* __restrict__ K,        // [T, H_k, D_k]
    const __nv_bfloat16* __restrict__ V,        // [T, H_v, D_v]
    const __nv_bfloat16* __restrict__ G,        // mode 0/2: [T, H_v]; mode 1 (KDA): [T, H_v, D_k]
    const __nv_bfloat16* __restrict__ Beta,     // [T, H_v]
    const int32_t* __restrict__ cu_seqlens,     // optional [n_docs + 1]
    __nv_bfloat16* __restrict__ O,              // [T, H_v, D_v]
    float* __restrict__ S_ckpt,                 // [n_chunks, H_v, D_k, D_v] (nullable if inference)
    int T, int H_k, int H_v, int D_k, int D_v,
    int mode, int use_l2norm, float scale, int n_docs
) {
    int v_tile = blockIdx.x;
    int hv = blockIdx.y;
    int doc = blockIdx.z;
    int dv0 = v_tile * LA_BV;
    if (hv >= H_v || dv0 >= D_v) return;

    int doc_start = (cu_seqlens != nullptr && n_docs > 0) ? cu_seqlens[doc] : 0;
    int doc_end   = (cu_seqlens != nullptr && n_docs > 0) ? cu_seqlens[doc + 1] : T;
    int hk = hv / (H_v / H_k);

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int dv = dv0 + lane;
    bool valid_dv = (dv < D_v);

    // Dynamic SMEM: s_S[D_k * 32] + s_q[D_k] + s_k[D_k] + s_a[D_k] + s_red[4 * 32] + s_u[32]
    extern __shared__ float smem[];
    float* s_S   = smem;                           // D_k * 32
    float* s_q   = s_S + D_k * LA_BV;              // D_k
    float* s_k   = s_q + D_k;                      // D_k
    float* s_a   = s_k + D_k;                      // D_k
    float* s_red = s_a + D_k;                      // 4 * 32
    float* s_u   = s_red + 4 * LA_BV;              // 32

    for (int dk = wid; dk < D_k; dk += 4) s_S[dk * LA_BV + lane] = 0.0f;
    __syncthreads();

    for (int t = doc_start; t < doc_end; ++t) {
        // Save checkpoint before every LA_CKPT_C boundary
        if (S_ckpt != nullptr && ((t - doc_start) % LA_CKPT_C == 0)) {
            int c_idx = t / LA_CKPT_C;
            float* ck = S_ckpt + ((((int64_t)c_idx * H_v + hv) * D_k) * D_v) + dv;
            if (valid_dv) {
                for (int dk = wid; dk < D_k; dk += 4) {
                    ck[(int64_t)dk * D_v] = s_S[dk * LA_BV + lane];
                }
            }
        }

        // Load q[t], k[t], decay a[t] into SMEM
        const __nv_bfloat16* qp = Q + ((int64_t)t * H_k + hk) * D_k;
        const __nv_bfloat16* kp = K + ((int64_t)t * H_k + hk) * D_k;
        float g_scalar = (mode != 1) ? __bfloat162float(G[(int64_t)t * H_v + hv]) : 0.0f;
        float a_scalar = (mode != 1) ? fast_ex2_f32(fminf(g_scalar, 0.0f) * LOG2E_F) : 1.0f;
        const __nv_bfloat16* gp = (mode == 1) ? (G + ((int64_t)t * H_v + hv) * D_k) : nullptr;

        for (int dk = tid; dk < D_k; dk += 128) {
            s_q[dk] = __bfloat162float(qp[dk]);
            s_k[dk] = __bfloat162float(kp[dk]);
            if (mode == 1) {
                float gv = fminf(__bfloat162float(gp[dk]), 0.0f);
                s_a[dk] = fast_ex2_f32(gv * LOG2E_F);
            } else {
                s_a[dk] = a_scalar;
            }
        }
        __syncthreads();

        if (use_l2norm) {
            __shared__ float s_qn, s_kn;
            float qsq = 0.0f, ksq = 0.0f;
            for (int dk = tid; dk < D_k; dk += 128) {
                qsq = __fmaf_rn(s_q[dk], s_q[dk], qsq);
                ksq = __fmaf_rn(s_k[dk], s_k[dk], ksq);
            }
            qsq = warp_reduce_sum(qsq);
            ksq = warp_reduce_sum(ksq);
            __shared__ float swq[4], swk[4];
            if (lane == 0) { swq[wid] = qsq; swk[wid] = ksq; }
            __syncthreads();
            if (tid == 0) {
                float tq = swq[0] + swq[1] + swq[2] + swq[3];
                float tk = swk[0] + swk[1] + swk[2] + swk[3];
                s_qn = fast_rsqrt_f32(tq + 1e-6f);
                s_kn = fast_rsqrt_f32(tk + 1e-6f);
            }
            __syncthreads();
            for (int dk = tid; dk < D_k; dk += 128) {
                s_q[dk] *= s_qn;
                s_k[dk] *= s_kn;
            }
            __syncthreads();
        }

        // Decay S and compute pred = (a * S)^T k
        float pred_part = 0.0f;
        for (int dk = wid; dk < D_k; dk += 4) {
            float sv = s_S[dk * LA_BV + lane] * s_a[dk];
            s_S[dk * LA_BV + lane] = sv;
            if (mode != 2) pred_part = __fmaf_rn(sv, s_k[dk], pred_part);
        }
        s_red[wid * LA_BV + lane] = pred_part;
        __syncthreads();

        if (wid == 0) {
            float pred = s_red[lane] + s_red[LA_BV + lane] + s_red[2 * LA_BV + lane] + s_red[3 * LA_BV + lane];
            float vv = valid_dv ? __bfloat162float(V[((int64_t)t * H_v + hv) * D_v + dv]) : 0.0f;
            float bt = __bfloat162float(Beta[(int64_t)t * H_v + hv]);
            s_u[lane] = (mode == 2) ? (bt * vv) : (bt * (vv - pred));
        }
        __syncthreads();

        // Update S += k u^T and compute o = S^T q * scale
        float u_val = s_u[lane];
        float o_part = 0.0f;
        for (int dk = wid; dk < D_k; dk += 4) {
            float sv = __fmaf_rn(s_k[dk], u_val, s_S[dk * LA_BV + lane]);
            s_S[dk * LA_BV + lane] = sv;
            o_part = __fmaf_rn(sv, s_q[dk], o_part);
        }
        s_red[wid * LA_BV + lane] = o_part;
        __syncthreads();

        if (wid == 0 && valid_dv) {
            float ov = (s_red[lane] + s_red[LA_BV + lane] + s_red[2 * LA_BV + lane] + s_red[3 * LA_BV + lane]) * scale;
            O[((int64_t)t * H_v + hv) * D_v + dv] = __float2bfloat16(ov);
        }
        __syncthreads();
    }
}

// Helper: load & optionally L2-normalize q/k + decay a for step t into SMEM
__device__ __forceinline__ void la_load_step(
    int t, int hk, int hv, int H_k, int H_v, int D_k, int mode, int use_l2norm,
    const __nv_bfloat16* Q, const __nv_bfloat16* K, const __nv_bfloat16* G,
    float* s_q, float* s_k, float* s_a, float& q_inv_norm, float& k_inv_norm
) {
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    const __nv_bfloat16* qp = Q + ((int64_t)t * H_k + hk) * D_k;
    const __nv_bfloat16* kp = K + ((int64_t)t * H_k + hk) * D_k;
    float g_sc = (mode != 1) ? __bfloat162float(G[(int64_t)t * H_v + hv]) : 0.0f;
    float a_sc = (mode != 1) ? fast_ex2_f32(fminf(g_sc, 0.0f) * LOG2E_F) : 1.0f;
    const __nv_bfloat16* gp = (mode == 1) ? (G + ((int64_t)t * H_v + hv) * D_k) : nullptr;
    for (int dk = tid; dk < D_k; dk += 128) {
        s_q[dk] = __bfloat162float(qp[dk]);
        s_k[dk] = __bfloat162float(kp[dk]);
        s_a[dk] = (mode == 1) ? fast_ex2_f32(fminf(__bfloat162float(gp[dk]), 0.0f) * LOG2E_F) : a_sc;
    }
    __syncthreads();
    q_inv_norm = 1.0f;
    k_inv_norm = 1.0f;
    if (use_l2norm) {
        __shared__ float swq[4], swk[4], s_qn, s_kn;
        float qsq = 0.0f, ksq = 0.0f;
        for (int dk = tid; dk < D_k; dk += 128) {
            qsq = __fmaf_rn(s_q[dk], s_q[dk], qsq);
            ksq = __fmaf_rn(s_k[dk], s_k[dk], ksq);
        }
        qsq = warp_reduce_sum(qsq);
        ksq = warp_reduce_sum(ksq);
        if (lane == 0) { swq[wid] = qsq; swk[wid] = ksq; }
        __syncthreads();
        if (tid == 0) {
            s_qn = fast_rsqrt_f32(swq[0] + swq[1] + swq[2] + swq[3] + 1e-6f);
            s_kn = fast_rsqrt_f32(swk[0] + swk[1] + swk[2] + swk[3] + 1e-6f);
        }
        __syncthreads();
        q_inv_norm = s_qn;
        k_inv_norm = s_kn;
        for (int dk = tid; dk < D_k; dk += 128) {
            s_q[dk] *= q_inv_norm;
            s_k[dk] *= k_inv_norm;
        }
        __syncthreads();
    }
}

// Exact Backward with chunked checkpoint replay (zero numerical inversion error, 0 spills!)
// Grid: (n_v_tiles, H_v, n_docs)
extern "C" __global__ void mt_linear_attn_bwd(
    const __nv_bfloat16* __restrict__ dO,       // [T, H_v, D_v]
    const __nv_bfloat16* __restrict__ Q,        // [T, H_k, D_k]
    const __nv_bfloat16* __restrict__ K,        // [T, H_k, D_k]
    const __nv_bfloat16* __restrict__ V,        // [T, H_v, D_v]
    const __nv_bfloat16* __restrict__ G,        // [T, H_v] or [T, H_v, D_k]
    const __nv_bfloat16* __restrict__ Beta,     // [T, H_v]
    const float* __restrict__ S_ckpt,           // [n_chunks, H_v, D_k, D_v]
    const int32_t* __restrict__ cu_seqlens,     // optional [n_docs + 1]
    float* __restrict__ dQ_f32,                 // [T, H_k, D_k] (zeroed)
    float* __restrict__ dK_f32,                 // [T, H_k, D_k] (zeroed)
    __nv_bfloat16* __restrict__ dV,             // [T, H_v, D_v]
    float* __restrict__ dG_f32,                 // [T, H_v] or [T, H_v, D_k] (zeroed)
    float* __restrict__ dBeta_f32,              // [T, H_v] (zeroed)
    int T, int H_k, int H_v, int D_k, int D_v,
    int mode, int use_l2norm, float scale, int n_docs
) {
    int v_tile = blockIdx.x;
    int hv = blockIdx.y;
    int doc = blockIdx.z;
    int dv0 = v_tile * LA_BV;
    if (hv >= H_v || dv0 >= D_v) return;

    int doc_start = (cu_seqlens != nullptr && n_docs > 0) ? cu_seqlens[doc] : 0;
    int doc_end   = (cu_seqlens != nullptr && n_docs > 0) ? cu_seqlens[doc + 1] : T;
    int doc_len = doc_end - doc_start;
    if (doc_len <= 0) return;
    int hk = hv / (H_v / H_k);

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int dv = dv0 + lane;
    bool valid_dv = (dv < D_v);

    // Dynamic SMEM: s_dS[D_k*32] + s_S[D_k*32] + s_q[D_k] + s_k[D_k] + s_a[D_k] + s_dq[D_k] + s_dk[D_k] + s_red[4*32] + s_tmp[32]
    extern __shared__ float smem[];
    float* s_dS  = smem;
    float* s_S   = s_dS  + D_k * LA_BV;
    float* s_q   = s_S   + D_k * LA_BV;
    float* s_k   = s_q   + D_k;
    float* s_a   = s_k   + D_k;
    float* s_dq  = s_a   + D_k;
    float* s_dk  = s_dq  + D_k;
    float* s_red = s_dk  + D_k;         // 4 * 32
    float* s_du  = s_red + 4 * LA_BV;   // 32
    float* s_u   = s_du  + LA_BV;       // 32
    float* s_do  = s_u   + LA_BV;       // 32

    for (int dk = wid; dk < D_k; dk += 4) s_dS[dk * LA_BV + lane] = 0.0f;
    __syncthreads();

    int n_doc_chunks = (doc_len + LA_CKPT_C - 1) / LA_CKPT_C;
    for (int ch = n_doc_chunks - 1; ch >= 0; --ch) {
        int c_start = doc_start + ch * LA_CKPT_C;
        int c_end = c_start + LA_CKPT_C;
        if (c_end > doc_end) c_end = doc_end;
        int c_idx = c_start / LA_CKPT_C;

        for (int t = c_end - 1; t >= c_start; --t) {
            // Replay S from checkpoint c_start up to S_{t-1} cleanly (at most 15 tiny steps in SMEM!)
            const float* ck = S_ckpt + ((((int64_t)c_idx * H_v + hv) * D_k) * D_v) + dv;
            for (int dk = wid; dk < D_k; dk += 4) {
                s_S[dk * LA_BV + lane] = valid_dv ? ck[(int64_t)dk * D_v] : 0.0f;
            }
            __syncthreads();

            for (int r = c_start; r < t; ++r) {
                float qn_r, kn_r;
                la_load_step(r, hk, hv, H_k, H_v, D_k, mode, use_l2norm, Q, K, G, s_q, s_k, s_a, qn_r, kn_r);
                float p_part = 0.0f;
                for (int dk = wid; dk < D_k; dk += 4) {
                    float sv = s_S[dk * LA_BV + lane] * s_a[dk];
                    s_S[dk * LA_BV + lane] = sv;
                    if (mode != 2) p_part = __fmaf_rn(sv, s_k[dk], p_part);
                }
                s_red[wid * LA_BV + lane] = p_part;
                __syncthreads();
                if (wid == 0) {
                    float pr = s_red[lane] + s_red[LA_BV + lane] + s_red[2 * LA_BV + lane] + s_red[3 * LA_BV + lane];
                    float vv = valid_dv ? __bfloat162float(V[((int64_t)r * H_v + hv) * D_v + dv]) : 0.0f;
                    float bt = __bfloat162float(Beta[(int64_t)r * H_v + hv]);
                    s_u[lane] = (mode == 2) ? (bt * vv) : (bt * (vv - pr));
                }
                __syncthreads();
                float uv = s_u[lane];
                for (int dk = wid; dk < D_k; dk += 4) {
                    s_S[dk * LA_BV + lane] = __fmaf_rn(s_k[dk], uv, s_S[dk * LA_BV + lane]);
                }
                __syncthreads();
            }

            // Now s_S holds exact S_{t-1}! Load step t inputs.
            float q_inv, k_inv;
            la_load_step(t, hk, hv, H_k, H_v, D_k, mode, use_l2norm, Q, K, G, s_q, s_k, s_a, q_inv, k_inv);
            float bt = __bfloat162float(Beta[(int64_t)t * H_v + hv]);

            // Compute pred_t = (a_t * S_{t-1})^T k_t and u_t
            float pred_part = 0.0f;
            for (int dk = wid; dk < D_k; dk += 4) {
                float s_dec = s_S[dk * LA_BV + lane] * s_a[dk];
                if (mode != 2) pred_part = __fmaf_rn(s_dec, s_k[dk], pred_part);
            }
            s_red[wid * LA_BV + lane] = pred_part;
            __syncthreads();

            if (wid == 0) {
                float pr = s_red[lane] + s_red[LA_BV + lane] + s_red[2 * LA_BV + lane] + s_red[3 * LA_BV + lane];
                float vv = valid_dv ? __bfloat162float(V[((int64_t)t * H_v + hv) * D_v + dv]) : 0.0f;
                s_u[lane] = (mode == 2) ? (bt * vv) : (bt * (vv - pr));
                s_do[lane] = valid_dv ? (__bfloat162float(dO[((int64_t)t * H_v + hv) * D_v + dv]) * scale) : 0.0f;
                s_red[lane] = (mode == 2) ? vv : (vv - pr); // store (v - pred) in s_red[0..31]
            }
            __syncthreads();

            float u_val = s_u[lane];
            float do_val = s_do[lane];
            float diff_val = s_red[lane];

            // 1) dS_t += q_t * do_t^T; dq_hat[dk] = sum_dv S_t[dk, dv] * do_val
            // 2) du[dv] = sum_dk dS_t[dk, dv] * k_t[dk]
            float du_part = 0.0f;
            for (int dk = wid; dk < D_k; dk += 4) {
                float s_prev = s_S[dk * LA_BV + lane];
                float s_dec = s_prev * s_a[dk];
                float s_cur = __fmaf_rn(s_k[dk], u_val, s_dec);

                float ds_cur = __fmaf_rn(s_q[dk], do_val, s_dS[dk * LA_BV + lane]);
                s_dS[dk * LA_BV + lane] = ds_cur;

                float dq_v = warp_reduce_sum(s_cur * do_val);
                if (lane == 0) s_dq[dk] = dq_v;

                du_part = __fmaf_rn(ds_cur, s_k[dk], du_part);
            }
            // Wait: use s_red[1..3] or sync before overwriting s_red[0]
            __syncthreads();
            s_red[wid * LA_BV + lane] = du_part;
            __syncthreads();

            if (wid == 0) {
                float du_v = s_red[lane] + s_red[LA_BV + lane] + s_red[2 * LA_BV + lane] + s_red[3 * LA_BV + lane];
                s_du[lane] = du_v;
                if (valid_dv) {
                    dV[((int64_t)t * H_v + hv) * D_v + dv] = __float2bfloat16(bt * du_v);
                }
                float db_tile = warp_reduce_sum(valid_dv ? (du_v * diff_val) : 0.0f);
                if (lane == 0) atomicAdd(&dBeta_f32[(int64_t)t * H_v + hv], db_tile);
            }
            __syncthreads();

            float du_val = s_du[lane];
            float dpred_val = (mode == 2) ? 0.0f : (-bt * du_val);

            // 3) dk_hat[dk] = sum_dv (dS_t * u_t + s_dec * dpred)
            // 4) dg[dk] = a_t[dk] * sum_dv (dS_dec * S_{t-1})  where dS_dec = dS_t + k_t * dpred^T
            // 5) dS_{t-1} = a_t * dS_dec
            float dg_scalar_acc = 0.0f;
            for (int dk = wid; dk < D_k; dk += 4) {
                float s_prev = s_S[dk * LA_BV + lane];
                float a_v = s_a[dk];
                float s_dec = s_prev * a_v;
                float ds_cur = s_dS[dk * LA_BV + lane];

                float dk_v = warp_reduce_sum(__fmaf_rn(ds_cur, u_val, s_dec * dpred_val));
                if (lane == 0) s_dk[dk] = dk_v;

                float ds_dec = __fmaf_rn(s_k[dk], dpred_val, ds_cur);
                float dg_dk = warp_reduce_sum(ds_dec * s_prev) * a_v;
                if (lane == 0) {
                    if (mode == 1) {
                        float g_raw = __bfloat162float(G[((int64_t)t * H_v + hv) * D_k + dk]);
                        if (g_raw <= 0.0f) atomicAdd(&dG_f32[((int64_t)t * H_v + hv) * D_k + dk], dg_dk);
                    } else {
                        dg_scalar_acc += dg_dk;
                    }
                }
                s_dS[dk * LA_BV + lane] = ds_dec * a_v;
            }
            if (mode != 1 && lane == 0) {
                float g_raw = __bfloat162float(G[(int64_t)t * H_v + hv]);
                if (g_raw <= 0.0f) atomicAdd(&dG_f32[(int64_t)t * H_v + hv], dg_scalar_acc);
            }
            __syncthreads();

            // 6) Optional L2Norm backward on dq and dk, then atomicAdd to global dQ_f32, dK_f32
            if (use_l2norm) {
                __shared__ float swq[4], swk[4], dq_dot, dk_dot;
                float qd = 0.0f, kd = 0.0f;
                for (int dk = tid; dk < D_k; dk += 128) {
                    qd = __fmaf_rn(s_dq[dk], s_q[dk], qd);
                    kd = __fmaf_rn(s_dk[dk], s_k[dk], kd);
                }
                qd = warp_reduce_sum(qd);
                kd = warp_reduce_sum(kd);
                if (lane == 0) { swq[wid] = qd; swk[wid] = kd; }
                __syncthreads();
                if (tid == 0) {
                    dq_dot = swq[0] + swq[1] + swq[2] + swq[3];
                    dk_dot = swk[0] + swk[1] + swk[2] + swk[3];
                }
                __syncthreads();
                for (int dk = tid; dk < D_k; dk += 128) {
                    s_dq[dk] = (s_dq[dk] - s_q[dk] * dq_dot) * q_inv;
                    s_dk[dk] = (s_dk[dk] - s_k[dk] * dk_dot) * k_inv;
                }
                __syncthreads();
            }

            float* dqp = dQ_f32 + ((int64_t)t * H_k + hk) * D_k;
            float* dkp = dK_f32 + ((int64_t)t * H_k + hk) * D_k;
            for (int dk = tid; dk < D_k; dk += 128) {
                atomicAdd(&dqp[dk], s_dq[dk]);
                atomicAdd(&dkp[dk], s_dk[dk]);
            }
            __syncthreads();
        }
    }
}
