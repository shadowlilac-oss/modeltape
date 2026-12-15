// SM121A (Blackwell GB10) Stage B1: 16K-CTA Parallel Backward Prep (dV_intra = A_qk^T @ dO + KDA Q_g).

#include "linear_attn/common/la_types.cuh"
#include "linear_attn/common/la_chunk_io.cuh"
#include "linear_attn/common/la_qk_gate_io.cuh"
#include "linear_attn/common/la_wy_math.cuh"
#include "linear_attn/common/la_qk_attn_tc.cuh"

template <int MODE, int DK_MAX>
__device__ __forceinline__ void chunk_bwd_prep_impl(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ dO_in,
    const void* __restrict__ g_in,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    const float* __restrict__ q_rstd_in,
    const float* __restrict__ k_rstd_in,
    const int64_t* __restrict__ chunk_starts,
    const int32_t* __restrict__ chunk_lens,
    void* __restrict__ dvi_data, uint8_t* __restrict__ dvi_sc,
    void* __restrict__ q_g_data, uint8_t* __restrict__ q_g_sc,
    int H_k, int H_v, int D_k, int D_v,
    float scale, int use_gate_in_kernel, int prec, int io_flags
) {
    extern __shared__ uint8_t smem_raw[];
    int ch = blockIdx.x;
    int h_v = blockIdx.y;
    int c_len = chunk_lens[ch];
    if (c_len <= 0) return;

    int h_k = h_v / (H_v / H_k);
    int64_t t_start = chunk_starts[ch];

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int grp = lane >> 2;
    int t4 = lane & 3;
    int warp_r = wid >> 1;
    int warp_c = wid & 1;
    int r0 = warp_r * 16;
    int i0 = r0 + grp, i1 = r0 + grp + 8;

    size_t off = 0;
    __nv_bfloat16* s_Q   = reinterpret_cast<__nv_bfloat16*>(smem_raw + off); off += 64 * DK_MAX * 2;
    __nv_bfloat16* s_Mbf = reinterpret_cast<__nv_bfloat16*>(smem_raw + off); off += (MODE == 1) ? (64 * 64 * 2 + 512) : (64 * 64 * 2);
    float*         s_Gs  = nullptr;
    if constexpr (MODE != 1) {
        s_Gs = reinterpret_cast<float*>(smem_raw + off); off += 64 * 4;
    }
    off = (off + 31) & ~size_t(31);
    uint8_t* reg_z = smem_raw + off;

    __nv_bfloat16* s_K = reinterpret_cast<__nv_bfloat16*>(reg_z);
    float* s_G = (MODE == 1) ? reinterpret_cast<float*>(reg_z + 64 * DK_MAX * 2 + 16384) : s_Gs;

    load_qk_rstd_smem<DK_MAX>(k, s_K, k_rstd_in, t_start, c_len, h_k, H_k, D_k, 1.0f);
    load_qk_rstd_smem<DK_MAX>(q, s_Q, q_rstd_in, t_start, c_len, h_k, H_k, D_k, scale);
    load_gate_beta_chunk<MODE, DK_MAX>(g_in, nullptr, A_log, dt_bias, s_G, nullptr,
                                       t_start, c_len, h_v, H_v, D_k, use_gate_in_kernel, 0, 1.0f, io_flags);
    __syncthreads();

    if constexpr (MODE != 1) {
        compute_causal_qk_tc<DK_MAX>(s_Q, s_K, s_G, s_Mbf, reg_z, c_len, D_k, prec);
    } else {
        float* s_A = reinterpret_cast<float*>(reg_z + 64 * DK_MAX * 2);
        kda_tril_64x64_tc_v2<DK_MAX>(s_Q, s_K, s_G, nullptr, s_A, s_Mbf, c_len, D_k, false, (prec >= 1) ? 1 : 0);
        for (int idx = tid; idx < 4096; idx += 256) {
            int r = idx >> 6, c = idx & 63;
            s_Mbf[swz_idx<64>(r, c)] = __float2bfloat16(s_A[a_idx(r, c)]);
        }
        if (q_g_data != nullptr) {
            for (int idx = tid; idx < 64 * DK_MAX; idx += 256) {
                int r = idx / DK_MAX, d = idx - r * DK_MAX;
                float val = (r < c_len && d < D_k)
                    ? (__bfloat162float(s_Q[swz_idx<DK_MAX>(r, d)]) * fast_ex2_f32(s_G[kda_g_idx<DK_MAX>(r, d)]))
                    : 0.0f;
                s_Q[swz_idx<DK_MAX>(r, d)] = __float2bfloat16(val);
            }
            __syncthreads();
            store_chunk_compact<DK_MAX>(s_Q, q_g_data, q_g_sc, t_start, c_len, h_v, H_v, D_k, 0);
        }
        __syncthreads();
    }

    // 3. Compute dV_intra = A_qk^T @ dO -> compact store
    __nv_bfloat16* s_dO  = reinterpret_cast<__nv_bfloat16*>(reg_z);
    __nv_bfloat16* s_dVi = s_dO + 64 * 64;
    for (int v_off = 0; v_off < D_v; v_off += 64) {
        load_v_chunk_smem<64>(dO_in, s_dO, t_start, c_len, h_v, H_v, D_v, v_off, nullptr);
        __syncthreads();
        #pragma unroll
        for (int li = 0; li < 4; ++li) {
            int ni = warp_c * 4 + li;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            for (int k0 = r0; k0 < 64; k0 += 16) {
                uint32_t a0, a1, a2, a3, b0, b1;
                load_frag_A_tn<64>(a0, a1, a2, a3, s_Mbf, r0, k0, lane);
                load_frag_B_nn<64>(b0, b1, s_dO, k0, ni * 8, lane);
                mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            }
            int c0 = ni * 8 + 2 * t4;
            *reinterpret_cast<uint32_t*>(s_dVi + swz_idx<64>(i0, c0)) = f32x2_to_bf16x2(d0, d1);
            *reinterpret_cast<uint32_t*>(s_dVi + swz_idx<64>(i1, c0)) = f32x2_to_bf16x2(d2, d3);
        }
        __syncthreads();
        store_chunk_compact<64>(s_dVi, dvi_data, dvi_sc, t_start, c_len, h_v, H_v, D_v, v_off);
        __syncthreads();
    }
}

#define DEF_BWD_PREP(NAME, MODE, DK) \
extern "C" __global__ void NAME( \
    const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* dO, \
    const void* g_in, const float* A_log, const float* dt_bias, \
    const float* qr_in, const float* kr_in, const int64_t* cs, const int32_t* cl, \
    void* dvi_d, uint8_t* dvi_s, void* qg_d, uint8_t* qg_s, \
    int H_k, int H_v, int D_k, int D_v, float sc, int gk, int prec, int iof \
) { chunk_bwd_prep_impl<MODE, DK>(q,k,dO,g_in,A_log,dt_bias,qr_in,kr_in,cs,cl,dvi_d,dvi_s,qg_d,qg_s,H_k,H_v,D_k,D_v,sc,gk,prec,iof); }

DEF_BWD_PREP(gdn_bwd_prep_dk64,   0,  64)
DEF_BWD_PREP(gdn_bwd_prep_dk128,  0, 128)
DEF_BWD_PREP(gdn_bwd_prep_dk256,  0, 256)
DEF_BWD_PREP(kda_bwd_prep_dk64,   1,  64)
DEF_BWD_PREP(kda_bwd_prep_dk128,  1, 128)
DEF_BWD_PREP(ssd_bwd_prep_dk64,   2,  64)
DEF_BWD_PREP(ssd_bwd_prep_dk128,  2, 128)
DEF_BWD_PREP(ssd_bwd_prep_dk256,  2, 256)
