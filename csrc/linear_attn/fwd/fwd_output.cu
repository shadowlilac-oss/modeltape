 // SM121A (Blackwell GB10) Stage F3: 16K-CTA Parallel Forward Output (O = Q_g @ S_c + A_qk @ V_new).
 // Hybrid Tensor Core intra-chunk attention: OMMA.SF (NVFP4) / QMMA.SF (MXFP8) / HMMA (BF16).

#include "linear_attn/common/la_types.cuh"
#include "linear_attn/common/la_chunk_io.cuh"
#include "linear_attn/common/la_qk_gate_io.cuh"
#include "linear_attn/common/la_wy_math.cuh"
#include "linear_attn/common/la_qk_attn_tc.cuh"

template <int MODE, int DK_MAX>
__device__ __forceinline__ void chunk_fwd_o_impl(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const void* __restrict__ v_new_data, const uint8_t* __restrict__ v_new_sc,
    const void* __restrict__ g_in,
    const void* __restrict__ beta_ssd,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    const float* __restrict__ k_rstd_in,
    float* __restrict__ q_rstd_out,
    const uint8_t* __restrict__ h_ckpt_data,
    const uint8_t* __restrict__ h_ckpt_scales,
    const int64_t* __restrict__ chunk_starts,
    const int32_t* __restrict__ chunk_lens,
    __nv_bfloat16* __restrict__ o_out,
    int H_k, int H_v, int D_k, int D_v,
    float scale, int use_qk_l2norm, int use_gate_in_kernel, int ckpt_mxfp8, int prec, int io_flags
) {
    extern __shared__ uint8_t smem_raw[];
    int ch = blockIdx.x;
    int h_v = blockIdx.y;
    int c_len = chunk_lens[ch];
    if (c_len <= 0) return;

    int G_ratio = H_v / H_k;
    int h_k = h_v / G_ratio;
    int save_rstd = ((h_v % G_ratio) == 0) ? 1 : 0;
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

    constexpr int BV = (DK_MAX == 256) ? 32 : 64;
    constexpr int NV_W = (BV / 8) / 2;
    int ni_base = warp_c * NV_W;

    size_t off = 0;
    __nv_bfloat16* s_Q    = reinterpret_cast<__nv_bfloat16*>(smem_raw + off);
    off += 64 * DK_MAX * 2;
    __nv_bfloat16* s_Aqk  = reinterpret_cast<__nv_bfloat16*>(smem_raw + off);
    off += 64 * 64 * 2;
    float*         s_G_s  = nullptr;
    float*         s_beta = nullptr;
    if constexpr (MODE != 1) {
        s_G_s = reinterpret_cast<float*>(smem_raw + off);
        off += 64 * 4;
    }
    if constexpr (MODE == 2) {
        s_beta = reinterpret_cast<float*>(smem_raw + off);
        off += 64 * 4;
    }
    off = (off + 31) & ~size_t(31);
    uint8_t* reg_y = smem_raw + off;

    __nv_bfloat16* s_K = reinterpret_cast<__nv_bfloat16*>(reg_y);
    constexpr size_t KDA_SCR_SZ = (32 * DK_MAX * 2) + 512;
    float* s_G = (MODE == 1) ? reinterpret_cast<float*>(reg_y + 64 * DK_MAX * 2 + 16384 + KDA_SCR_SZ) : s_G_s;

    load_qk_l2norm_smem<DK_MAX>(q, s_Q, q_rstd_out, t_start, c_len, h_k, H_k, D_k, use_qk_l2norm, scale, save_rstd);
    load_qk_rstd_smem<DK_MAX>(k, s_K, k_rstd_in, t_start, c_len, h_k, H_k, D_k, 1.0f);
    load_gate_beta_chunk<MODE, DK_MAX>(g_in, (MODE == 2) ? beta_ssd : nullptr, A_log, dt_bias,
                                       s_G, (MODE == 2 && beta_ssd != nullptr) ? s_beta : nullptr,
                                       t_start, c_len, h_v, H_v, D_k, use_gate_in_kernel, 0, 1.0f, io_flags);
    __syncthreads();

    if constexpr (MODE != 1) {
        compute_causal_qk_tc<DK_MAX>(s_Q, s_K, s_G, s_Aqk, reg_y, c_len, D_k, prec);
    } else {
        float* s_Afp = reinterpret_cast<float*>(reg_y + 64 * DK_MAX * 2);
        void* s_str  = reinterpret_cast<void*>(reg_y + 64 * DK_MAX * 2 + 16384);
        kda_tril_64x64_tc_v2<DK_MAX>(s_Q, s_K, s_G, nullptr, s_Afp, s_str, c_len, D_k, false, (prec >= 1) ? 1 : 0);
        for (int idx = tid; idx < 4096; idx += 256) {
            int r = idx >> 6, c = idx & 63;
            s_Aqk[swz_idx<64>(r, c)] = __float2bfloat16(s_Afp[a_idx(r, c)]);
        }
        for (int idx = tid; idx < 64 * DK_MAX; idx += 256) {
            int r = idx / DK_MAX, d = idx - r * DK_MAX;
            float val = (r < c_len && d < D_k)
                ? (__bfloat162float(s_Q[swz_idx<DK_MAX>(r, d)]) * fast_ex2_f32(s_G[kda_g_idx<DK_MAX>(r, d)]))
                : 0.0f;
            s_Q[swz_idx<DK_MAX>(r, d)] = __float2bfloat16(val);
        }
        __syncthreads();
    }

     // Phase 2: Loop D_v in tiles of BV -> O = Q_g @ S_c + A_qk @ V_new!
    __nv_bfloat16* s_V = reinterpret_cast<__nv_bfloat16*>(reg_y);
    __nv_bfloat16* s_S = s_V + 64 * BV;

    int64_t g_ch = (int64_t)ch * H_v + h_v;
    int d_v_pad32 = (D_v + 31) & ~31;
    const uint8_t* h_dp = ckpt_mxfp8
        ? (h_ckpt_data + g_ch * ((int64_t)D_k * d_v_pad32))
        : (h_ckpt_data + g_ch * ((int64_t)D_k * D_v * 2));
    const uint8_t* h_sp = (h_ckpt_scales != nullptr)
        ? (h_ckpt_scales + g_ch * ((int64_t)D_k * (d_v_pad32 >> 5))) : nullptr;

    for (int v_off = 0; v_off < D_v; v_off += BV) {
        load_state_ckpt<DK_MAX, BV>(s_S, h_dp, h_sp, D_k, D_v, v_off, ckpt_mxfp8);
        if constexpr (MODE == 2) {
            load_v_chunk_smem<BV>(reinterpret_cast<const __nv_bfloat16*>(v_new_data), s_V,
                                  t_start, c_len, h_v, H_v, D_v, v_off, (beta_ssd != nullptr) ? s_beta : nullptr);
        } else {
            load_chunk_compact<BV>(v_new_data, v_new_sc, s_V, t_start, c_len, h_v, H_v, D_v, v_off);
        }
        __syncthreads();

        float fo[NV_W][4];
        #pragma unroll
        for (int li = 0; li < NV_W; ++li) {
            int ni = ni_base + li;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            for (int k0 = 0; k0 < DK_MAX; k0 += 16) {
                uint32_t a0, a1, a2, a3, b0, b1;
                load_frag_A_nn<DK_MAX>(a0, a1, a2, a3, s_Q, r0, k0, lane);
                load_frag_B_nn<BV>(b0, b1, s_S, k0, ni * 8, lane);
                mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            }
            if constexpr (MODE != 1) {
                float e0 = fast_ex2_f32(s_G[i0]);
                float e1 = fast_ex2_f32(s_G[i1]);
                d0 *= e0;
                d1 *= e0;
                d2 *= e1;
                d3 *= e1;
            }
            for (int k0 = 0; k0 <= r0; k0 += 16) {
                uint32_t a0, a1, a2, a3, b0, b1;
                load_frag_A_nn<64>(a0, a1, a2, a3, s_Aqk, r0, k0, lane);
                load_frag_B_nn<BV>(b0, b1, s_V, k0, ni * 8, lane);
                mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            }
            fo[li][0] = d0;
            fo[li][1] = d1;
            fo[li][2] = d2;
            fo[li][3] = d3;
        }
        __syncthreads();
        #pragma unroll
        for (int li = 0; li < NV_W; ++li) {
            int c0 = (ni_base + li) * 8 + 2 * t4;
            *reinterpret_cast<uint32_t*>(s_V + swz_idx<BV>(i0, c0)) = f32x2_to_bf16x2(fo[li][0], fo[li][1]);
            *reinterpret_cast<uint32_t*>(s_V + swz_idx<BV>(i1, c0)) = f32x2_to_bf16x2(fo[li][2], fo[li][3]);
        }
        __syncthreads();
        store_v_chunk_gmem<BV>(s_V, o_out, t_start, c_len, h_v, H_v, D_v, v_off);
        __syncthreads();
    }
}

#define DEF_FWD_O(NAME, MODE, DK) \
extern "C" __global__ void NAME( \
    const __nv_bfloat16* q, const __nv_bfloat16* k, const void* vn_d, const uint8_t* vn_s, \
    const void* g_in, const void* b_ssd, const float* A_log, const float* dt_bias, const float* kr_in, float* qr_out, \
    const uint8_t* hc_d, const uint8_t* hc_s, const int64_t* cs, const int32_t* cl, __nv_bfloat16* o_out, \
    int H_k, int H_v, int D_k, int D_v, float sc, int l2n, int gk, int fp8, int prec, int iof \
) { \
    chunk_fwd_o_impl<MODE, DK>(q,k,vn_d,vn_s,g_in,b_ssd,A_log,dt_bias,kr_in,qr_out,hc_d,hc_s,cs,cl,o_out,H_k,H_v,D_k,D_v,sc,l2n,gk,fp8,prec,iof); \
}

DEF_FWD_O(gdn_fwd_o_dk64,   0,  64)
DEF_FWD_O(gdn_fwd_o_dk128,  0, 128)
DEF_FWD_O(gdn_fwd_o_dk256,  0, 256)
DEF_FWD_O(kda_fwd_o_dk64,   1,  64)
DEF_FWD_O(kda_fwd_o_dk128,  1, 128)
DEF_FWD_O(ssd_fwd_o_dk64,   2,  64)
DEF_FWD_O(ssd_fwd_o_dk128,  2, 128)
DEF_FWD_O(ssd_fwd_o_dk256,  2, 256)
