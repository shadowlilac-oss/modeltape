// SM121A (Blackwell GB10) Cross-Entropy BF16 HMMA.16816.F32 Tile GEMM Thin Entrypoints (NT / NN / TN).
// Reuses csrc/common/hmma_gemm.cuh directly (zero duplicated HMMA/cp.async/epilogue logic, strict 0-spill).
#include <cuda_bf16.h>
#include "common/hmma_gemm.cuh"

extern "C" __global__ __launch_bounds__(256, 2) void mt_ce_gemm_nt_bf16(
    const __nv_bfloat16* A, const __nv_bfloat16* B, __nv_bfloat16* C,
    const float* alpha_num_ptr, const float* alpha_inv_den_ptr, float alpha_const, float beta,
    int M, int N, int K, int lda, int ldb, int ldc
) {
    hmma_gemm_128x128_bf16_alpha_beta<HMMA_MODE_NT>(
        A, B, C, alpha_num_ptr, alpha_inv_den_ptr, alpha_const, beta, M, N, K, lda, ldb, ldc
    );
}

extern "C" __global__ __launch_bounds__(256, 2) void mt_ce_gemm_nn_bf16(
    const __nv_bfloat16* A, const __nv_bfloat16* B, __nv_bfloat16* C,
    const float* alpha_num_ptr, const float* alpha_inv_den_ptr, float alpha_const, float beta,
    int M, int N, int K, int lda, int ldb, int ldc
) {
    hmma_gemm_128x128_bf16_alpha_beta<HMMA_MODE_NN>(
        A, B, C, alpha_num_ptr, alpha_inv_den_ptr, alpha_const, beta, M, N, K, lda, ldb, ldc
    );
}

extern "C" __global__ __launch_bounds__(256, 2) void mt_ce_gemm_tn_bf16(
    const __nv_bfloat16* A, const __nv_bfloat16* B, __nv_bfloat16* C,
    const float* alpha_num_ptr, const float* alpha_inv_den_ptr, float alpha_const, float beta,
    int M, int N, int K, int lda, int ldb, int ldc
) {
    hmma_gemm_128x128_bf16_alpha_beta<HMMA_MODE_TN>(
        A, B, C, alpha_num_ptr, alpha_inv_den_ptr, alpha_const, beta, M, N, K, lda, ldb, ldc
    );
}
