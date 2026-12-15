"""Compiled SM121A weight cast / dequant / ScaleSweep / calibration / layout CUDA kernel launcher."""

from __future__ import annotations

import ctypes
import struct

from modeltape.codegen.nvcc_cache import CompiledCubin, compile_csrc_file
from modeltape.ir.graph import nbytes as calc_nbytes, numel
from modeltape.runtime.cuda_driver import CudaDriver, c_f32, c_i32, c_i64, c_ptr
from modeltape.runtime.tensor import GpuTensor
from modeltape.weights.safetensors.codec import dtype_bytes
from modeltape.weights.quant.staging import _QUANT_DTYPES, _cdiv, _fold_to_4d

WEIGHT_KERNEL_MODULES: tuple[str, ...] = (
    "weights/casts.cu",
    "weights/dequant.cu",
    "weights/scalesweep.cu",
    "weights/calib_gptq.cu",
    "weights/layout.cu",
)


class _WeightQuantKernels:
    """Compiled SM121A `csrc/weights/*.cu` launcher wrapper (zero PyTorch, pure ctypes Driver)."""

    _MOD_CASTS = "weights/casts.cu"
    _MOD_DEQUANT = "weights/dequant.cu"
    _MOD_SCALESWEEP = "weights/scalesweep.cu"
    _MOD_CALIB_GPTQ = "weights/calib_gptq.cu"
    _MOD_LAYOUT = "weights/layout.cu"

    def __init__(self, drv: CudaDriver, *, strict_spills: bool = True, verify_sass: bool = False) -> None:
        self.drv = drv
        self.strict_spills = strict_spills
        self.verify_sass = verify_sass
        self._cubins: dict[str, CompiledCubin] = {}

    def _get_cubin(self, mod_key: str) -> CompiledCubin:
        cubin = self._cubins.get(mod_key)
        if cubin is None:
            cubin = compile_csrc_file(
                mod_key, strict_spills=self.strict_spills, verify_sass=self.verify_sass
            )
            self._cubins[mod_key] = cubin
        return cubin

    def _fn(self, mod_key: str, name: str) -> ctypes.c_void_p:
        cubin = self._get_cubin(mod_key)
        return self.drv.get_function(mod_key, cubin.cubin_bytes, name)

    def cast(
        self, src_ptr: int, src_dtype: str, dst_ptr: int, dst_dtype: str, n: int, stream: ctypes.c_void_p
    ) -> None:
        if n <= 0:
            return
        if src_dtype == dst_dtype:
            self.drv.memcpy_d2d_async(dst_ptr, src_ptr, n * dtype_bytes(src_dtype), stream)
            return
        fn_map = {
            ("f32", "bf16"): "mt_wq_cast_f32_to_bf16",
            ("bf16", "f32"): "mt_wq_cast_bf16_to_f32",
            ("f16", "bf16"): "mt_wq_cast_f16_to_bf16",
            ("bf16", "f16"): "mt_wq_cast_bf16_to_f16",
            ("f16", "f32"): "mt_wq_cast_f16_to_f32",
        }
        fn_name = fn_map.get((src_dtype, dst_dtype))
        if fn_name is None:
            raise ValueError(f"Unsupported GPU weight cast {src_dtype!r} -> {dst_dtype!r}")
        fn = self._fn(self._MOD_CASTS, fn_name)
        n_blks = _cdiv(n, 16)
        self.drv.launch(
            fn, (_cdiv(n_blks, 256), 1, 1), (256, 1, 1),
            [c_ptr(src_ptr), c_ptr(dst_ptr), c_i64(n)], stream,
        )

    def dequant_fp8_to_bf16(
        self, w_ptr: int, s_ptr: int, dst_ptr: int, *,
        total_rows: int, K: int, s_cols: int, bm: int, bk: int,
        row_off: int, col_off: int, batch_rows: int, batch_s_rows: int,
        scale_dtype_mode: int, stream: ctypes.c_void_p,
    ) -> None:
        total_blks = total_rows * _cdiv(K, 16)
        if total_blks <= 0:
            return
        fn = self._fn(self._MOD_DEQUANT, "mt_wq_dequant_fp8_to_bf16")
        self.drv.launch(
            fn, (_cdiv(total_blks, 256), 1, 1), (256, 1, 1),
            [
                c_ptr(w_ptr), c_ptr(s_ptr), c_ptr(dst_ptr),
                c_i64(total_rows), c_i64(K), c_i64(s_cols),
                c_i64(bm), c_i64(bk), c_i64(row_off), c_i64(col_off),
                c_i64(batch_rows), c_i64(batch_s_rows), c_i32(scale_dtype_mode),
            ],
            stream,
        )

    def dequant_nvfp4_to_bf16(
        self, q_ptr: int, s_ptr: int, dst_ptr: int, n: int, tensor_scale: float, stream: ctypes.c_void_p
    ) -> None:
        n_blks = _cdiv(n, 16)
        if n_blks <= 0:
            return
        fn = self._fn(self._MOD_DEQUANT, "mt_wq_dequant_nvfp4_to_bf16")
        self.drv.launch(
            fn, (_cdiv(n_blks, 256), 1, 1), (256, 1, 1),
            [c_ptr(q_ptr), c_ptr(s_ptr), c_ptr(dst_ptr), c_i64(n), c_f32(tensor_scale)],
            stream,
        )

    def dequant_mxfp4_to_bf16(
        self, q_ptr: int, s_ptr: int, dst_ptr: int, n: int, block_size: int, stream: ctypes.c_void_p
    ) -> None:
        n_blks = _cdiv(n, block_size)
        if n_blks <= 0:
            return
        fn = self._fn(self._MOD_DEQUANT, "mt_wq_dequant_mxfp4_to_bf16")
        self.drv.launch(
            fn, (_cdiv(n_blks, 256), 1, 1), (256, 1, 1),
            [c_ptr(q_ptr), c_ptr(s_ptr), c_ptr(dst_ptr), c_i64(n), c_i32(block_size)],
            stream,
        )

    def dequant_fp6_e2m3_to_bf16(
        self, q_ptr: int, s_ptr: int, dst_ptr: int, n: int, tensor_scale: float, stream: ctypes.c_void_p
    ) -> None:
        n_blks = _cdiv(n, 16)
        if n_blks <= 0:
            return
        fn = self._fn(self._MOD_DEQUANT, "mt_wq_dequant_fp6_e2m3_to_bf16")
        self.drv.launch(
            fn, (_cdiv(n_blks, 256), 1, 1), (256, 1, 1),
            [c_ptr(q_ptr), c_ptr(s_ptr), c_ptr(dst_ptr), c_i64(n), c_f32(tensor_scale)],
            stream,
        )

    def dequant_mxfp8_to_bf16(
        self, q_ptr: int, s_ptr: int, dst_ptr: int, n: int, block_size: int, stream: ctypes.c_void_p
    ) -> None:
        n_g16 = _cdiv(n, 16)
        if n_g16 <= 0:
            return
        fn = self._fn(self._MOD_DEQUANT, "mt_wq_dequant_mxfp8_to_bf16")
        self.drv.launch(
            fn, (_cdiv(n_g16, 256), 1, 1), (256, 1, 1),
            [c_ptr(q_ptr), c_ptr(s_ptr), c_ptr(dst_ptr), c_i64(n), c_i32(block_size)],
            stream,
        )

    def amax_bf16(self, src_ptr: int, scratch_u32_ptr: int, n: int, stream: ctypes.c_void_p) -> float:
        if n <= 0:
            return 0.0
        self.drv.memset_async(scratch_u32_ptr, 0, 4, stream)
        fn = self._fn(self._MOD_SCALESWEEP, "mt_wq_amax_bf16")
        n_blks = max(1, _cdiv(n, 16))
        grid_x = min(_cdiv(n_blks, 256), 256)
        self.drv.launch(
            fn, (grid_x, 1, 1), (256, 1, 1),
            [c_ptr(src_ptr), c_ptr(scratch_u32_ptr), c_i64(n)], stream,
        )
        self.drv.stream_sync(stream)
        raw = self.drv.memcpy_d2h(scratch_u32_ptr, 4)
        return float(struct.unpack("<f", raw)[0])

    def quant_nvfp4_scalesweep(
        self, src_ptr: int, col_w_ptr: int, q_ptr: int, s_ptr: int, shadow_ptr: int,
        n: int, K: int, tensor_scale: float, sweep_lo: int, sweep_hi: int, stream: ctypes.c_void_p,
    ) -> None:
        n_blks = _cdiv(n, 16)
        if n_blks <= 0:
            return
        fn = self._fn(self._MOD_SCALESWEEP, "mt_wq_quant_nvfp4_scalesweep")
        inv_ts = 1.0 / max(tensor_scale, 1e-30)
        self.drv.launch(
            fn, (_cdiv(n_blks, 256), 1, 1), (256, 1, 1),
            [
                c_ptr(src_ptr), c_ptr(col_w_ptr), c_ptr(q_ptr), c_ptr(s_ptr), c_ptr(shadow_ptr),
                c_i64(n), c_i64(K), c_f32(tensor_scale), c_f32(inv_ts),
                c_i32(sweep_lo), c_i32(sweep_hi),
            ],
            stream,
        )

    def quant_mxfp4_scalesweep(
        self, src_ptr: int, col_w_ptr: int, q_ptr: int, s_ptr: int, shadow_ptr: int,
        n: int, K: int, sweep_lo: int, sweep_hi: int, stream: ctypes.c_void_p,
    ) -> None:
        n_blks32 = _cdiv(n, 32)
        if n_blks32 <= 0:
            return
        n_threads = n_blks32 * 2
        fn = self._fn(self._MOD_SCALESWEEP, "mt_wq_quant_mxfp4_scalesweep")
        self.drv.launch(
            fn, (_cdiv(n_threads, 256), 1, 1), (256, 1, 1),
            [
                c_ptr(src_ptr), c_ptr(col_w_ptr), c_ptr(q_ptr), c_ptr(s_ptr), c_ptr(shadow_ptr),
                c_i64(n), c_i64(K), c_i32(sweep_lo), c_i32(sweep_hi),
            ],
            stream,
        )

    def quant_fp6_e2m3_scalesweep(
        self, src_ptr: int, col_w_ptr: int, q_ptr: int, s_ptr: int, shadow_ptr: int,
        n: int, K: int, tensor_scale: float, sweep_lo: int, sweep_hi: int, stream: ctypes.c_void_p,
    ) -> None:
        n_blks = _cdiv(n, 16)
        if n_blks <= 0:
            return
        fn = self._fn(self._MOD_SCALESWEEP, "mt_wq_quant_fp6_e2m3_scalesweep")
        inv_ts = 1.0 / max(tensor_scale, 1e-30)
        self.drv.launch(
            fn, (_cdiv(n_blks, 256), 1, 1), (256, 1, 1),
            [
                c_ptr(src_ptr), c_ptr(col_w_ptr), c_ptr(q_ptr), c_ptr(s_ptr), c_ptr(shadow_ptr),
                c_i64(n), c_i64(K), c_f32(tensor_scale), c_f32(inv_ts),
                c_i32(sweep_lo), c_i32(sweep_hi),
            ],
            stream,
        )

    def quant_mxfp8_scalesweep(
        self, src_ptr: int, col_w_ptr: int, q_ptr: int, s_ptr: int, shadow_ptr: int,
        n: int, K: int, block_size: int, sweep_lo: int, sweep_hi: int, stream: ctypes.c_void_p,
    ) -> None:
        n_threads = (_cdiv(n, 32) * 2) if block_size == 32 else _cdiv(n, 16)
        if n_threads <= 0:
            return
        fn = self._fn(self._MOD_SCALESWEEP, "mt_wq_quant_mxfp8_scalesweep")
        self.drv.launch(
            fn, (_cdiv(n_threads, 256), 1, 1), (256, 1, 1),
            [
                c_ptr(src_ptr), c_ptr(col_w_ptr), c_ptr(q_ptr), c_ptr(s_ptr), c_ptr(shadow_ptr),
                c_i64(n), c_i64(K), c_i32(block_size), c_i32(sweep_lo), c_i32(sweep_hi),
            ],
            stream,
        )

    def accum_col_sq_bf16(
        self, x_ptr: int, row_w_ptr: int, d_col_ptr: int, rows: int, K: int, scale: float, stream: ctypes.c_void_p
    ) -> None:
        if rows <= 0 or K <= 0:
            return
        fn = self._fn(self._MOD_CALIB_GPTQ, "mt_wq_accum_col_sq_bf16")
        gx = _cdiv(_cdiv(K, 4), 256)
        gy = min(rows, 64)
        self.drv.launch(
            fn, (gx, gy, 1), (256, 1, 1),
            [c_ptr(x_ptr), c_ptr(row_w_ptr), c_ptr(d_col_ptr), c_i64(rows), c_i64(K), c_f32(scale)],
            stream,
        )

    def accum_gram_bf16(
        self, x_ptr: int, H_ptr: int, rows: int, K: int, scale: float, stream: ctypes.c_void_p
    ) -> None:
        if rows <= 0 or K <= 0:
            return
        fn = self._fn(self._MOD_CALIB_GPTQ, "mt_wq_accum_gram_bf16")
        tk = _cdiv(K, 16)
        self.drv.launch(
            fn, (tk * tk, 1, 1), (16, 16, 1),
            [c_ptr(x_ptr), c_ptr(H_ptr), c_i64(rows), c_i64(K), c_f32(scale)],
            stream,
        )

    def gptq_quant_nvfp4(
        self, w_bf16_ptr: int, H_gpu: GpuTensor, q_ptr: int, s_ptr: int, shadow_ptr: int,
        M: int, K: int, tensor_scale: float, damp: float, sweep_lo: int, sweep_hi: int,
        stream: ctypes.c_void_p,
    ) -> None:
        """Exact block-128 Cholesky LDLQ/GPTQ update calling NVFP4 ScaleSweep per 16-elem micro-block."""
        import numpy as np  # type: ignore

        H = H_gpu.to_numpy().astype(np.float64)
        diag = np.diag(H)
        dead = diag <= 0.0
        if np.any(dead):
            H[dead, dead] = 1.0
        mean_d = float(np.mean(np.diag(H)))
        H_damped = H + (max(damp * mean_d, 1e-6)) * np.eye(K, dtype=np.float64)
        L = np.linalg.cholesky(H_damped)
        L_inv = np.linalg.inv(L)
        H_inv_full = L_inv.T @ L_inv
        U_chol = np.linalg.cholesky(H_inv_full).T.astype(np.float32)

        H_inv_gpu = GpuTensor.from_numpy(np.ascontiguousarray(U_chol), "f32", name="gptq_hinv")
        W_f32 = GpuTensor.alloc((M, K), "f32", name="gptq_wf32")
        E_blk = GpuTensor.alloc((M, min(128, K)), "f32", name="gptq_eblk")
        try:
            self.cast(w_bf16_ptr, "bf16", W_f32.ptr, "f32", M * K, stream)
            fn_blk = self._fn(self._MOD_CALIB_GPTQ, "mt_wq_gptq_block_quant_nvfp4")
            fn_tr = self._fn(self._MOD_CALIB_GPTQ, "mt_wq_gptq_trailing_update")
            inv_ts = 1.0 / max(tensor_scale, 1e-30)
            block_sz = 128
            for b0 in range(0, K, block_sz):
                b_len = min(block_sz, K - b0)
                self.drv.launch(
                    fn_blk, (_cdiv(M, 128), 1, 1), (128, 1, 1),
                    [
                        c_ptr(W_f32.ptr), c_ptr(H_inv_gpu.ptr), c_ptr(E_blk.ptr),
                        c_ptr(q_ptr), c_ptr(s_ptr), c_ptr(shadow_ptr),
                        c_i64(M), c_i64(K), c_i64(b0), c_i64(b_len),
                        c_f32(tensor_scale), c_f32(inv_ts), c_i32(sweep_lo), c_i32(sweep_hi),
                    ],
                    stream,
                )
                c_rem = K - (b0 + b_len)
                if c_rem > 0:
                    tiles = _cdiv(M, 16) * _cdiv(c_rem, 16)
                    self.drv.launch(
                        fn_tr, (tiles, 1, 1), (16, 16, 1),
                        [
                            c_ptr(W_f32.ptr), c_ptr(E_blk.ptr), c_ptr(H_inv_gpu.ptr),
                            c_i64(M), c_i64(K), c_i64(b0), c_i64(b_len),
                        ],
                        stream,
                    )
            self.drv.stream_sync(stream)
        finally:
            E_blk.free()
            W_f32.free()
            H_inv_gpu.free()

    def transpose_2d(
        self, src_ptr: int, dst_ptr: int, R: int, C: int, elem_bytes: int, stream: ctypes.c_void_p
    ) -> None:
        if R <= 0 or C <= 0:
            return
        sfx = {1: "u8", 2: "u16", 4: "u32"}.get(elem_bytes)
        if sfx is None:
            raise ValueError(f"Unsupported transpose elem_bytes={elem_bytes}")
        fn = self._fn(self._MOD_LAYOUT, f"mt_wq_transpose_2d_{sfx}")
        n_tiles = _cdiv(R, 32) * _cdiv(C, 32)
        self.drv.launch(
            fn, (n_tiles, 1, 1), (32, 8, 1),
            [c_ptr(src_ptr), c_ptr(dst_ptr), c_i64(R), c_i64(C)], stream,
        )

    def copy_2d(
        self, src_ptr: int, dst_ptr: int, rows: int, src_stride: int, dst_stride: int,
        cols: int, src_col_off: int, dst_col_off: int, elem_bytes: int, stream: ctypes.c_void_p,
    ) -> None:
        if rows <= 0 or cols <= 0:
            return
        sfx = {1: "u8", 2: "u16", 4: "u32"}.get(elem_bytes)
        if sfx is None:
            raise ValueError(f"Unsupported copy_2d elem_bytes={elem_bytes}")
        fn = self._fn(self._MOD_LAYOUT, f"mt_wq_copy_2d_{sfx}")
        vec = 8 if elem_bytes == 4 else 16
        total_blks = rows * _cdiv(cols, vec)
        self.drv.launch(
            fn, (_cdiv(total_blks, 256), 1, 1), (256, 1, 1),
            [
                c_ptr(src_ptr), c_ptr(dst_ptr), c_i64(rows),
                c_i64(src_stride), c_i64(dst_stride), c_i64(cols),
                c_i64(src_col_off), c_i64(dst_col_off),
            ],
            stream,
        )

    def strided_copy_nd(
        self, src_ptr: int, dst_ptr: int, out_shape: tuple[int, ...],
        src_strides: tuple[int, ...], src_base: int, elem_bytes: int, stream: ctypes.c_void_p,
    ) -> None:
        total = numel(out_shape)
        if total <= 0:
            return
        sfx = {1: "u8", 2: "u16", 4: "u32"}.get(elem_bytes)
        if sfx is None:
            raise ValueError(f"Unsupported strided_copy elem_bytes={elem_bytes}")
        (d0, d1, d2, d3), (s0, s1, s2, s3) = _fold_to_4d(out_shape, src_strides)
        fn = self._fn(self._MOD_LAYOUT, f"mt_wq_strided_copy_4d_{sfx}")
        self.drv.launch(
            fn, (_cdiv(total, 256), 1, 1), (256, 1, 1),
            [
                c_ptr(src_ptr), c_ptr(dst_ptr),
                c_i64(d0), c_i64(d1), c_i64(d2), c_i64(d3),
                c_i64(s0), c_i64(s1), c_i64(s2), c_i64(s3), c_i64(src_base),
            ],
            stream,
        )


def dequant_param_to_bf16_gpu(
    drv: CudaDriver, t: GpuTensor, stream: ctypes.c_void_p, *, strict_spills: bool = True
) -> None:
    """Materialize BF16 compute buffer at `t.ptr` from packed `t.q_data` / `t.q_scale` on GPU (0 spills)."""
    if t.master_dtype not in _QUANT_DTYPES or t.q_data is None or t.q_scale is None:
        return
    if t.dtype == "bf16" and t.owns_memory and t.ptr:
        return
    kernels = _WeightQuantKernels(drv, strict_spills=strict_spills)
    nb = max(16, calc_nbytes(t.shape, "bf16"))
    bf16_ptr = drv.alloc(nb)
    if t.master_dtype == "fp4":
        kernels.dequant_nvfp4_to_bf16(t.q_data.ptr, t.q_scale.ptr, bf16_ptr, t.numel, t.tensor_scale, stream)
    elif t.master_dtype == "mxfp4":
        kernels.dequant_mxfp4_to_bf16(t.q_data.ptr, t.q_scale.ptr, bf16_ptr, t.numel, 32, stream)
    elif t.master_dtype == "fp6":
        kernels.dequant_fp6_e2m3_to_bf16(t.q_data.ptr, t.q_scale.ptr, bf16_ptr, t.numel, t.tensor_scale, stream)
    elif t.master_dtype == "fp8":
        kernels.dequant_mxfp8_to_bf16(t.q_data.ptr, t.q_scale.ptr, bf16_ptr, t.numel, 16, stream)
    elif t.master_dtype == "mxfp8":
        kernels.dequant_mxfp8_to_bf16(t.q_data.ptr, t.q_scale.ptr, bf16_ptr, t.numel, 32, stream)
    drv.stream_sync(stream)
    t.ptr = bf16_ptr
    t.dtype = "bf16"
    t.owns_memory = True
    t.mark_dirty()
