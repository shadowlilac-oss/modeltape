"""Lazy GPU-staged WeightExpr with dim-0 byte-seek pushdown and GPU layout transform execution."""

from __future__ import annotations

import ctypes
from typing import Any

from modeltape.ir.graph import numel
from modeltape.runtime.cuda_driver import CudaDriver
from modeltape.weights.quant.kernels import _WeightQuantKernels
from modeltape.weights.safetensors.slice import SafeTensorSlice
from modeltape.weights.safetensors.codec import normalize_slice_key, resolve_reshape
from modeltape.weights.quant.specs import _Fp8Spec, _Mxfp4Spec, _Nvfp4Spec
from modeltape.weights.quant.staging import _GpuStagingBuffer, _align256, _cdiv, _contiguous_strides


class WeightExpr:
    """Lazy GPU-staged weight expression supporting slicing, reshape, transpose, and squeeze."""

    def __init__(
        self,
        kind: str,
        payload: Any,
        shape: tuple[int, ...],
        base_shape: tuple[int, ...],
        dtype: str,
        ops: tuple[tuple[Any, ...], ...] = (),
    ) -> None:
        self.kind = kind  # "raw" | "fp8" | "nvfp4" | "mxfp4" | "gpu" | "numpy"
        self.payload = payload
        self.shape = tuple(shape)
        self.base_shape = tuple(base_shape)
        self.dtype = dtype
        self.ops = tuple(ops)

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def numel(self) -> int:
        return numel(self.shape)

    @property
    def T(self) -> WeightExpr:
        return self if len(self.shape) < 2 else self.transpose(-2, -1)

    def mark_consumed(self) -> None:
        if self.kind == "raw":
            sl: SafeTensorSlice = self.payload
            sl.parent.mark_consumed(sl.key)
        elif self.kind == "fp8":
            sp: _Fp8Spec = self.payload
            sp.w_slice.parent.mark_consumed(sp.w_slice.key)
            sp.s_slice.parent.mark_consumed(sp.s_slice.key)
        elif self.kind == "nvfp4":
            sp4: _Nvfp4Spec = self.payload
            sp4.w_slice.parent.mark_consumed(sp4.w_slice.key)
            sp4.s_slice.parent.mark_consumed(sp4.s_slice.key)
            if isinstance(sp4.ts_source, SafeTensorSlice):
                sp4.ts_source.parent.mark_consumed(sp4.ts_source.key)
        elif self.kind == "mxfp4":
            spm: _Mxfp4Spec = self.payload
            spm.w_slice.parent.mark_consumed(spm.w_slice.key)
            spm.s_slice.parent.mark_consumed(spm.s_slice.key)

    def can_nvfp4_passthrough(self) -> bool:
        return self.kind == "nvfp4" and not self.ops and len(self.shape) >= 1 and (self.shape[-1] % 16 == 0)

    def can_mxfp4_passthrough(self) -> bool:
        return (
            self.kind == "mxfp4"
            and not self.ops
            and self.payload.block_size == 32
            and len(self.shape) >= 1
            and (self.shape[-1] % 32 == 0)
        )

    def _try_pushdown_dim0(self, norm: tuple[Any, ...]) -> WeightExpr | None:
        if self.ops or len(self.base_shape) < 1 or any(x is None for x in norm):
            return None
        rest_full = all(
            isinstance(x, slice) and x.start == 0 and x.stop == self.base_shape[i] and x.step == 1
            for i, x in enumerate(norm[1:], start=1)
        )
        if not rest_full:
            return None
        d0 = norm[0]
        if isinstance(d0, slice) and d0.step != 1:
            return None

        if self.kind == "raw":
            sl: SafeTensorSlice = self.payload
            sl2 = sl[d0]
            return WeightExpr("raw", sl2, sl2.shape, sl2.base_shape, sl2.dtype, sl2.ops)

        if self.kind == "fp8":
            sp: _Fp8Spec = self.payload
            is_int = isinstance(d0, int)
            r0 = d0 if is_int else d0.start
            r1 = (d0 + 1) if is_int else d0.stop
            rows_new = max(0, r1 - r0)
            if len(self.base_shape) == 2:
                w2 = sp.w_slice[d0]
                if numel(sp.s_slice.shape) == 1:
                    s2, new_row_off, new_sm = sp.s_slice, 0, 1
                else:
                    sr0 = (sp.row_off + r0) // sp.bm
                    sr1 = max(sr0 + 1, _cdiv(sp.row_off + r1, sp.bm)) if rows_new > 0 else sr0
                    s2 = sp.s_slice[sr0:sr1]
                    new_row_off = (sp.row_off + r0) - sr0 * sp.bm
                    new_sm = max(1, sr1 - sr0)
                new_sh = self.base_shape[1:] if is_int else (rows_new,) + self.base_shape[1:]
                sp2 = _Fp8Spec(
                    w2, s2, sp.bm, sp.bk, new_row_off, sp.col_off,
                    1 if is_int else rows_new, new_sm, sp.s_cols, sp.scale_dtype_mode,
                )
                return WeightExpr("fp8", sp2, new_sh, new_sh, "bf16", ())
            if len(self.base_shape) == 3:
                w2 = sp.w_slice[d0]
                s2 = sp.s_slice if numel(sp.s_slice.shape) == 1 else sp.s_slice[d0]
                new_sh = self.base_shape[1:] if is_int else (rows_new,) + self.base_shape[1:]
                sp2 = _Fp8Spec(
                    w2, s2, sp.bm, sp.bk, sp.row_off, sp.col_off,
                    sp.batch_rows, sp.batch_s_rows, sp.s_cols, sp.scale_dtype_mode,
                )
                return WeightExpr("fp8", sp2, new_sh, new_sh, "bf16", ())
            return None

        if self.kind == "nvfp4" and len(self.base_shape) >= 2:
            sp4: _Nvfp4Spec = self.payload
            is_int = isinstance(d0, int)
            r0 = d0 if is_int else d0.start
            r1 = (d0 + 1) if is_int else d0.stop
            w2 = sp4.w_slice[d0]
            if len(sp4.s_slice.shape) >= 2 and sp4.s_slice.shape[0] == self.base_shape[0]:
                s2 = sp4.s_slice[d0]
            else:
                blks_per_row = numel(self.base_shape[1:]) // 16
                s2 = sp4.s_slice[r0 * blks_per_row : r1 * blks_per_row]
            new_sh = self.base_shape[1:] if is_int else (max(0, r1 - r0),) + self.base_shape[1:]
            return WeightExpr("nvfp4", _Nvfp4Spec(w2, s2, sp4.ts_source, new_sh), new_sh, new_sh, "bf16", ())

        if self.kind == "mxfp4" and len(self.base_shape) >= 2:
            spm: _Mxfp4Spec = self.payload
            is_int = isinstance(d0, int)
            r0 = d0 if is_int else d0.start
            r1 = (d0 + 1) if is_int else d0.stop
            w2 = spm.w_slice[d0]
            if len(spm.s_slice.shape) >= 2 and spm.s_slice.shape[0] == self.base_shape[0]:
                s2 = spm.s_slice[d0]
            else:
                blks_per_row = numel(self.base_shape[1:]) // spm.block_size
                s2 = spm.s_slice[r0 * blks_per_row : r1 * blks_per_row]
            new_sh = self.base_shape[1:] if is_int else (max(0, r1 - r0),) + self.base_shape[1:]
            return WeightExpr("mxfp4", _Mxfp4Spec(w2, s2, spm.block_size, new_sh), new_sh, new_sh, "bf16", ())

        return None

    def __getitem__(self, item: Any) -> WeightExpr:
        norm, out_shape = normalize_slice_key(item, self.shape)
        pushed = self._try_pushdown_dim0(norm)
        if pushed is not None:
            return pushed
        return WeightExpr(self.kind, self.payload, out_shape, self.base_shape, self.dtype, self.ops + (("slice", norm),))

    def slice_dim(self, dim: int, start: int, stop: int) -> WeightExpr:
        nd = len(self.shape)
        d = dim + nd if dim < 0 else dim
        if d < 0 or d >= nd:
            raise IndexError(f"slice_dim({dim}) out of range for shape {self.shape}")
        return self[tuple(slice(start, stop) if i == d else slice(None) for i in range(nd))]

    def reshape(self, *shape: Any) -> WeightExpr:
        sh = shape[0] if (len(shape) == 1 and isinstance(shape[0], (tuple, list))) else shape
        new_sh = resolve_reshape(self.shape, tuple(int(x) for x in sh))
        if not self.ops and self.kind == "raw":
            sl2 = self.payload.reshape(new_sh)
            return WeightExpr("raw", sl2, new_sh, new_sh, self.dtype, ())
        return WeightExpr(self.kind, self.payload, new_sh, self.base_shape, self.dtype, self.ops + (("reshape", new_sh),))

    def view(self, *shape: Any) -> WeightExpr:
        return self.reshape(*shape)

    def transpose(self, dim0: int = 0, dim1: int = 1) -> WeightExpr:
        nd = len(self.shape)
        d0 = dim0 + nd if dim0 < 0 else dim0
        d1 = dim1 + nd if dim1 < 0 else dim1
        if not (0 <= d0 < nd and 0 <= d1 < nd):
            raise IndexError(f"transpose({dim0}, {dim1}) out of range for shape {self.shape}")
        if d0 == d1:
            return self
        out_sh = list(self.shape)
        out_sh[d0], out_sh[d1] = out_sh[d1], out_sh[d0]
        return WeightExpr(self.kind, self.payload, tuple(out_sh), self.base_shape, self.dtype, self.ops + (("transpose", d0, d1),))

    def squeeze(self, dim: int | None = None) -> WeightExpr:
        if dim is None:
            new_sh = tuple(d for d in self.shape if d != 1)
        else:
            nd = len(self.shape)
            d = dim + nd if dim < 0 else dim
            if not (0 <= d < nd):
                raise IndexError(f"squeeze({dim}) out of range for shape {self.shape}")
            if self.shape[d] != 1:
                return self
            new_sh = self.shape[:d] + self.shape[d + 1 :]
        return self.reshape(new_sh)

    def unsqueeze(self, dim: int) -> WeightExpr:
        nd = len(self.shape)
        d = dim + nd + 1 if dim < 0 else dim
        if not (0 <= d <= nd):
            raise IndexError(f"unsqueeze({dim}) out of range for shape {self.shape}")
        return self.reshape(self.shape[:d] + (1,) + self.shape[d:])


def _apply_gpu_ops(
    kernels: _WeightQuantKernels,
    drv: CudaDriver,
    staging: _GpuStagingBuffer,
    src_ptr: int,
    base_shape: tuple[int, ...],
    elem_bytes: int,
    ops: tuple[tuple[Any, ...], ...],
    stream: ctypes.c_void_p,
) -> tuple[int, tuple[int, ...]]:
    if not ops:
        return src_ptr, base_shape
    cur_ptr = src_ptr
    cur_shape = base_shape
    cur_strides = _contiguous_strides(cur_shape)
    cur_base = 0
    is_contig = True

    def _materialize() -> None:
        nonlocal cur_ptr, cur_strides, cur_base, is_contig
        if is_contig and cur_base == 0:
            return
        n_elems = numel(cur_shape)
        dst = staging.alloc(n_elems * elem_bytes)
        if is_contig:
            drv.memcpy_d2d_async(dst, cur_ptr + cur_base * elem_bytes, n_elems * elem_bytes, stream)
        elif len(cur_shape) == 2 and cur_base == 0 and cur_strides[0] == 1 and cur_strides[1] == cur_shape[0]:
            kernels.transpose_2d(cur_ptr, dst, cur_shape[1], cur_shape[0], elem_bytes, stream)
        elif (
            len(cur_shape) >= 2
            and cur_strides[-1] == 1
            and all(cur_strides[i] == cur_strides[i + 1] * cur_shape[i + 1] for i in range(len(cur_shape) - 2))
        ):
            rows = numel(cur_shape[:-1])
            cols = cur_shape[-1]
            kernels.copy_2d(cur_ptr, dst, rows, cur_strides[-2], cols, cols, cur_base, 0, elem_bytes, stream)
        else:
            kernels.strided_copy_nd(cur_ptr, dst, cur_shape, cur_strides, cur_base, elem_bytes, stream)
        cur_ptr = dst
        cur_strides = _contiguous_strides(cur_shape)
        cur_base = 0
        is_contig = True

    for op in ops:
        kind = op[0]
        if kind == "slice":
            norm = op[1]
            new_shape: list[int] = []
            new_strides: list[int] = []
            dim_i = 0
            for x in norm:
                if x is None:
                    new_shape.append(1)
                    new_strides.append(0)
                elif isinstance(x, int):
                    cur_base += x * cur_strides[dim_i]
                    dim_i += 1
                elif isinstance(x, slice):
                    length = max(0, (x.stop - x.start + x.step - 1) // x.step)
                    cur_base += x.start * cur_strides[dim_i]
                    new_shape.append(length)
                    new_strides.append(cur_strides[dim_i] * x.step)
                    dim_i += 1
            cur_shape = tuple(new_shape)
            cur_strides = tuple(new_strides)
            is_contig = cur_strides == _contiguous_strides(cur_shape)
        elif kind == "transpose":
            d0, d1 = op[1], op[2]
            sh_l, st_l = list(cur_shape), list(cur_strides)
            sh_l[d0], sh_l[d1] = sh_l[d1], sh_l[d0]
            st_l[d0], st_l[d1] = st_l[d1], st_l[d0]
            cur_shape, cur_strides = tuple(sh_l), tuple(st_l)
            is_contig = cur_strides == _contiguous_strides(cur_shape)
        elif kind == "reshape":
            if not is_contig:
                _materialize()
            cur_shape = op[1]
            cur_strides = _contiguous_strides(cur_shape)
        else:
            raise ValueError(f"Unknown GPU transform op: {kind!r}")

    _materialize()
    return cur_ptr, cur_shape


def _estimate_ops_scratch_bytes(base_shape: tuple[int, ...], elem_bytes: int, ops: tuple[tuple[Any, ...], ...]) -> int:
    if not ops:
        return 0
    max_elems = numel(base_shape)
    cur_sh = base_shape
    n_mats = 1
    for op in ops:
        if op[0] == "reshape":
            cur_sh = op[1]
            n_mats += 1
        elif op[0] == "transpose":
            sl = list(cur_sh)
            sl[op[1]], sl[op[2]] = sl[op[2]], sl[op[1]]
            cur_sh = tuple(sl)
        elif op[0] == "slice":
            _, cur_sh = normalize_slice_key(op[1], cur_sh)
        max_elems = max(max_elems, numel(cur_sh))
    return n_mats * _align256(max(16, max_elems * elem_bytes))
