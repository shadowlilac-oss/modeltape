"""Shared execution context & helper utilities for thin SM121A op launchers."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass, field
from typing import Any

from modeltape.codegen.nvcc_cache import CompiledCubin, compile_csrc_file, compile_cuda
from modeltape.dist.collectives import CollectiveTransport
from modeltape.ir.graph import Node
from modeltape.runtime.cuda_driver import CudaDriver, c_i64, c_ptr
from modeltape.runtime.tensor import GpuTensor


def cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def extract_kw_tensors(node: Node, ins: list[GpuTensor]) -> tuple[list[GpuTensor], dict[str, GpuTensor]]:
    kw_names = node.attrs.get("_kw_tensors", ())
    n_kw = len(kw_names)
    if n_kw == 0:
        return ins, {}
    pos = ins[: len(ins) - n_kw]
    kws = dict(zip(kw_names, ins[len(ins) - n_kw :]))
    return pos, kws


def extract_bwd_parts(
    node: Node, ins: list[GpuTensor], outs: list[GpuTensor]
) -> tuple[list[GpuTensor], list[GpuTensor], list[GpuTensor], dict[int, GpuTensor], list[int]]:
    n_dy = int(node.attrs["n_out_grads"])
    n_in = int(node.attrs["n_fwd_ins"])
    dys = ins[:n_dy]
    fwd_ins = ins[n_dy : n_dy + n_in]
    fwd_outs = ins[n_dy + n_in :]
    diff_indices = [int(k) for k in node.attrs["diff_indices"]]
    grad_map = dict(zip(diff_indices, outs))
    fwd_out_ids = [node.inputs[n_dy + n_in + k].id for k in range(len(fwd_outs))]
    return dys, fwd_ins, fwd_outs, grad_map, fwd_out_ids


@dataclass
class ExecContext:
    """Holds CUDA driver, streams, compiled SM121A .cubins, and static pre-allocated scratch/aux buffers."""

    drv: CudaDriver
    streams: dict[Any, ctypes.c_void_p]
    transport: CollectiveTransport
    strict_spills: bool = True
    verify_sass: bool = False
    arch: str = "sm_121a"

    cubins: dict[str, CompiledCubin] = field(default_factory=dict)
    aux: dict[tuple[int, str], GpuTensor] = field(default_factory=dict)
    scratch: dict[tuple[int, str], GpuTensor] = field(default_factory=dict)
    elemwise_kernels: dict[int, tuple[str, CompiledCubin, bool, bool, int]] = field(default_factory=dict)
    rng_state: GpuTensor | None = None

    def get_rng_state(self) -> GpuTensor:
        if self.rng_state is None:
            self.rng_state = GpuTensor.alloc((2,), "i32", name="_rng_state", zero=True)
        return self.rng_state

    def get_csrc_fn(self, rel_path: str, func_name: str) -> ctypes.c_void_p:
        cubin = self.cubins.get(rel_path)
        if cubin is None:
            cubin = compile_csrc_file(
                rel_path,
                arch=self.arch,
                strict_spills=self.strict_spills,
                verify_sass=self.verify_sass,
            )
            self.cubins[rel_path] = cubin
        return self.drv.get_function(rel_path, cubin.cubin_bytes, func_name)

    def compile_inline_fn(self, key: str, source: str, func_name: str) -> tuple[CompiledCubin, ctypes.c_void_p]:
        cubin = self.cubins.get(key)
        if cubin is None:
            cubin = compile_cuda(
                source,
                key,
                arch=self.arch,
                strict_spills=self.strict_spills,
                verify_sass=self.verify_sass,
            )
            self.cubins[key] = cubin
        fn = self.drv.get_function(key, cubin.cubin_bytes, func_name)
        return cubin, fn

    def alloc_aux(self, val_id: int, tag: str, shape: tuple[int, ...], dtype: str) -> GpuTensor:
        k = (val_id, tag)
        t = self.aux.get(k)
        if t is None:
            t = GpuTensor.alloc(shape, dtype, name=f"aux_{val_id}_{tag}", zero=True)
            self.aux[k] = t
        return t

    def get_aux(self, val_id: int, tag: str) -> GpuTensor:
        return self.aux[(val_id, tag)]

    def alloc_scratch(self, node_id: int, tag: str, shape: tuple[int, ...], dtype: str) -> GpuTensor:
        k = (node_id, tag)
        t = self.scratch.get(k)
        if t is None:
            t = GpuTensor.alloc(shape, dtype, name=f"scr_{node_id}_{tag}", zero=True)
            self.scratch[k] = t
        return t

    def get_scratch(self, node_id: int, tag: str) -> GpuTensor:
        return self.scratch[(node_id, tag)]

    def cast_f32_to_bf16(self, src_f32: GpuTensor, dst_bf16: GpuTensor, stream: ctypes.c_void_p) -> None:
        n = dst_bf16.numel
        fn = self.get_csrc_fn("core/basic_ops.cu", "mt_cast_f32_to_bf16")
        self.drv.launch(
            fn, (cdiv(n, 256), 1, 1), (256, 1, 1),
            [c_ptr(src_f32.ptr), c_ptr(dst_bf16.ptr), c_i64(n)],
            stream,
        )

    def cast_bf16_to_f32(self, src_bf16: GpuTensor, dst_f32: GpuTensor, stream: ctypes.c_void_p) -> None:
        n = dst_f32.numel
        fn = self.get_csrc_fn("core/basic_ops.cu", "mt_cast_bf16_to_f32")
        self.drv.launch(
            fn, (cdiv(n, 256), 1, 1), (256, 1, 1),
            [c_ptr(src_bf16.ptr), c_ptr(dst_f32.ptr), c_i64(n)],
            stream,
        )

    def free_all(self) -> None:
        for t in self.aux.values():
            t.free()
        for t in self.scratch.values():
            t.free()
        if self.rng_state is not None:
            self.rng_state.free()
            self.rng_state = None
        self.aux.clear()
        self.scratch.clear()
