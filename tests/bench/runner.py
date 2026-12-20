"""Shared GB10 CUDA timing harness, zero-copy Torch <-> GpuTensor interop, and SingleOpRunner."""

from __future__ import annotations

import ctypes
import gc
import importlib.util
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modeltape import Model
from modeltape.codegen.nvcc_cache import SM121A_MAX_SMEM_BYTES
from modeltape.dist.spec import StreamId
from modeltape.ir.ops import OpKind
from modeltape.runtime.cuda_driver import CudaDriver
from modeltape.runtime.cudagraph import CudaGraphRunner
from modeltape.runtime.tensor import GpuTensor

GB10_PEAK_BW_GBS = 273.0
SPEED_TOLERANCE_RATIO = 1.10  # Reject if >10% slower than backup god file


@dataclass
class BenchRow:
    engine: str
    case: str
    shape: str
    phase: str
    mt_ms: float | None = None
    god_ms: float | None = None
    ratio: float | None = None          # mt_ms / god_ms (<= 1.10 passes)
    metric: str = ""                    # TFLOPS, GB/s, B/p, etc.
    cos_min: float | None = None
    spills: int = 0
    cudagraph_ok: bool | None = None
    status: str = "PASS"
    note: str = ""


ALL_ROWS: list[BenchRow] = []


def record_row(row: BenchRow) -> BenchRow:
    ALL_ROWS.append(row)
    mt_s = f"{row.mt_ms:7.3f}ms" if row.mt_ms is not None else "      N/A"
    gd_s = f"{row.god_ms:7.3f}ms" if row.god_ms is not None else "      N/A"
    rt_s = f"{row.ratio:5.2f}x" if row.ratio is not None else "   N/A"
    cs_s = f"{row.cos_min:.5f}" if row.cos_min is not None else "    N/A"
    cg_s = "CG:OK" if row.cudagraph_ok is True else ("CG:FAIL" if row.cudagraph_ok is False else "CG:N/A")
    print(
        f"  [{row.status:4s}] {row.case:32s} ({row.phase:4s}) | "
        f"mt={mt_s} vs god={gd_s} ({rt_s}) | cos={cs_s} | spill={row.spills} | {cg_s} | {row.metric} {row.note}",
        flush=True,
    )
    return row


_GOD_CACHE: dict[str, Any] = {}


def load_godfile(name: str, godfiles_dir: Path) -> Any:
    if name in _GOD_CACHE:
        return _GOD_CACHE[name]
    path = godfiles_dir / f"{name}.py"
    if not path.exists():
        raise FileNotFoundError(f"God file not found: {path}")
    if str(godfiles_dir) not in sys.path:
        sys.path.insert(0, str(godfiles_dir))
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    _GOD_CACHE[name] = mod
    return mod


_TIMING_BOUND = False


def _ensure_timing_bindings(drv: CudaDriver) -> None:
    global _TIMING_BOUND
    if _TIMING_BOUND:
        return
    L = drv.lib
    L.cuEventSynchronize.argtypes = [ctypes.c_void_p]
    L.cuEventElapsedTime.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_void_p, ctypes.c_void_p]
    _TIMING_BOUND = True


def bench_torch_ms(fn: Callable[[], Any], warmup: int = 3, iters: int = 10) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    e0 = torch.cuda.Event(enable_timing=True)
    e1 = torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(iters):
        fn()
    e1.record()
    torch.cuda.synchronize()
    return float(e0.elapsed_time(e1)) / iters


def bench_mt_ms(drv: CudaDriver, stream: ctypes.c_void_p, fn: Callable[[], Any], warmup: int = 3, iters: int = 10) -> float:
    _ensure_timing_bindings(drv)
    for _ in range(warmup):
        fn()
    drv.stream_sync(stream)
    ev0, ev1 = ctypes.c_void_p(), ctypes.c_void_p()
    drv._check(drv.lib.cuEventCreate(ctypes.byref(ev0), 0), "cuEventCreate(timing)")
    drv._check(drv.lib.cuEventCreate(ctypes.byref(ev1), 0), "cuEventCreate(timing)")
    try:
        drv._check(drv.lib.cuEventRecord(ev0, stream), "cuEventRecord(0)")
        for _ in range(iters):
            fn()
        drv._check(drv.lib.cuEventRecord(ev1, stream), "cuEventRecord(1)")
        drv._check(drv.lib.cuEventSynchronize(ev1), "cuEventSynchronize")
        ms = ctypes.c_float(0.0)
        drv._check(drv.lib.cuEventElapsedTime(ctypes.byref(ms), ev0, ev1), "cuEventElapsedTime")
        return float(ms.value) / iters
    finally:
        drv.destroy_event(ev0)
        drv.destroy_event(ev1)


def bench_wall_ms(fn: Callable[[], Any], warmup: int = 3, iters: int = 10) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    CudaDriver.get().ctx_sync()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    CudaDriver.get().ctx_sync()
    return (time.perf_counter() - t0) * 1000.0 / iters


_MT_TO_TORCH_DTYPE = {
    "bf16": torch.bfloat16,
    "f32": torch.float32,
    "i32": torch.int32,
    "i64": torch.int64,
    "u8": torch.uint8,
}


def copy_torch_to_mt(src: torch.Tensor, dst: GpuTensor, stream: ctypes.c_void_p | None = None) -> None:
    expected_dt = _MT_TO_TORCH_DTYPE[dst.dtype]
    t = src.detach()
    if t.dtype != expected_dt:
        t = t.to(expected_dt)
    if not t.is_cuda:
        t = t.cuda()
    t = t.contiguous()
    assert tuple(t.shape) == tuple(dst.shape), f"Shape mismatch: torch {tuple(t.shape)} vs mt {dst.shape}"
    torch.cuda.synchronize()
    drv = CudaDriver.get()
    drv.memcpy_d2d_async(dst.ptr, int(t.data_ptr()), dst.nbytes, stream)
    if stream is not None:
        drv.stream_sync(stream)
    else:
        drv.ctx_sync()


def mt_to_torch(src: GpuTensor, stream: ctypes.c_void_p | None = None) -> torch.Tensor:
    dt = _MT_TO_TORCH_DTYPE[src.dtype]
    drv = CudaDriver.get()
    if stream is not None:
        drv.stream_sync(stream)
    else:
        drv.ctx_sync()
    out = torch.empty(src.shape, dtype=dt, device="cuda")
    drv.memcpy_d2d_async(int(out.data_ptr()), src.ptr, src.nbytes, stream)
    if stream is not None:
        drv.stream_sync(stream)
    else:
        drv.ctx_sync()
    return out


def cosine_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().float().reshape(-1)
    bf = b.detach().float().reshape(-1)
    if not (torch.isfinite(af).all() and torch.isfinite(bf).all()):
        return float("nan")
    na = torch.linalg.vector_norm(af).item()
    nb = torch.linalg.vector_norm(bf).item()
    if na < 1e-12 and nb < 1e-12:
        return 1.0
    return float(torch.dot(af, bf).item() / (max(na, 1e-12) * max(nb, 1e-12)))


def min_cos_dict(pairs: dict[str, tuple[torch.Tensor, torch.Tensor]]) -> tuple[float, str]:
    mc = 1.0
    worst = ""
    for k, (a, b) in pairs.items():
        c = cosine_sim(a, b)
        if math.isnan(c) or c < mc:
            mc = c
            worst = f"{k}={c:.5f}"
    return mc, worst


def cleanup_gpu() -> None:
    gc.collect()
    torch.cuda.empty_cache()


class SingleOpRunner:
    """Compiles a minimal .tape snippet and drives fwd/bwd directly on GPU with zero H2D overhead."""

    def __init__(
        self,
        source: str,
        *,
        enable_autodiff: bool = True,
        enable_fusion: bool = True,
        strict_spills: bool = True,
        **overrides: Any,
    ) -> None:
        self.model = Model.from_source(
            source,
            cudagraph=False,
            enable_autodiff=enable_autodiff,
            enable_fusion=enable_fusion,
            strict_spills=strict_spills,
            **overrides,
        )
        assert self.model.executor is not None
        self.ex = self.model.executor
        self.drv = self.ex.drv
        self.stream = self.ex.streams[StreamId.COMPUTE]
        self.fwd_nodes = list(self.ex._fwd_nodes)
        all_bwd = [nd for nd in self.ex._all_nodes if nd.is_backward]
        # Strip only top-level graph output seed CONSTANTs; keep internal zero_* sibling constants.
        out_names = {o.name for o in self.model.graph.outputs}
        seed_names = {"d_loss"} | {f"zero_{n}" for n in out_names}
        self.bwd_const_nodes = [
            nd for nd in all_bwd
            if nd.op == OpKind.CONSTANT and nd.outputs and nd.outputs[0].name in seed_names
        ]
        seed_ids = {nd.id for nd in self.bwd_const_nodes}
        self.bwd_nodes = [nd for nd in all_bwd if nd.id not in seed_ids]

        self.grad_out_tensors: dict[int, GpuTensor] = {}
        self._weights_dirty = True
        if self.bwd_const_nodes:
            name_to_idx = {"d_loss": 0}
            for oi, ov in enumerate(self.model.graph.outputs):
                if oi > 0:
                    name_to_idx[f"zero_{ov.name}"] = oi
            for cnd in self.bwd_const_nodes:
                idx = name_to_idx.get(cnd.outputs[0].name)
                if idx is not None:
                    self.grad_out_tensors[idx] = self.ex.val_tensors[cnd.outputs[0].id]
            seed_val_ids = {cnd.outputs[0].id for cnd in self.bwd_const_nodes}
            if seed_val_ids and self.ex._l2_discards:
                self.ex._l2_discards = {
                    nid: tuple(v for v in vids if v not in seed_val_ids)
                    for nid, vids in self.ex._l2_discards.items()
                }

    @property
    def ops(self) -> list[OpKind]:
        return [nd.op for nd in self.model.graph.nodes]

    def set_input(self, name: str, t: torch.Tensor) -> None:
        copy_torch_to_mt(t, self.ex.inputs[name], self.stream)

    def set_param(self, name: str, t: torch.Tensor) -> None:
        copy_torch_to_mt(t, self.ex.params[name], self.stream)
        self.ex.params[name].mark_dirty()
        self._weights_dirty = True

    def _sync_weights(self) -> None:
        if self._weights_dirty:
            self.ex.ensure_compute_weights()
            self._weights_dirty = False

    def set_grad_out(self, t: torch.Tensor, idx: int = 0) -> None:
        copy_torch_to_mt(t, self.grad_out_tensors[idx], self.stream)

    def init_default_bwd_seeds(self) -> None:
        if self.bwd_const_nodes:
            self.ex._run_node_list(self.bwd_const_nodes)
            self.drv.stream_sync(self.stream)

    def run_fwd(self) -> None:
        self._sync_weights()
        self.ex._run_node_list(self.fwd_nodes)

    def run_bwd(self) -> None:
        self._sync_weights()
        self.ex._run_node_list(self.bwd_nodes)

    def run_fwdbwd(self) -> None:
        self._sync_weights()
        self.ex._run_node_list(self.fwd_nodes)
        self.ex._run_node_list(self.bwd_nodes)

    def sync(self) -> None:
        self.drv.stream_sync(self.stream)

    def get_out(self, idx: int = 0) -> torch.Tensor:
        return mt_to_torch(self.ex.val_tensors[self.model.graph.outputs[idx].id], self.stream)

    def get_param_grad(self, name: str) -> torch.Tensor:
        g = self.ex.params[name].grad
        assert g is not None, f"No grad for param {name}"
        return mt_to_torch(g, self.stream)

    def get_input_grad(self, name: str) -> torch.Tensor:
        gv = self.model.graph.input_grads[name]
        return mt_to_torch(self.ex.val_tensors[gv.id], self.stream)

    def max_spills(self) -> int:
        ms = 0
        for cubin in self.ex.ctx.cubins.values():
            for k in cubin.kernels:
                ms = max(ms, k.spill_stores, k.spill_loads)
                assert k.smem_bytes <= SM121A_MAX_SMEM_BYTES, f"{k.name} SMEM {k.smem_bytes} > {SM121A_MAX_SMEM_BYTES}"
        return ms

    def test_cudagraph(self) -> bool:
        runner = CudaGraphRunner(self.stream)
        nodes = self.fwd_nodes + self.bwd_nodes
        try:
            self._sync_weights()
            self.ex._run_node_list(nodes)
            self.drv.stream_sync(self.stream)
            runner.capture([("gpu", lambda: self.ex._run_node_list(nodes))])
            runner.replay()
            self.drv.stream_sync(self.stream)
            return True
        except Exception as exc:
            print(f"    [CG ERROR] {exc}", flush=True)
            return False
        finally:
            runner.release()

    def time_fwd_ms(self, warmup: int = 3, iters: int = 10) -> float:
        return bench_mt_ms(self.drv, self.stream, self.run_fwd, warmup=warmup, iters=iters)

    def time_fwdbwd_ms(self, warmup: int = 2, iters: int = 8) -> float:
        return bench_mt_ms(self.drv, self.stream, self.run_fwdbwd, warmup=warmup, iters=iters)

    def close(self) -> None:
        self.model.close()


def print_summary_table() -> bool:
    print("\n" + "=" * 124)
    print("HEAD-TO-HEAD GB10 (SM121A) BENCHMARK & PARITY SUMMARY: modeltape vs /godfiles/sm121_*.py")
    print("=" * 124)
    hdr = f"| {'Engine':7s} | {'Case':30s} | {'Shape':22s} | {'Ph':3s} | {'mt ms':>8s} | {'god ms':>8s} | {'Ratio':>6s} | {'Cos':>7s} | {'Sp':>2s} | {'Metric':24s} | {'St':4s} |"
    sep = "|" + "|".join("-" * len(p) for p in hdr.split("|")[1:-1]) + "|"
    print(hdr)
    print(sep)
    all_pass = True
    for r in ALL_ROWS:
        if r.status != "PASS":
            all_pass = False
        mt_s = f"{r.mt_ms:8.3f}" if r.mt_ms is not None else "     N/A"
        gd_s = f"{r.god_ms:8.3f}" if r.god_ms is not None else "     N/A"
        rt_s = f"{r.ratio:5.2f}x" if r.ratio is not None else "   N/A"
        cs_s = f"{r.cos_min:7.5f}" if (r.cos_min is not None and not math.isnan(r.cos_min)) else "    N/A"
        print(
            f"| {r.engine:7s} | {r.case[:30]:30s} | {r.shape[:22]:22s} | {r.phase:3s} | "
            f"{mt_s} | {gd_s} | {rt_s} | {cs_s} | {r.spills:2d} | {r.metric[:24]:24s} | {r.status:4s} |"
        )
    print("=" * 124)
    n_pass = sum(1 for r in ALL_ROWS if r.status == "PASS")
    print(f"RESULT: {n_pass}/{len(ALL_ROWS)} benchmarks PASSED (gate: 0 spills, exact parity, <=1.10x godfile ms)")
    return all_pass
