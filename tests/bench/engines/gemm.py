"""ENGINE 3: Tensor Core GEMM 4096x4096x4096 benchmark vs sm121_sparse_nvfp4_training.py & cuBLAS."""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from modeltape.dist.collectives import create_transport
from modeltape.dist.spec import DistConfig, StreamId
from modeltape.ops._ctx import ExecContext
from modeltape.ops.gemm import launch_gemm_raw_blockscaled
from modeltape.runtime.cuda_driver import CudaDriver
from modeltape.runtime.cudagraph import CudaGraphRunner
from modeltape.runtime.tensor import GpuTensor
from tests.bench.runner import (
    SPEED_TOLERANCE_RATIO,
    BenchRow,
    SingleOpRunner,
    bench_mt_ms,
    bench_torch_ms,
    cleanup_gpu,
    load_godfile,
    min_cos_dict,
    record_row,
)


def _bench_god_nvfp4_gemm(god: Any, M: int, N: int, K: int, mode_name: str, iters: int = 20) -> float | None:
    try:
        import cutlass
        import cutlass.cute as cute
        from cutlass.cute.runtime import from_dlpack
    except Exception:
        return None
    dev = torch.device("cuda")
    os.environ.setdefault("CUTE_DSL_ARCH", "sm_121a")
    mode = getattr(god.KernelMode, mode_name)
    tm = god.choose_sm121_tile_m(M, N, "coop")
    kern = god.Sm121MaxMfuBlockScaledKernel(
        mode,
        scale_fmt=god.ScaleFormat.UE4M3,
        epilogue_mode=god.EpilogueMode.BF16,
        use_clc=True,
        use_bulk_oob_sf=True,
        use_mma_throughput_pragma=True,
        sched="coop",
        tile_m=tm,
    )
    plan = kern.plan
    is_mxfp8 = kern.is_mxfp8
    k_phys_a = K // (4 if (kern.is_sparse and not is_mxfp8) else 2)
    k_phys_b = K // (1 if is_mxfp8 else 2)
    num_kt = max(1, K // plan.tile_k)
    num_mt = (M + plan.tile_m - 1) // plan.tile_m
    num_nt = (N + plan.tile_n - 1) // plan.tile_n
    swz_grp, sweep_m = god.compute_l2_serpentine_swizzle(M, N, K, plan.tile_m, plan.tile_n, mode)

    tA = torch.randint(0, 255, (M, k_phys_a), dtype=torch.uint8, device=dev)
    tB = torch.randint(0, 255, (N, k_phys_b), dtype=torch.uint8, device=dev)
    tE = torch.full((num_mt * num_kt * plan.tile_m * kern.e_u32_per_stage,), 0x44444444, dtype=torch.int32, device=dev).view(torch.uint32)
    sf_init = 0x7F if is_mxfp8 else 0x38
    tSFA = torch.full((num_mt * num_kt * plan.tile_m * kern.sfa_bytes_per_row,), sf_init, dtype=torch.uint8, device=dev)
    tSFB = torch.full((num_nt * num_kt * plan.tile_n * kern.sfb_bytes_per_col,), sf_init, dtype=torch.uint8, device=dev)
    tA2 = torch.randint(0, 255, (M, k_phys_a), dtype=torch.uint8, device=dev)
    tSFA2 = torch.full((num_mt * num_kt * plan.tile_m * kern.sfa_bytes_per_row,), sf_init, dtype=torch.uint8, device=dev)
    tP2 = torch.zeros((num_kt,), dtype=torch.float32, device=dev)
    tC = torch.empty((M, N), dtype=torch.bfloat16, device=dev)
    tC_arg = tC.view(torch.uint8) if kern.use_tma_bf16_epi else tC

    c_args = [from_dlpack(t, assumed_align=16) for t in (tA, tB, tE, tSFA, tSFB, tA2, tSFA2, tP2, tC_arg)]
    cu_stream = god._as_cu_stream(torch.cuda.current_stream().cuda_stream)
    compiled = cute.compile(kern, *c_args, cutlass.Float32(1.0), cutlass.Int32(swz_grp), cutlass.Int32(sweep_m), cu_stream)
    ms = bench_torch_ms(lambda: compiled(*c_args, cutlass.Float32(1.0), cutlass.Int32(swz_grp), cutlass.Int32(sweep_m), cu_stream), 5, iters)
    del tA, tB, tE, tSFA, tSFB, tA2, tSFA2, tP2, tC
    cleanup_gpu()
    return ms


def _bench_raw_nvfp4_vs_god(god: Any, M: int, N: int, K: int, it: int, flops_1: float) -> None:
    god_nvfp4_f = _bench_god_nvfp4_gemm(god, M, N, K, "DENSE_NVFP4", iters=it)
    god_sp4_f = _bench_god_nvfp4_gemm(god, M, N, K, "SPARSE_NVFP4", iters=it)

    drv = CudaDriver.get()
    st_raw = drv.create_stream()
    ctx_raw = ExecContext(drv=drv, streams={StreamId.COMPUTE: st_raw}, transport=create_transport(DistConfig(), drv), strict_spills=True)
    for raw_lbl, r_mode, god_raw_ms in [("GEMM NVFP4 RAW (Dense)", 0, god_nvfp4_f), ("GEMM NVFP4 RAW (4:8 Sparse)", 1, god_sp4_f)]:
        try:
            is_sp = r_mode == 1
            tk = 256 if is_sp else 128
            tm = 256
            kpa = K // (4 if is_sp else 2)
            kpb = K // 2
            ta = GpuTensor.alloc((M, kpa), "u8", name="ra", zero=False)
            tb = GpuTensor.alloc((N, kpb), "u8", name="rb", zero=False)
            sfa = GpuTensor.alloc(((M // tm) * (K // tk) * tm * 8,), "u8", name="rsfa", zero=False)
            sfb = GpuTensor.alloc(((N // 128) * (K // tk) * 128 * 8,), "u8", name="rsfb", zero=False)
            te = GpuTensor.alloc(((M // tm) * (K // tk) * tm * 16,), "u8", name="re", zero=False) if is_sp else None
            tc = GpuTensor.alloc((M, N), "bf16", name="rc", zero=False)
            drv.memset_async(sfa.ptr, 0x38, sfa.nbytes, st_raw)
            drv.memset_async(sfb.ptr, 0x38, sfb.nbytes, st_raw)
            if te is not None:
                drv.memset_async(te.ptr, 0x44, te.nbytes, st_raw)
            def _launch_raw() -> None:
                launch_gemm_raw_blockscaled(
                    ctx_raw, r_mode, ta.ptr, tb.ptr, sfa.ptr, sfb.ptr,
                    (te.ptr if te is not None else 0), tc.ptr, M, N, K, st_raw,
                )
            # Capture in CUDA Graph to eliminate Python cuTensorMapEncodeTiled ctypes noise on 250us kernels!
            _launch_raw()
            drv.stream_sync(st_raw)
            cg_raw = CudaGraphRunner(st_raw)
            cg_raw.capture([("gpu", _launch_raw)])
            mt_raw_ms = bench_mt_ms(drv, st_raw, cg_raw.replay, warmup=5, iters=it)
            cg_raw.release()
            sp_raw = max((max(k.spill_stores, k.spill_loads) for c in ctx_raw.cubins.values() for k in c.kernels), default=0)
            tf_raw = flops_1 / (mt_raw_ms * 1e9)
            rat = (mt_raw_ms / god_raw_ms) if god_raw_ms else None
            ok_raw = (sp_raw == 0) and (rat is None or rat <= SPEED_TOLERANCE_RATIO)
            record_row(BenchRow("gemm", raw_lbl, f"{M}x{N}x{K}", "fwd", mt_raw_ms, god_raw_ms, rat, f"{tf_raw:5.1f}TF", None, sp_raw, True, "PASS" if ok_raw else "FAIL", "(pre-quant vs godfile)"))
            for t_ in (ta, tb, sfa, sfb, te, tc):
                if t_ is not None:
                    t_.free()
        except Exception as exc:
            record_row(BenchRow("gemm", raw_lbl, f"{M}x{N}x{K}", "fwd", status="FAIL", note=str(exc)[:140]))
    ctx_raw.free_all()
    drv.destroy_stream(st_raw)
    cleanup_gpu()


def bench_gemm(godfiles_dir: Path, quick: bool = False) -> None:
    print("\n=== [ENGINE 3] Tensor Core GEMM 4096x4096x4096 (vs sm121_sparse_nvfp4_training.py & cuBLAS) ===")
    god = load_godfile("sm121_sparse_nvfp4_training", godfiles_dir)
    torch.manual_seed(31)
    M, N, K = 4096, 4096, 4096
    it = 8 if quick else 20
    flops_1 = 2.0 * M * N * K
    flops_3 = 6.0 * M * N * K

    x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16) * (1.0 / math.sqrt(K))
    w = torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * (1.0 / math.sqrt(K))
    dy = torch.randn(M, N, device="cuda", dtype=torch.bfloat16)

    xr, wr = x.float().requires_grad_(True), w.float().requires_grad_(True)
    yr = F.linear(xr, wr)
    yr.backward(dy.float())

    cublas_f = bench_torch_ms(lambda: F.linear(x, w), 5, it)

    def _cublas_fb():
        xg, wg = x.detach().requires_grad_(True), w.detach().requires_grad_(True)
        F.linear(xg, wg).backward(dy)

    cublas_fb = bench_torch_ms(_cublas_fb, 4, it)

    _bench_raw_nvfp4_vs_god(god, M, N, K, it, flops_1)

    modes = [
        ("bf16",  'precision="bf16"',  cublas_f, cublas_fb, 0.999, SPEED_TOLERANCE_RATIO),
        ("mxfp8", 'precision="mxfp8"', cublas_f, cublas_fb, 0.995, 0.95),
        ("nvfp4", 'precision="nvfp4"', cublas_f, cublas_fb, 0.985, 0.85),
    ]
    for mlabel, attr_s, ref_f, ref_fb, cos_gate, ratio_gate in modes:
        src = f"""
model BenchGEMM<M={M}, N={N}, K={K}>:
    param w: [N, K]
    def forward(x: [M, K]) -> [M, N]:
        return linear(x, w, {attr_s})
"""
        try:
            r = SingleOpRunner(src)
            r.set_input("x", x)
            r.set_param("w", w)
            r.set_grad_out(dy, 0)
            r.run_fwdbwd()
            y_mt, dx_mt, dw_mt = r.get_out(0), r.get_input_grad("x"), r.get_param_grad("w")
            cg_ok = r.test_cudagraph()
            c_min, worst = min_cos_dict({"y": (y_mt, yr), "dx": (dx_mt, xr.grad), "dw": (dw_mt, wr.grad)})
            mt_f = r.time_fwd_ms(4, it)
            mt_fb = r.time_fwdbwd_ms(3, it)
            sp = r.max_spills()
            r.close()
            del y_mt, dx_mt, dw_mt
            cleanup_gpu()

            tf_f = flops_1 / (mt_f * 1e9)
            tf_fb = flops_3 / (mt_fb * 1e9)
            ratio_f = mt_f / ref_f
            ratio_fb = mt_fb / ref_fb
            ok_f = (sp == 0) and (c_min >= cos_gate) and (ratio_f <= ratio_gate)
            ok_fb = (sp == 0) and (c_min >= cos_gate) and bool(cg_ok) and (ratio_fb <= ratio_gate)
            record_row(BenchRow("gemm", f"GEMM {mlabel.upper()} (online)", f"{M}x{N}x{K}", "fwd", mt_f, ref_f, ratio_f, f"{tf_f:5.1f}TF", c_min, sp, cg_ok, "PASS" if ok_f else "FAIL", f"{worst} (online vs cuBLAS BF16)"))
            record_row(BenchRow("gemm", f"GEMM {mlabel.upper()} (online)", f"{M}x{N}x{K}", "f+b", mt_fb, ref_fb, ratio_fb, f"{tf_fb:5.1f}TF", c_min, sp, cg_ok, "PASS" if ok_fb else "FAIL", f"{worst} (online vs cuBLAS BF16)"))
        except Exception as exc:
            record_row(BenchRow("gemm", f"GEMM {mlabel.upper()}", f"{M}x{N}x{K}", "f+b", status="FAIL", note=str(exc)[:140]))

    del x, w, dy, xr, wr, yr
    cleanup_gpu()
