"""Exact per-node FLOPs, DRAM bytes, SM121A precision/SASS class & cubin resource cost model."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any

from modeltape.ir.graph import IRGraph, Node, nbytes, numel
from modeltape.ir.ops import COLLECTIVE_OPS, OpKind, VIEW_OPS
from modeltape.profile.analysis.hw_spec import GB10_PEAK_BW_GBPS, GB10_PEAK_TFLOPS


@dataclass
class NodeCostInfo:
    node_id: int
    op_name: str
    category: str
    precision: str
    sass_class: str
    kernel_name: str
    flops: int
    bytes_read: int
    bytes_write: int
    total_bytes: int
    arithmetic_intensity: float
    peak_tflops: float
    regs: int
    spill_stores: int
    spill_loads: int
    smem_bytes: int
    est_ms: float


def _resolve_node_precision(nd: Node, graph: IRGraph) -> tuple[str, str]:
    """Return (canonical_precision, sass_class) matching modeltape SM121A launchers."""
    op = nd.op
    raw = str(nd.attrs.get("precision", "auto") or "auto").lower().strip()
    sparse = bool(nd.attrs.get("sparse", False))

    if op in (OpKind.GEMM, OpKind.BWD_GEMM):
        M = N = K = 0
        if op == OpKind.GEMM and len(nd.inputs) >= 2:
            x, w = nd.inputs[0], nd.inputs[1]
            M = numel(x.shape[:-1]) if x.shape else 1
            K = x.shape[-1] if x.shape else 1
            N = w.shape[0] if w.shape else 1
        elif op == OpKind.BWD_GEMM and "n_out_grads" in nd.attrs:
            n_dy = int(nd.attrs["n_out_grads"])
            if len(nd.inputs) > n_dy + 1:
                x, w = nd.inputs[n_dy], nd.inputs[n_dy + 1]
                M = numel(x.shape[:-1]) if x.shape else 1
                K = x.shape[-1] if x.shape else 1
                N = w.shape[0] if w.shape else 1
        if raw in ("auto", ""):
            if min(M, N, K) < 128:
                return "bf16", "HMMA.16816.F32"
            return ("nvfp4_sparse", "SP.OMMA.SF.168128") if sparse else ("nvfp4", "OMMA.SF.16864")
        if raw in ("nvfp4_adaptive", "nvfp4_adaptive_rr", "nvfp4_adaptive_mixed", "nvfp4_pca"):
            return raw, "SP.OMMA.SF.168128"
        if raw in ("nvfp4_mixed", "nvfp4_pair_glu", "nvfp4_lowrank"):
            return raw, "SP.OMMA.SF.168128"
        if raw in ("nvfp4_sparse", "nvfp4_sp", "sp4") or (raw == "nvfp4" and sparse):
            return "nvfp4_sparse", "SP.OMMA.SF.168128"
        if raw in ("mxfp8_sparse",) or (raw == "mxfp8" and sparse):
            return "mxfp8_sparse", "SP.QMMA.SF.16864"
        if raw in ("nvfp4", "fp4"):
            return "nvfp4", "OMMA.SF.16864"
        if raw in ("mxfp8", "fp8"):
            return "mxfp8", "QMMA.SF.16832"
        return "bf16", "HMMA.16816.F32"

    if op in (OpKind.ATTN, OpKind.BWD_ATTN):
        if raw in ("nvfp4_sp", "nvfp4_sparse", "sp4", "sp4_nvfp4"):
            return "nvfp4_sparse", "SP.OMMA.SF.168128"
        if raw in ("mxfp8", "fp8"):
            return "mxfp8", "QMMA.SF.16832"
        if raw in ("bf16", "f16", "hmma"):
            return "bf16", "HMMA.16816.F32"
        q_idx = int(nd.attrs.get("n_out_grads", 0)) if op == OpKind.BWD_ATTN else 0
        if q_idx < len(nd.inputs) and len(nd.inputs[q_idx].shape) >= 3:
            sh = nd.inputs[q_idx].shape
            if sh[-1] >= 64 and numel(sh[:-2]) >= 128:
                return "nvfp4", "OMMA.SF.16864"
        return "bf16", "HMMA.16816.F32"

    if op in (OpKind.MOE, OpKind.BWD_MOE):
        return ("nvfp4_sparse", "SP.OMMA.SF.168128") if "sparse" in raw else ("nvfp4", "OMMA.SF.16864")
    if op in (OpKind.GDN, OpKind.BWD_GDN, OpKind.KDA, OpKind.BWD_KDA, OpKind.SSD, OpKind.BWD_SSD):
        if raw in ("nvfp4", "fp4"):
            return "nvfp4", "OMMA.SF.16864"
        if raw in ("bf16", "f16"):
            return "bf16", "HMMA.16816.F32"
        return "mxfp8", "QMMA.SF.16832"
    if op in (OpKind.SPARSE_INDEX, OpKind.SPARSE_INDEX_KL, OpKind.BWD_SPARSE_INDEX_KL):
        if "sparse" in raw or "sp4" in raw:
            return "nvfp4_sparse", "SP.OMMA.SF.168128"
        if raw in ("mxfp8", "fp8"):
            return "mxfp8", "QMMA.SF.16832"
        return "nvfp4", "OMMA.SF.16864"
    if op in (OpKind.CE, OpKind.BWD_CE, OpKind.HIRE_CE, OpKind.BWD_HIRE_CE):
        if op in (OpKind.HIRE_CE, OpKind.BWD_HIRE_CE):
            return "nvfp4_sparse", "SP.OMMA.SF.168128"
        if raw == "nvfp4":
            return "nvfp4", "OMMA.SF.16864"
        if raw == "mxfp8":
            return "mxfp8", "QMMA.SF.16832"
        if raw == "hybrid":
            return "hybrid", "QMMA/OMMA.SF"
        return "bf16", "HMMA.16816.F32"
    if op in VIEW_OPS:
        return "zero-copy", "ALIAS"
    if op in COLLECTIVE_OPS:
        return "bf16", "COMM"
    out_dt = nd.outputs[0].dtype if nd.outputs else "bf16"
    return ("f32", "FFMA.256B") if out_dt == "f32" else ("bf16", "LDG/STG.256B")


def _op_category(op: OpKind) -> str:
    if op in (OpKind.GEMM, OpKind.GEMM_HORIZ, OpKind.BWD_GEMM):
        return "GEMM"
    if op in (OpKind.ATTN, OpKind.BWD_ATTN, OpKind.SPARSE_INDEX, OpKind.SPARSE_INDEX_KL, OpKind.BWD_SPARSE_INDEX_KL):
        return "Attention"
    if op in (
        OpKind.GDN, OpKind.BWD_GDN, OpKind.KDA, OpKind.BWD_KDA, OpKind.SSD, OpKind.BWD_SSD,
        OpKind.CONV1D, OpKind.BWD_CONV1D, OpKind.CAUSAL_CONV1D_SILU, OpKind.BWD_CAUSAL_CONV1D_SILU,
    ):
        return "Linear Attn"
    if op in (OpKind.MOE, OpKind.BWD_MOE):
        return "MoE"
    if op in (OpKind.CE, OpKind.BWD_CE, OpKind.HIRE_CE, OpKind.BWD_HIRE_CE):
        return "Loss / CE"
    if op in (
        OpKind.RMSNORM, OpKind.BWD_RMSNORM, OpKind.LAYERNORM, OpKind.BWD_LAYERNORM,
        OpKind.RES_RMSNORM, OpKind.BWD_RES_RMSNORM, OpKind.QK_NORM_ROPE, OpKind.BWD_QK_NORM_ROPE,
        OpKind.ROPE, OpKind.BWD_ROPE, OpKind.RMSNORM_GATED, OpKind.BWD_RMSNORM_GATED,
    ):
        return "Norm / RoPE"
    if op in (
        OpKind.EMBED, OpKind.BWD_EMBED, OpKind.ENGRAM, OpKind.BWD_ENGRAM,
        OpKind.PLE, OpKind.BWD_PLE, OpKind.MHC, OpKind.BWD_MHC,
        OpKind.ATTN_RES, OpKind.BWD_ATTN_RES, OpKind.DCA_MIX, OpKind.BWD_DCA_MIX,
    ):
        return "Memory / Embed"
    if op in COLLECTIVE_OPS:
        return "Collective"
    if op in VIEW_OPS:
        return "View / Alias"
    if op == OpKind.GRAD_ACCUM:
        return "Grad Accum"
    return "Elementwise"


def _default_kernel_resources(op: OpKind, precision: str) -> tuple[str, int, int, int, int]:
    """Canonical SM121A kernel name & fallback resource info (overridden by live cubin ptxas metadata)."""
    if op in (OpKind.GEMM, OpKind.GEMM_HORIZ, OpKind.BWD_GEMM):
        if precision == "nvfp4_sparse":
            return "mt_gemm_nvfp4_sp_256_tma", 168, 0, 0, 92160
        if precision == "nvfp4":
            return "mt_gemm_nvfp4_d_256_tma", 168, 0, 0, 99496
        if precision == "mxfp8_sparse":
            return "mt_gemm_mxfp8_sp_256_tma", 160, 0, 0, 88064
        if precision == "mxfp8":
            return "mt_gemm_mxfp8_d_256_tma", 160, 0, 0, 81920
        return "mt_gemm_nt_bf16_256_tma", 152, 0, 0, 81920
    if op in (OpKind.ATTN, OpKind.BWD_ATTN):
        return f"mt_attn_{precision}_{'bwd' if op == OpKind.BWD_ATTN else 'fwd'}_d128", 144, 0, 0, 73728
    if op in (OpKind.MOE, OpKind.BWD_MOE):
        return f"mt_moe_{precision}_{'bwd' if op == OpKind.BWD_MOE else 'fwd'}", 168, 0, 0, 82944
    if op in (OpKind.GDN, OpKind.BWD_GDN, OpKind.KDA, OpKind.BWD_KDA, OpKind.SSD, OpKind.BWD_SSD):
        return f"mt_{op.name.lower()}_{precision}", 128, 0, 0, 65536
    if op in (OpKind.CE, OpKind.BWD_CE, OpKind.HIRE_CE, OpKind.BWD_HIRE_CE):
        return f"mt_{op.name.lower()}_chunked", 96, 0, 0, 32768
    if op in (OpKind.SPARSE_INDEX, OpKind.SPARSE_INDEX_KL, OpKind.BWD_SPARSE_INDEX_KL):
        return f"mt_{op.name.lower()}_{precision}", 112, 0, 0, 49152
    if op in (OpKind.RES_RMSNORM, OpKind.BWD_RES_RMSNORM, OpKind.RMSNORM, OpKind.BWD_RMSNORM, OpKind.RMSNORM_GATED, OpKind.BWD_RMSNORM_GATED):
        return f"mt_{op.name.lower()}_256b", 48, 0, 0, 4096
    if op in (OpKind.ROPE, OpKind.BWD_ROPE, OpKind.QK_NORM_ROPE, OpKind.BWD_QK_NORM_ROPE):
        return f"mt_{op.name.lower()}_2pi", 56, 0, 0, 4096
    if op in (OpKind.CAUSAL_CONV1D_SILU, OpKind.BWD_CAUSAL_CONV1D_SILU, OpKind.CONV1D, OpKind.BWD_CONV1D):
        return f"mt_{op.name.lower()}", 64, 0, 0, 16384
    if op in (OpKind.FUSED_ELEMWISE, OpKind.FUSED_ELEMWISE_BWD, OpKind.FUSED_GATED_ACT, OpKind.BWD_FUSED_GATED_ACT):
        return f"mt_{op.name.lower()}_256b", 40, 0, 0, 0
    if op in (OpKind.ENGRAM, OpKind.BWD_ENGRAM):
        return f"mt_{op.name.lower()}", 64, 0, 0, 8192
    if op in VIEW_OPS:
        return "zero_copy_view", 0, 0, 0, 0
    if op in COLLECTIVE_OPS:
        return f"mt_comm_{op.name.lower()}", 32, 0, 0, 0
    return f"mt_{op.name.lower()}", 36, 0, 0, 0


def _build_cubin_kernel_index(cubins: dict[str, Any] | None) -> dict[str, Any]:
    """Flatten live CompiledCubin KernelResourceInfo entries keyed by kernel name & source file."""
    idx: dict[str, Any] = {}
    if not cubins:
        return idx
    for ckey, cubin in cubins.items():
        for k in getattr(cubin, "kernels", ()):
            idx[k.name] = k
            idx[f"{ckey}:{k.name}"] = k
    return idx


def _match_live_kernel(
    op: OpKind, precision: str, default_name: str, cubin_index: dict[str, Any]
) -> tuple[str, int, int, int, int] | None:
    if not cubin_index:
        return None
    if default_name in cubin_index:
        k = cubin_index[default_name]
        return k.name, k.regs, k.spill_stores, k.spill_loads, k.smem_bytes
    prefixes: list[str] = []
    if op in (OpKind.GEMM, OpKind.BWD_GEMM):
        prefixes.append(
            "mt_gemm_nvfp4" if "nvfp4" in precision else ("mt_gemm_mxfp8" if "mxfp8" in precision else "mt_gemm_")
        )
    elif op in (OpKind.ATTN, OpKind.BWD_ATTN):
        prefixes.append("mt_attn")
    elif op in (OpKind.MOE, OpKind.BWD_MOE):
        prefixes.append("mt_moe")
    elif op in (OpKind.GDN, OpKind.BWD_GDN):
        prefixes.append("mt_gdn")
    elif op in (OpKind.CE, OpKind.BWD_CE, OpKind.HIRE_CE, OpKind.BWD_HIRE_CE):
        prefixes.append("mt_ce")
    else:
        prefixes.append(f"mt_{op.name.lower()}")
    for pref in prefixes:
        for kname, k in cubin_index.items():
            if ":" not in kname and pref in kname:
                return k.name, k.regs, k.spill_stores, k.spill_loads, k.smem_bytes
    return None


def _gemm_bytes(M: int, N: int, K: int, prec: str) -> tuple[int, int]:
    if prec in ("nvfp4", "nvfp4_sparse"):
        bpe_w = 0.5625 if prec == "nvfp4" else 0.34375
        return int(M * K * 2 + N * K * bpe_w), int(M * N * 2)
    if prec in ("mxfp8", "mxfp8_sparse"):
        bpe_w = 1.03125 if prec == "mxfp8" else 0.640625
        return int(M * K * 2 + N * K * bpe_w), int(M * N * 2)
    return int((M * K + N * K) * 2), int(M * N * 2)


def _gemm_cost(nd: Node, precision: str) -> tuple[int, int, int] | None:
    if nd.op == OpKind.GEMM_HORIZ and len(nd.inputs) >= 3:
        x = nd.inputs[0]
        M = numel(x.shape[:-1]) if x.shape else 1
        K = x.shape[-1] if x.shape else 1
        N = sum(w.shape[0] for w in nd.inputs[1:])
        br, bw = _gemm_bytes(M, N, K, precision)
        return 2 * M * N * K, br, bw
    if nd.op == OpKind.GEMM and len(nd.inputs) >= 2:
        x, w = nd.inputs[0], nd.inputs[1]
        M = numel(x.shape[:-1]) if x.shape else 1
        K = x.shape[-1] if x.shape else 1
        N = w.shape[0] if w.shape else 1
        br, bw = _gemm_bytes(M, N, K, precision)
        return 2 * M * N * K, br, bw
    if nd.op == OpKind.BWD_GEMM and "n_out_grads" in nd.attrs:
        n_dy = int(nd.attrs["n_out_grads"])
        diff_indices = set(int(k) for k in nd.attrs.get("diff_indices", (0, 1)))
        if len(nd.inputs) > n_dy + 1:
            x, w = nd.inputs[n_dy], nd.inputs[n_dy + 1]
            M = numel(x.shape[:-1]) if x.shape else 1
            K = x.shape[-1] if x.shape else 1
            N = w.shape[0] if w.shape else 1
            flops = br = bw = 0
            if 0 in diff_indices:
                flops += 2 * M * K * N
                r0, w0 = _gemm_bytes(M, K, N, precision)
                br += r0
                bw += w0
            if 1 in diff_indices:
                flops += 2 * N * K * M
                r1, w1 = _gemm_bytes(N, K, M, precision)
                br += r1
                bw += w1
            return flops, br, bw
    return None


def _seq_mixer_cost(nd: Node, bytes_read: int, bytes_write: int) -> tuple[int, int, int] | None:
    op = nd.op
    if op in (OpKind.ATTN, OpKind.BWD_ATTN):
        q_idx = int(nd.attrs.get("n_out_grads", 0)) if op == OpKind.BWD_ATTN else 0
        if q_idx + 2 < len(nd.inputs) and len(nd.inputs[q_idx].shape) >= 3:
            q_sh, v_sh = nd.inputs[q_idx].shape, nd.inputs[q_idx + 2].shape
            T, H, Dk, Dv = numel(q_sh[:-2]), q_sh[-2], q_sh[-1], v_sh[-1]
            if "indices" in nd.attrs.get("_kw_tensors", ()):
                k_eff = min(T, int(nd.attrs.get("top_k") or 2048))
                fwd_flops = int(2 * T * k_eff * H * (Dk + Dv))
            else:
                factor = 0.5 if bool(nd.attrs.get("causal", True)) else 1.0
                fwd_flops = int(2 * T * T * H * (Dk + Dv) * factor)
            return (int(fwd_flops * 2.5) if op == OpKind.BWD_ATTN else fwd_flops), bytes_read, bytes_write

    if op in (OpKind.SPARSE_INDEX, OpKind.SPARSE_INDEX_KL, OpKind.BWD_SPARSE_INDEX_KL):
        q_idx = int(nd.attrs.get("n_out_grads", 0)) if op == OpKind.BWD_SPARSE_INDEX_KL else 0
        if q_idx < len(nd.inputs) and len(nd.inputs[q_idx].shape) >= 3:
            sh = nd.inputs[q_idx].shape
            base = int(numel(sh[:-2]) ** 2 * sh[-2] * sh[-1])
            return (base * 2 if op == OpKind.BWD_SPARSE_INDEX_KL else base), bytes_read, bytes_write

    if op in (OpKind.GDN, OpKind.BWD_GDN, OpKind.KDA, OpKind.BWD_KDA, OpKind.SSD, OpKind.BWD_SSD):
        q_idx = int(nd.attrs.get("n_out_grads", 0)) if op.name.startswith("BWD_") else 0
        if q_idx + 2 < len(nd.inputs) and len(nd.inputs[q_idx].shape) >= 3:
            q_sh, v_sh = nd.inputs[q_idx].shape, nd.inputs[q_idx + 2].shape
            T, H_v, Dk, Dv = numel(q_sh[:-2]), v_sh[-2], q_sh[-1], v_sh[-1]
            fwd_flops = int(T * H_v * (4 * 64 * Dk + 4 * Dk * Dv))
            return (int(fwd_flops * 2.5) if op.name.startswith("BWD_") else fwd_flops), bytes_read, bytes_write
    return None


def _structured_op_cost(
    nd: Node, precision: str, bytes_read: int, bytes_write: int
) -> tuple[int, int, int] | None:
    op = nd.op
    if op in (OpKind.MOE, OpKind.BWD_MOE):
        x_idx = int(nd.attrs.get("n_out_grads", 0)) if op == OpKind.BWD_MOE else 0
        if x_idx + 3 < len(nd.inputs):
            x, w_rtr, w_eg = nd.inputs[x_idx], nd.inputs[x_idx + 1], nd.inputs[x_idx + 2]
            T = numel(x.shape[:-1]) if x.shape else 1
            D = x.shape[-1] if x.shape else 1
            E = w_rtr.shape[0] if w_rtr.shape else 1
            H_e = w_eg.shape[1] if len(w_eg.shape) >= 2 else D
            top_k = int(nd.attrs.get("top_k", 2))
            fwd_flops = 2 * T * E * D + 6 * T * top_k * H_e * D
            flops = 2 * fwd_flops if op == OpKind.BWD_MOE else fwd_flops
            active_e = min(E, max(top_k, int(E * min(1.0, (T * top_k) / max(1, E * 64)))))
            w_bpe = 0.5625 if "nvfp4" in precision else 2.0
            eff_br = int(T * D * 2 + active_e * 3 * H_e * D * w_bpe)
            eff_bw = int(T * D * 2)
            if op == OpKind.BWD_MOE:
                eff_br, eff_bw = eff_br * 2, eff_bw * 2
            return flops, eff_br, eff_bw

    if op in (OpKind.CE, OpKind.BWD_CE, OpKind.HIRE_CE, OpKind.BWD_HIRE_CE):
        x_idx = int(nd.attrs.get("n_out_grads", 0)) if op.name.startswith("BWD_") else 0
        if x_idx + 1 < len(nd.inputs):
            x, w_lm = nd.inputs[x_idx], nd.inputs[x_idx + 1]
            T = numel(x.shape[:-1]) if x.shape else 1
            D = x.shape[-1] if x.shape else 1
            V = w_lm.shape[0] if w_lm.shape else 1
            flops = (4 * T * V * D + 5 * T * V) if op.name.startswith("BWD_") else (2 * T * V * D + 5 * T * V)
            return flops, bytes_read, bytes_write

    if op in (OpKind.CONV1D, OpKind.BWD_CONV1D, OpKind.CAUSAL_CONV1D_SILU, OpKind.BWD_CAUSAL_CONV1D_SILU):
        x_idx = int(nd.attrs.get("n_out_grads", 0)) if op.name.startswith("BWD_") else 0
        if x_idx + 1 < len(nd.inputs):
            x, w = nd.inputs[x_idx], nd.inputs[x_idx + 1]
            T = numel(x.shape[:-1]) if x.shape else 1
            C = x.shape[-1] if x.shape else 1
            K = w.shape[-1] if w.shape else 4
            fwd_flops = 2 * T * C * K
            return (2 * fwd_flops if op.name.startswith("BWD_") else fwd_flops), bytes_read, bytes_write

    if op in (OpKind.ENGRAM, OpKind.BWD_ENGRAM):
        x_idx = int(nd.attrs.get("n_out_grads", 0)) if op == OpKind.BWD_ENGRAM else 0
        if x_idx + 3 < len(nd.inputs):
            x, w_k = nd.inputs[x_idx], nd.inputs[x_idx + 3]
            T = numel(x.shape[:-1]) if x.shape else 1
            D = x.shape[-1] if x.shape else 1
            D_eng = w_k.shape[-1] if w_k.shape else 256
            fwd_flops = 4 * T * D * D_eng
            flops = 2 * fwd_flops if op == OpKind.BWD_ENGRAM else fwd_flops
            n_h = int(nd.attrs.get("n_hashes", 4))
            eff_br = int(T * D * 2 + T * n_h * D_eng * 2 + 2 * D * D_eng * 2)
            return flops, eff_br, bytes_write
    return None


def compute_node_flops_and_bytes(nd: Node, precision: str) -> tuple[int, int, int]:
    """Compute exact (flops, bytes_read, bytes_write) for one SSA Node."""
    op = nd.op
    if op in VIEW_OPS or op == OpKind.CONSTANT:
        return 0, 0, 0

    bytes_read = sum(nbytes(v.shape, v.dtype) for v in nd.inputs)
    bytes_write = sum(nbytes(v.shape, v.dtype) for v in nd.outputs)

    for res in (
        _gemm_cost(nd, precision),
        _seq_mixer_cost(nd, bytes_read, bytes_write),
        _structured_op_cost(nd, precision, bytes_read, bytes_write),
    ):
        if res is not None:
            return res

    if op in (OpKind.EMBED, OpKind.BWD_EMBED):
        out_n = numel(nd.outputs[0].shape) if nd.outputs else 0
        return out_n, out_n * 2, out_n * 2
    if op in COLLECTIVE_OPS:
        n_el = numel(nd.inputs[0].shape) if nd.inputs else 0
        return n_el, bytes_read, bytes_write

    n_el = max((numel(v.shape) for v in nd.outputs), default=0) or (numel(nd.inputs[0].shape) if nd.inputs else 0)
    flops_per_el = 4
    if op in (OpKind.RMSNORM, OpKind.BWD_RMSNORM, OpKind.LAYERNORM, OpKind.BWD_LAYERNORM, OpKind.RES_RMSNORM, OpKind.BWD_RES_RMSNORM):
        flops_per_el = 8
    elif op in (OpKind.QK_NORM_ROPE, OpKind.BWD_QK_NORM_ROPE, OpKind.RMSNORM_GATED, OpKind.BWD_RMSNORM_GATED):
        flops_per_el = 12
    elif op in (OpKind.ROPE, OpKind.BWD_ROPE, OpKind.FUSED_GATED_ACT, OpKind.BWD_FUSED_GATED_ACT):
        flops_per_el = 6
    elif op in (OpKind.FUSED_ELEMWISE, OpKind.FUSED_ELEMWISE_BWD):
        flops_per_el = max(4, 3 * len(nd.attrs.get("sub_ops", ())))
    elif op == OpKind.GRAD_ACCUM:
        flops_per_el = 1
    return int(n_el * flops_per_el), bytes_read, bytes_write


def analyze_graph_costs(graph: IRGraph, cubins: dict[str, Any] | None = None) -> dict[int, NodeCostInfo]:
    """Compute analytical cost + live cubin resource metadata for every SSA node in IRGraph."""
    cubin_idx = _build_cubin_kernel_index(cubins)
    costs: dict[int, NodeCostInfo] = {}

    for nd in graph.nodes:
        prec, sass = _resolve_node_precision(nd, graph)
        cat = _op_category(nd.op)
        flops, br, bw = compute_node_flops_and_bytes(nd, prec)
        tot_b = br + bw
        ai = (flops / tot_b) if tot_b > 0 else 0.0
        peak_tf = GB10_PEAK_TFLOPS.get(prec, GB10_PEAK_TFLOPS["bf16"])

        kname, regs, ss, sl, smem = _default_kernel_resources(nd.op, prec)
        live = _match_live_kernel(nd.op, prec, kname, cubin_idx)
        if live is not None:
            kname, regs, ss, sl, smem = live

        if nd.op in VIEW_OPS or nd.op == OpKind.CONSTANT:
            est_ms = 0.0
        else:
            comp_eff = 0.68 if prec in ("nvfp4", "nvfp4_sparse") else (0.72 if prec == "mxfp8" else 0.76)
            t_comp_ms = (flops / (peak_tf * 1e12 * comp_eff)) * 1e3 if flops > 0 else 0.0
            t_mem_ms = (tot_b / (GB10_PEAK_BW_GBPS * 1e9 * 0.78)) * 1e3 if tot_b > 0 else 0.0
            if nd.op == OpKind.ENGRAM and str(nd.attrs.get("offload", "gpu")).lower() == "nvme":
                t_mem_ms = max(t_mem_ms, (tot_b / 6.0e9) * 1e3)
            est_ms = max(0.008, t_comp_ms, t_mem_ms)

        costs[nd.id] = NodeCostInfo(
            node_id=nd.id,
            op_name=nd.op.name,
            category=cat,
            precision=prec,
            sass_class=sass,
            kernel_name=kname,
            flops=flops,
            bytes_read=br,
            bytes_write=bw,
            total_bytes=tot_b,
            arithmetic_intensity=ai,
            peak_tflops=peak_tf,
            regs=regs,
            spill_stores=ss,
            spill_loads=sl,
            smem_bytes=smem,
            est_ms=est_ms,
        )
    return costs


def infer_active_precision(
    graph: IRGraph, costs: dict[int, NodeCostInfo], override: str | None = None
) -> tuple[str, float]:
    """Determine the model's active compute precision & GB10 SM121A peak TFLOPS."""
    if override:
        key = override.lower().strip()
        return key, GB10_PEAK_TFLOPS.get(key, 250.0)
    flops_by_prec: dict[str, int] = defaultdict(int)
    for c in costs.values():
        if c.flops > 0 and c.precision in GB10_PEAK_TFLOPS:
            flops_by_prec[c.precision] += c.flops
    if not flops_by_prec:
        return "bf16", GB10_PEAK_TFLOPS["bf16"]
    dom = max(flops_by_prec.items(), key=lambda kv: kv[1])[0]
    return dom, GB10_PEAK_TFLOPS[dom]


def _infer_seq_len(graph: IRGraph) -> int:
    for iv in graph.inputs:
        if iv.name in ("tokens", "input_ids", "pos") and iv.shape:
            return int(numel(iv.shape))
    for iv in graph.inputs:
        if iv.shape:
            return int(numel(iv.shape))
    return 1
