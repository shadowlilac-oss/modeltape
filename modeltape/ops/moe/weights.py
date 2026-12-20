"""SM121A MoE precision/routing configuration, tiling helpers, and pre-quantized NVFP4 weight bundles."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass

from modeltape.ops._ctx import ExecContext
from modeltape.runtime.cuda_driver import c_i32, c_i64, c_ptr
from modeltape.runtime.tensor import GpuTensor

c_u32 = ctypes.c_uint32


def _parse_routing_mode(attrs: dict) -> int:
    raw = str(attrs.get("routing") or attrs.get("routing_mode") or "topk_over_softmax").lower()
    if raw == "sigmoid":
        return 2
    if raw == "softmax_over_topk":
        return 1
    return 0


def _parse_aux_mode(attrs: dict) -> str:
    raw = str(attrs.get("aux_mode") or "micro").lower()
    if raw in ("seq", "sequence"):
        return "seq"
    if raw in ("global", "global_batch"):
        return "global"
    return "micro"


def _pad_to(val: int, align: int) -> int:
    return ((val + align - 1) // align) * align


def _normalize_precision(raw: object) -> str:
    s = str(raw or "nvfp4_dense").lower()
    if s in ("nvfp4", "nvfp4_dense", "dense", "bf16", "default"):
        return "nvfp4_dense"
    if s in ("nvfp4_sparse_act", "sparse_act"):
        return "nvfp4_sparse_act"
    if s in ("nvfp4_sparse_48", "nvfp4_sparse", "sparse_48", "sparse"):
        return "nvfp4_sparse_48"
    return "nvfp4_dense"


def _mode_flags(precision: str) -> tuple[bool, bool, bool, bool, bool]:
    """Returns (x_sp, a_sp, do_sp, dh_sp, a_col_sp)."""
    if precision == "nvfp4_sparse_48":
        return (True, True, True, True, True)
    if precision == "nvfp4_sparse_act":
        return (False, True, False, False, True)
    return (False, False, False, False, False)


def _moe_dims(T: int, D: int, H_e: int, E: int, K: int, precision: str) -> dict[str, int]:
    x_sp, a_sp, do_sp, dh_sp, a_col_sp = _mode_flags(precision)
    h_align = 256 if (x_sp or do_sp) else 128
    i_align = 256 if (a_sp or dh_sp) else 128
    H_pad = _pad_to(D, h_align)
    I_pad = _pad_to(H_e, i_align)
    N1_pad = 2 * I_pad
    TK = T * K
    max_m_tiles = max(1, (TK // 128) + E)
    max_k256_tiles = max(1, (TK // 256) + E)
    return {
        "T": T, "D": D, "H_e": H_e, "E": E, "K": K, "TK": TK,
        "H_pad": H_pad, "I_pad": I_pad, "N1_pad": N1_pad,
        "max_m_tiles": max_m_tiles, "max_k256_tiles": max_k256_tiles,
        "x_sp": int(x_sp), "a_sp": int(a_sp), "do_sp": int(do_sp),
        "dh_sp": int(dh_sp), "a_col_sp": int(a_col_sp),
    }


def _choose_redg_swz_n(T: int, H_pad: int) -> int:
    num_n_tiles = max(1, H_pad // 128)
    cap = 4 if T >= 8192 else 8
    l2_fit = (12 * 1024 * 1024) // max(T * 256, 1)
    return max(1, min(num_n_tiles, min(cap, max(2, l2_fit))))


def _smem_bytes_std(is_sparse: bool) -> int:
    # Matches MoeSmemLayout<IS_SPARSE, IS_SPARSE ? 3 : 4, false>::TOTAL_BYTES
    return 95232 if is_sparse else 82944


def _smem_bytes_bwd_dh(do_sparse: bool) -> int:
    # Matches MoeSmemLayout<DO_SP, DO_SP ? 2 : 3, true>::TOTAL_BYTES
    return 93184 if do_sparse else 91136


@dataclass
class MoeWeightsFP4:
    """Pre-quantized NVFP4 dual weight bundle (reusable across microbatches for Cached-FP4W)."""
    E: int
    D: int
    H_e: int
    H_pad: int
    I_pad: int
    N1_pad: int
    precision: str
    has_col: bool
    scales: GpuTensor
    w1_row_fp4: GpuTensor
    w1_row_sfb: GpuTensor
    w2_row_fp4: GpuTensor
    w2_row_sfb: GpuTensor
    w1_col_fp4: GpuTensor | None = None
    w1_col_sfb: GpuTensor | None = None
    w2_col_fp4: GpuTensor | None = None
    w2_col_sfb: GpuTensor | None = None
    version: tuple[int, int, int] = (-1, -1, -1)

    @property
    def nbytes(self) -> int:
        tot = 0
        for t in (
            self.scales,
            self.w1_row_fp4, self.w1_row_sfb, self.w2_row_fp4, self.w2_row_sfb,
            self.w1_col_fp4, self.w1_col_sfb, self.w2_col_fp4, self.w2_col_sfb,
        ):
            if t is not None and t.ptr:
                tot += t.nbytes
        return tot

    def free(self) -> None:
        for attr in (
            "scales",
            "w1_row_fp4", "w1_row_sfb", "w2_row_fp4", "w2_row_sfb",
            "w1_col_fp4", "w1_col_sfb", "w2_col_fp4", "w2_col_sfb",
        ):
            t = getattr(self, attr)
            if t is not None:
                t.free()
                setattr(self, attr, None)
        self.version = (-1, -1, -1)


def estimate_moe_weight_bundle_bytes(
    E: int, D: int, H_e: int, precision: str = "nvfp4_dense", need_col: bool = True
) -> int:
    precision = _normalize_precision(precision)
    d = _moe_dims(1, D, H_e, E, 1, precision)
    H_pad, I_pad, N1_pad = d["H_pad"], d["I_pad"], d["N1_pad"]
    x_sp, a_sp, do_sp, dh_sp = bool(d["x_sp"]), bool(d["a_sp"]), bool(d["do_sp"]), bool(d["dh_sp"])
    tot = 64
    tot += E * N1_pad * (H_pad // 2)
    tot += E * (N1_pad // 128) * (H_pad // (256 if x_sp else 128)) * 128 * 8
    tot += E * H_pad * (I_pad // 2)
    tot += E * (H_pad // 128) * (I_pad // (256 if a_sp else 128)) * 128 * 8
    if need_col:
        tot += E * H_pad * (N1_pad // 2)
        tot += E * (H_pad // 128) * (N1_pad // (256 if dh_sp else 128)) * 128 * 8
        tot += E * I_pad * (H_pad // 2)
        tot += E * (I_pad // 128) * (H_pad // (256 if do_sp else 128)) * 128 * 8
    return tot


def alloc_moe_weight_bundle(
    E: int, D: int, H_e: int, precision: str = "nvfp4_dense", need_col: bool = True
) -> MoeWeightsFP4:
    """Allocate GPU buffers for a pre-quantized NVFP4 MoE weight bundle."""
    precision = _normalize_precision(precision)
    d = _moe_dims(1, D, H_e, E, 1, precision)
    H_pad, I_pad, N1_pad = d["H_pad"], d["I_pad"], d["N1_pad"]
    x_sp, a_sp, do_sp, dh_sp = bool(d["x_sp"]), bool(d["a_sp"]), bool(d["do_sp"]), bool(d["dh_sp"])

    w1_row_fp4 = GpuTensor.alloc((E * N1_pad, H_pad // 2), "u8", name="moe_w1_row_fp4")
    w1_row_sfb = GpuTensor.alloc((E * (N1_pad // 128) * (H_pad // (256 if x_sp else 128)), 128, 8), "u8", name="moe_w1_row_sfb")
    w2_row_fp4 = GpuTensor.alloc((E * H_pad, I_pad // 2), "u8", name="moe_w2_row_fp4")
    w2_row_sfb = GpuTensor.alloc((E * (H_pad // 128) * (I_pad // (256 if a_sp else 128)), 128, 8), "u8", name="moe_w2_row_sfb")

    w1_col_fp4 = GpuTensor.alloc((E * H_pad, N1_pad // 2), "u8", name="moe_w1_col_fp4") if need_col else None
    w1_col_sfb = (
        GpuTensor.alloc((E * (H_pad // 128) * (N1_pad // (256 if dh_sp else 128)), 128, 8), "u8", name="moe_w1_col_sfb")
        if need_col else None
    )
    w2_col_fp4 = GpuTensor.alloc((E * I_pad, H_pad // 2), "u8", name="moe_w2_col_fp4") if need_col else None
    w2_col_sfb = (
        GpuTensor.alloc((E * (I_pad // 128) * (H_pad // (256 if do_sp else 128)), 128, 8), "u8", name="moe_w2_col_sfb")
        if need_col else None
    )
    scales = GpuTensor.alloc((16,), "f32", name="moe_w_scales", zero=True)
    return MoeWeightsFP4(
        E=E, D=D, H_e=H_e, H_pad=H_pad, I_pad=I_pad, N1_pad=N1_pad,
        precision=precision, has_col=need_col, scales=scales,
        w1_row_fp4=w1_row_fp4, w1_row_sfb=w1_row_sfb,
        w2_row_fp4=w2_row_fp4, w2_row_sfb=w2_row_sfb,
        w1_col_fp4=w1_col_fp4, w1_col_sfb=w1_col_sfb,
        w2_col_fp4=w2_col_fp4, w2_col_sfb=w2_col_sfb,
    )


def quantize_moe_weights_into(
    ctx: ExecContext,
    w_gate: GpuTensor,
    w_up: GpuTensor,
    w_down: GpuTensor,
    scales: GpuTensor,
    w1_row_fp4: GpuTensor,
    w1_row_sfb: GpuTensor,
    w2_row_fp4: GpuTensor,
    w2_row_sfb: GpuTensor,
    w1_col_fp4: GpuTensor | None,
    w1_col_sfb: GpuTensor | None,
    w2_col_fp4: GpuTensor | None,
    w2_col_sfb: GpuTensor | None,
    E: int,
    D: int,
    H_e: int,
    H_pad: int,
    I_pad: int,
    N1_pad: int,
    precision: str,
    emit_col: bool,
    stream: ctypes.c_void_p,
) -> None:
    """Single-pass dual BF16 -> NVFP4 weight quantizer (zero CPU sync, fuses w_gate+w_up interleave)."""
    drv = ctx.drv
    x_sp, a_sp, do_sp, _, _ = _mode_flags(precision)

    # 1. On-GPU amax/outer scales for W1 & W2 -> scales[0..5]
    fn_sw = ctx.get_csrc_fn("moe/quant/quant_flat.cu", "mt_moe_compute_scales_w")
    drv.launch(
        fn_sw, (1, 1, 1), (256, 1, 1),
        [
            c_ptr(w_gate.ptr), c_ptr(w_up.ptr), c_ptr(w_down.ptr), c_ptr(scales.ptr),
            c_i64(E * H_e * D), c_i64(E * D * H_e),
        ],
        stream,
    )

    # 2. Dual-quant W1 (fuses w_gate + w_up -> interleaved [g, u] + zero-padding)
    fn_w1_name = "mt_moe_dual_quant_w1_d32" if x_sp else "mt_moe_dual_quant_w1_d16"
    fn_w1 = ctx.get_csrc_fn("moe/quant/quant_dual.cu", fn_w1_name)
    num_nt1 = N1_pad // 128
    num_kt1 = H_pad // 128
    drv.launch(
        fn_w1, (num_nt1 * num_kt1, E, 1), (256, 1, 1),
        [
            c_ptr(w_gate.ptr), c_ptr(w_up.ptr),
            c_ptr(w1_row_fp4.ptr), c_ptr(w1_row_sfb.ptr),
            c_ptr(w1_col_fp4.ptr if (emit_col and w1_col_fp4 is not None) else 0),
            c_ptr(w1_col_sfb.ptr if (emit_col and w1_col_sfb is not None) else 0),
            c_ptr(scales.ptr), c_i32(2),  # inv_sW1
            c_i32(E), c_i32(H_e), c_i32(D), c_i32(N1_pad), c_i32(H_pad), c_i32(1 if emit_col else 0),
        ],
        stream,
    )

    # 3. Dual-quant W2 (fuses zero-padding)
    if a_sp and do_sp:
        fn_w2_name = "mt_moe_dual_quant_w2_d32_32"
    elif a_sp and not do_sp:
        fn_w2_name = "mt_moe_dual_quant_w2_d32_16"
    else:
        fn_w2_name = "mt_moe_dual_quant_w2_d16_16"
    fn_w2 = ctx.get_csrc_fn("moe/quant/quant_dual.cu", fn_w2_name)
    num_nt2 = H_pad // 128
    num_kt2 = I_pad // 128
    drv.launch(
        fn_w2, (num_nt2 * num_kt2, E, 1), (256, 1, 1),
        [
            c_ptr(w_down.ptr),
            c_ptr(w2_row_fp4.ptr), c_ptr(w2_row_sfb.ptr),
            c_ptr(w2_col_fp4.ptr if (emit_col and w2_col_fp4 is not None) else 0),
            c_ptr(w2_col_sfb.ptr if (emit_col and w2_col_sfb is not None) else 0),
            c_ptr(scales.ptr), c_i32(5),  # inv_sW2
            c_i32(E), c_i32(D), c_i32(H_e), c_i32(H_pad), c_i32(I_pad), c_i32(1 if emit_col else 0),
        ],
        stream,
    )


def prequantize_moe_weights(
    ctx: ExecContext,
    w_gate: GpuTensor,
    w_up: GpuTensor,
    w_down: GpuTensor,
    precision: str = "nvfp4_dense",
    need_col: bool = True,
    stream: ctypes.c_void_p | None = None,
) -> MoeWeightsFP4:
    """Pre-quantize BF16 expert weights (w_gate, w_up, w_down) into a reusable NVFP4 bundle."""
    E, H_e, D = w_gate.shape
    bundle = alloc_moe_weight_bundle(E, D, H_e, precision=precision, need_col=need_col)
    st = stream if stream is not None else ctx.streams[None]
    quantize_moe_weights_into(
        ctx, w_gate, w_up, w_down, bundle.scales,
        bundle.w1_row_fp4, bundle.w1_row_sfb, bundle.w2_row_fp4, bundle.w2_row_sfb,
        bundle.w1_col_fp4, bundle.w1_col_sfb, bundle.w2_col_fp4, bundle.w2_col_sfb,
        E, D, H_e, bundle.H_pad, bundle.I_pad, bundle.N1_pad, bundle.precision, need_col, st,
    )
    bundle.version = (w_gate._version, w_up._version, w_down._version)
    return bundle


_MAX_MOE_CACHE_BYTES = 48 * 1024 * 1024 * 1024  # 48 GB cap (zero net delta vs per-node scratch/aux)


def collect_moe_weight_cache_specs(
    graph: object, *, max_bytes: int = _MAX_MOE_CACHE_BYTES
) -> dict[tuple[str, str, str, str], dict]:
    """Scan IRGraph for persistent BF16 MoE expert weights and mark eligible nodes for Cached-FP4W."""
    from modeltape.ir.ops import OpKind
    from modeltape.ops._ctx import extract_kw_tensors

    val_to_param = {v.id: pname for pname, v in graph.param_values.items()}  # type: ignore[attr-defined]
    raw_specs: dict[tuple[str, str, str, str], dict] = {}

    for nd in graph.nodes:  # type: ignore[attr-defined]
        if nd.attrs.get("prequant_weights") is not None:
            continue
        if nd.op == OpKind.MOE:
            pos_vals, _ = extract_kw_tensors(nd, list(nd.inputs))
            if len(pos_vals) < 5:
                continue
            wg_v, wu_v, wd_v = pos_vals[2], pos_vals[3], pos_vals[4]
            pn_g, pn_u, pn_d = val_to_param.get(wg_v.id), val_to_param.get(wu_v.id), val_to_param.get(wd_v.id)
            if pn_g is None or pn_u is None or pn_d is None:
                continue
            if wg_v.dtype != "bf16" or wu_v.dtype != "bf16" or wd_v.dtype != "bf16":
                continue
            prec = _normalize_precision(nd.attrs.get("precision", "nvfp4_dense"))
            key = (pn_g, pn_u, pn_d, prec)
            sp = raw_specs.setdefault(
                key,
                {
                    "E": int(wg_v.shape[0]),
                    "H_e": int(wg_v.shape[1]),
                    "D": int(wg_v.shape[2]),
                    "precision": prec,
                    "need_col": False,
                    "fwd_nodes": [],
                    "bwd_nodes": [],
                },
            )
            sp["fwd_nodes"].append(nd)
        elif nd.op == OpKind.BWD_MOE:
            n_dy = int(nd.attrs["n_out_grads"])
            n_in = int(nd.attrs["n_fwd_ins"])
            pos_vals, _ = extract_kw_tensors(nd, list(nd.inputs[n_dy : n_dy + n_in]))
            if len(pos_vals) < 5:
                continue
            wg_v, wu_v, wd_v = pos_vals[2], pos_vals[3], pos_vals[4]
            pn_g, pn_u, pn_d = val_to_param.get(wg_v.id), val_to_param.get(wu_v.id), val_to_param.get(wd_v.id)
            if pn_g is None or pn_u is None or pn_d is None:
                continue
            if wg_v.dtype != "bf16" or wu_v.dtype != "bf16" or wd_v.dtype != "bf16":
                continue
            prec = _normalize_precision(nd.attrs.get("precision", "nvfp4_dense"))
            key = (pn_g, pn_u, pn_d, prec)
            sp = raw_specs.setdefault(
                key,
                {
                    "E": int(wg_v.shape[0]),
                    "H_e": int(wg_v.shape[1]),
                    "D": int(wg_v.shape[2]),
                    "precision": prec,
                    "need_col": True,
                    "fwd_nodes": [],
                    "bwd_nodes": [],
                },
            )
            sp["need_col"] = True
            sp["bwd_nodes"].append(nd)

    accepted: dict[tuple[str, str, str, str], dict] = {}
    cur_bytes = 0
    for key, sp in raw_specs.items():
        if not sp["fwd_nodes"]:
            continue
        est = estimate_moe_weight_bundle_bytes(
            sp["E"], sp["D"], sp["H_e"], sp["precision"], bool(sp["need_col"])
        )
        if cur_bytes + est > max_bytes:
            continue
        cur_bytes += est
        accepted[key] = sp
        for nd in sp["fwd_nodes"]:
            nd.attrs["_use_moe_wcache"] = True
        for nd in sp["bwd_nodes"]:
            nd.attrs["_use_moe_wcache"] = True
    return accepted


def ensure_moe_weight_caches(
    specs: dict[tuple[str, str, str, str], dict],
    cache_map: dict[tuple[str, str, str, str], MoeWeightsFP4],
    params: dict[str, GpuTensor],
    ctx: ExecContext,
    stream: ctypes.c_void_p,
) -> bool:
    """Lazily allocate & refresh Cached-FP4W MoeWeightsFP4 bundles keyed by (wg, wu, wd) versions."""
    if not specs:
        return False
    allocated_new = False
    for key, sp in specs.items():
        pn_g, pn_u, pn_d, prec = key
        wg, wu, wd = params.get(pn_g), params.get(pn_u), params.get(pn_d)
        if wg is None or wu is None or wd is None:
            continue
        if not (wg.ptr and wu.ptr and wd.ptr):
            continue
        if wg.dtype != "bf16" or wu.dtype != "bf16" or wd.dtype != "bf16":
            continue
        if wg.nvme_path is not None or wu.nvme_path is not None or wd.nvme_path is not None:
            continue
        bundle = cache_map.get(key)
        if bundle is None:
            bundle = alloc_moe_weight_bundle(
                sp["E"], sp["D"], sp["H_e"], precision=prec, need_col=bool(sp["need_col"])
            )
            cache_map[key] = bundle
            for nd in sp["fwd_nodes"]:
                nd.attrs["prequant_weights"] = bundle
            for nd in sp["bwd_nodes"]:
                nd.attrs["prequant_weights"] = bundle
            allocated_new = True
        cur_ver = (wg._version, wu._version, wd._version)
        if bundle.version != cur_ver:
            quantize_moe_weights_into(
                ctx, wg, wu, wd, bundle.scales,
                bundle.w1_row_fp4, bundle.w1_row_sfb, bundle.w2_row_fp4, bundle.w2_row_sfb,
                bundle.w1_col_fp4, bundle.w1_col_sfb, bundle.w2_col_fp4, bundle.w2_col_sfb,
                bundle.E, bundle.D, bundle.H_e, bundle.H_pad, bundle.I_pad, bundle.N1_pad,
                bundle.precision, bundle.has_col, stream,
            )
            bundle.version = cur_ver
    return allocated_new
