"""L2 token-chunking constants, region metadata, node eligibility checks, and qcache event extraction."""

from __future__ import annotations

from dataclasses import dataclass

from modeltape.ir.graph import Node, Value
from modeltape.ir.ops import ELEMWISE_POINTWISE_OPS, VIEW_OPS, OpKind

# GB10 hardware L2 constants (verified on Spark 1: 24 MB L2 total, 18 MB max persisting)
L2_TOTAL_CHUNK_BUDGET_BYTES = (13 * 1024 + 512) * 1024  # Total touched chunk footprint <= 13.5 MiB inside 24 MiB GB10 L2
L2_REGION_WEIGHT_CAP_BYTES = 16 * 1024 * 1024   # Max total region weights eligible for L2-resident chunking inside 24 MB L2
L2_PERSIST_WEIGHT_CAP_BYTES = 8 * 1024 * 1024   # Cap persisting L2 at <=8 MB (leaves >=16 MB normal L2 on GB10; 18 MB starves streaming BW 3.7x)
L2_DISCARD_MIN_BYTES = 1 * 1024 * 1024          # Emit global CCTL.E.RML2 discard for L2-resident dead buffers >= 1 MB
L2_DISCARD_MAX_BYTES = 12 * 1024 * 1024         # Cap global CCTL.E.RML2 at 12 MB (larger buffers already evicted from 24 MB L2)
CHUNK_DISCARD_MIN_BYTES = 128 * 1024            # Inside chunked regions, discard dead transients >= 128 KB

_GEMM_OPS = frozenset({OpKind.GEMM, OpKind.GEMM_HORIZ, OpKind.BWD_GEMM, OpKind.BWD_GEMM_HORIZ})

_TOKEN_INDEP_FWD_OPS: frozenset[OpKind] = (
    ELEMWISE_POINTWISE_OPS
    | VIEW_OPS
    | frozenset({
        OpKind.GEMM,
        OpKind.GEMM_HORIZ,
        OpKind.RMSNORM,
        OpKind.RES_RMSNORM,
        OpKind.LAYERNORM,
        OpKind.FUSED_ELEMWISE,
        OpKind.FUSED_GATED_ACT,
    })
) - frozenset({OpKind.DROPOUT})

_TOKEN_INDEP_BWD_OPS: frozenset[OpKind] = VIEW_OPS | frozenset({
    OpKind.BWD_GEMM,
    OpKind.BWD_GEMM_HORIZ,
    OpKind.BWD_RMSNORM,
    OpKind.BWD_RES_RMSNORM,
    OpKind.BWD_LAYERNORM,
    OpKind.FUSED_ELEMWISE_BWD,
    OpKind.BWD_FUSED_GATED_ACT,
    OpKind.BWD_ELEMENTWISE,
    OpKind.GRAD_ACCUM,
})

_UNSUPPORTED_CHUNK_GEMM_PRECS = frozenset({
    "nvfp4_adaptive",
    "nvfp4_adaptive_rr",
    "nvfp4_adaptive_mixed",
    "nvfp4_pca",
    "nvfp4_lowrank",
})


@dataclass(frozen=True)
class L2ChunkRegion:
    """One contiguous token-independent subgraph scheduled in L2-resident token slabs."""

    region_id: int
    start_idx: int
    end_idx: int
    is_backward: bool
    T: int
    T_chunk: int
    n_chunks: int
    internal_val_ids: frozenset[int]
    discard_after_node: dict[int, tuple[int, ...]]
    pinned_weight_ids: tuple[int, ...]
    full_transient_bytes: int
    peak_chunk_bytes: int
    est_dram_saved_bytes: int
    est_weight_extra_bytes: int


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def _is_non_token_tensor(v: Value, T: int, param_ids: set[int]) -> bool:
    """Return True if `v` is a parameter, scalar, or 1D broadcast vector (not sliced along T)."""
    if v.id in param_ids or v.is_param:
        return True
    if len(v.shape) <= 1:
        return True
    return False


def _node_token_dim(nd: Node, param_ids: set[int]) -> int | None:
    """Infer the leading token dimension T of a potentially chunkable node, or None."""
    op = nd.op
    if nd.is_backward:
        if op not in _TOKEN_INDEP_BWD_OPS:
            return None
        if not nd.inputs:
            return None
        if op == OpKind.BWD_GEMM:
            n_dy = int(nd.attrs.get("n_out_grads", 1))
            if len(nd.inputs) < n_dy + 2:
                return None
            x = nd.inputs[n_dy]
            return int(x.shape[0]) if (len(x.shape) >= 2) else None
        if op == OpKind.BWD_GEMM_HORIZ:
            x = nd.inputs[0]
            return int(x.shape[0]) if (len(x.shape) >= 2) else None
        dy0 = nd.inputs[0]
        return int(dy0.shape[0]) if (len(dy0.shape) >= 2) else None

    if op not in _TOKEN_INDEP_FWD_OPS:
        return None
    if not nd.outputs:
        return None
    o0 = nd.outputs[0]
    if len(o0.shape) >= 2 and not _is_non_token_tensor(o0, int(o0.shape[0]), param_ids):
        return int(o0.shape[0])
    return None


def _is_gemm_chunkable(nd: Node, T: int, param_ids: set[int]) -> bool | None:
    """Validate chunkability for GEMM/GEMM_HORIZ/BWD_GEMM/BWD_GEMM_HORIZ, or None for non-GEMM ops."""
    op = nd.op
    if op in (OpKind.GEMM, OpKind.BWD_GEMM):
        if str(nd.attrs.get("epilogue", "") or "").strip():
            return False
        prec = str(nd.attrs.get("precision", "auto")).lower()
        if prec in _UNSUPPORTED_CHUNK_GEMM_PRECS:
            return False
        if op == OpKind.GEMM:
            if len(nd.inputs) < 2:
                return False
            x, w = nd.inputs[0], nd.inputs[1]
            if len(x.shape) < 2 or int(x.shape[0]) != T:
                return False
            if len(w.shape) != 2 or not (w.id in param_ids or w.is_param):
                return False
            for extra in nd.inputs[2:]:
                if len(extra.shape) >= 2 and int(extra.shape[0]) == T:
                    continue
                if _is_non_token_tensor(extra, T, param_ids):
                    continue
                return False
            return None  # Continue to general output check
        n_dy = int(nd.attrs.get("n_out_grads", 1))
        if n_dy != 1 or len(nd.inputs) < 3:
            return False
        dy, x, w = nd.inputs[0], nd.inputs[1], nd.inputs[2]
        if len(dy.shape) < 2 or int(dy.shape[0]) != T:
            return False
        if len(x.shape) < 2 or int(x.shape[0]) != T:
            return False
        if len(w.shape) != 2 or not (w.id in param_ids or w.is_param):
            return False
        diff_indices = [int(k) for k in nd.attrs.get("diff_indices", ())]
        for oi, ov in enumerate(nd.outputs):
            if oi >= len(diff_indices):
                return False
            di = diff_indices[oi]
            if di == 0:
                if len(ov.shape) < 2 or int(ov.shape[0]) != T:
                    return False
            elif di == 1:
                if len(ov.shape) != 2:
                    return False
            else:
                return False
        return True

    if op == OpKind.GEMM_HORIZ:
        if len(nd.inputs) < 3 or len(nd.inputs[0].shape) < 2 or int(nd.inputs[0].shape[0]) != T:
            return False
        if any(len(w.shape) != 2 or not (w.id in param_ids or w.is_param) for w in nd.inputs[1:]):
            return False
        if any(len(o.shape) < 2 or int(o.shape[0]) != T for o in nd.outputs):
            return False
        return True

    if op == OpKind.BWD_GEMM_HORIZ:
        G = int(nd.attrs.get("_horiz_g", 0))
        if G < 2 or len(nd.inputs) < 1 + 2 * G:
            return False
        x = nd.inputs[0]
        if len(x.shape) < 2 or int(x.shape[0]) != T:
            return False
        for dy in nd.inputs[1 : 1 + G]:
            if len(dy.shape) < 2 or int(dy.shape[0]) != T:
                return False
        for w in nd.inputs[1 + G : 1 + 2 * G]:
            if len(w.shape) != 2 or not (w.id in param_ids or w.is_param):
                return False
        if len(nd.outputs) < 1 + G or len(nd.outputs[0].shape) < 2 or int(nd.outputs[0].shape[0]) != T:
            return False
        return True

    return None


def _is_node_chunkable(
    nd: Node,
    T: int,
    param_ids: set[int],
    param_grad_ids: set[int],
    waited_ids: set[int],
) -> bool:
    """Strict safety check that `nd` executes identically on contiguous token slices `[c0:c1]`."""
    if T < 512:
        return False
    if nd.wait_nodes or nd.id in waited_ids:
        return False
    op = nd.op

    # Exclude cross-fwd/bwd transposed aux, dual-dy bwd sinks, and s2f6 checkpoint nodes
    # (already 0-BF16 DRAM fused across fwd/bwd). Pure forward-only UE8M0 QuantSinks
    # (`_fused_norm_gemm_q` mode in {2,5}, `_fused_ew_fwd_q` emit_dwx=False) and `_fused_gemm_epilogue`
    # compose cleanly with L2 token chunking!
    for bad_attr in (
        "_dw_x_aux_id",
        "_fused_norm_dual_gemm_q",
        "_fused_fwd_dual_gemm_q",
        "_fused_horiz_gated",
        "_elided_by_gemm_horiz_gated",
        "_s2f6_ckpt_aux_id",
        "_fused_fwd_gemm_q",
        "_fused_bwd_res_rmsnorm_dy",
        "_fused_bwd_dy_quant",
        "_fused_bwd_rope_dy",
        "_fused_ew_bwd_dy",
    ):
        if bad_attr in nd.attrs:
            return False
    if "_fused_norm_gemm_q" in nd.attrs:
        if int(nd.attrs["_fused_norm_gemm_q"][1]) not in (2, 5):
            return False
    if "_fused_ew_fwd_q" in nd.attrs:
        ewq = nd.attrs["_fused_ew_fwd_q"]
        if int(ewq[1]) not in (2, 5) or bool(ewq[6]):
            return False

    if op in (OpKind.FUSED_ELEMWISE, OpKind.FUSED_ELEMWISE_BWD) and nd.attrs.get("has_dropout"):
        return False
    if op == OpKind.BWD_ELEMENTWISE and str(nd.attrs.get("fwd_op", "")) == "DROPOUT":
        return False

    if op in (OpKind.RMSNORM, OpKind.RES_RMSNORM, OpKind.FUSED_GATED_ACT):
        if str(nd.attrs.get("out_quant", "bf16") or "bf16").lower() != "bf16":
            return False
        if str(nd.attrs.get("ckpt_dtype", "bf16") or "bf16").lower() != "bf16":
            return False
    if op == OpKind.BWD_FUSED_GATED_ACT:
        if str(nd.attrs.get("ckpt_dtype", "bf16") or "bf16").lower() != "bf16":
            return False

    gemm_ok = _is_gemm_chunkable(nd, T, param_ids)
    if gemm_ok is not None:
        return gemm_ok

    if op in VIEW_OPS:
        if not nd.inputs or not nd.outputs:
            return False
        iv, ov = nd.inputs[0], nd.outputs[0]
        return len(iv.shape) >= 2 and len(ov.shape) >= 2 and int(iv.shape[0]) == T and int(ov.shape[0]) == T

    if op == OpKind.GRAD_ACCUM:
        if len(nd.inputs) != 2 or len(nd.outputs) != 1:
            return False
        a, b, o = nd.inputs[0], nd.inputs[1], nd.outputs[0]
        return (
            len(o.shape) >= 2
            and int(o.shape[0]) == T
            and a.shape == o.shape
            and b.shape == o.shape
            and o.id not in param_grad_ids
        )

    # General elementwise / norm forward & backward ops:
    # Every input must either be sliced along axis 0 == T, OR be a param/scalar/1D-[D] broadcast.
    # Every output must either have axis 0 == T, OR be a 1D-[D] weight/bias grad (for supported bwd ops).
    allow_1d_grad_out = op in (
        OpKind.BWD_RMSNORM,
        OpKind.BWD_RES_RMSNORM,
        OpKind.BWD_LAYERNORM,
        OpKind.FUSED_ELEMWISE_BWD,
    )
    for iv in nd.inputs:
        if len(iv.shape) >= 2 and int(iv.shape[0]) == T:
            continue
        if _is_non_token_tensor(iv, T, param_ids):
            continue
        return False
    for ov in nd.outputs:
        if len(ov.shape) >= 2 and int(ov.shape[0]) == T:
            continue
        if allow_1d_grad_out and len(ov.shape) == 1 and int(ov.shape[0]) != T:
            continue
        return False
    return True


def _qcache_events_of(nd: Node) -> list[tuple[tuple[str, int], bool]]:
    """Return [((kind, slot_id), is_producer), ...] for all qcache slots touched by `nd`."""
    ev: list[tuple[tuple[str, int], bool]] = []
    # Forward X / QuantSink slots ("f")
    fc = nd.attrs.get("_fwd_x_qcache")
    if fc is not None:
        ev.append((("f", int(fc[1])), fc[0] == "put"))
    for k_attr, idx_slot in (
        ("_fused_norm_gemm_q", 0),
        ("_fused_norm_dual_gemm_q", 0),
        ("_fused_ew_fwd_q", 0),
        ("_fused_fwd_gemm_q", 0),
        ("_fused_fwd_dual_gemm_q", 0),
        ("_fused_attn_o_q", 0),
        ("_fused_horiz_gated", 2),
    ):
        v = nd.attrs.get(k_attr)
        if v is not None:
            ev.append((("f", int(v[idx_slot])), True))
    # Backward dW X slots ("b")
    bc = nd.attrs.get("_dw_x_qcache")
    if bc is not None:
        ev.append((("b", int(bc[1])), bc[0] == "put"))
    # Backward dual-dy slots ("d")
    fga = nd.attrs.get("_fused_bwd_dy_quant")
    if fga is not None:
        ev.append((("d", int(fga[0])), True))
        ev.append((("d", int(fga[1])), True))
    frn = nd.attrs.get("_fused_bwd_res_rmsnorm_dy")
    if frn is not None:
        ev.append((("d", int(frn[0])), True))
    fro = nd.attrs.get("_fused_bwd_rope_dy")
    if fro is not None:
        ev.append((("d", int(fro[0][0])), True))
        ev.append((("d", int(fro[1][0])), True))
    few = nd.attrs.get("_fused_ew_bwd_dy")
    if few is not None:
        for s_item in few:
            ev.append((("d", int(s_item[2])), True))
    dc = nd.attrs.get("_dy_dual_qcache")
    if dc is not None:
        ev.append((("d", int(dc)), False))
    dsm = nd.attrs.get("_dy_dual_qcache_slots")
    if dsm:
        for sid in dsm.values():
            ev.append((("d", int(sid)), False))
    return ev
