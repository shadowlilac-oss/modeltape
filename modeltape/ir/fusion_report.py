"""Compiler fusion, precision, and GB10 L2-residency diagnostic report (`model.fusion_report()`).

Explicitly audits the post-pass `IRGraph` so silent fallback cliffs (unexpected BF16 fallbacks,
unfused adjacent elementwise chains, missed QuantSinks / GEMM epilogues, or >20 MB unchunked DRAM
transients) are surfaced loudly rather than quietly degrading GB10 MFU.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from modeltape.ir.graph import IRGraph, Node, nbytes, numel
from modeltape.ir.ops import ELEMWISE_POINTWISE_OPS, VIEW_OPS, OpKind
from modeltape.ir.passes.quant_share import _resolve_gemm_prec

_GB10_L2_CLIFF_BYTES = 20 * 1024 * 1024
_NATIVE_ATTN_BF16_DHS = frozenset({64, 128, 192, 256, 512})
_NATIVE_ATTN_NVFP4_DHS = frozenset({64, 128, 192, 256, 512})


@dataclass(frozen=True)
class FusionCliff:
    """One detected fusion, precision, or L2-residency cliff in a compiled IRGraph."""

    severity: str  # "error" | "warning" | "info"
    code: str
    node_id: int
    op_name: str
    message: str
    bytes_impact: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "severity": self.severity,
            "code": self.code,
            "node_id": self.node_id,
            "op_name": self.op_name,
            "message": self.message,
            "bytes_impact": self.bytes_impact,
        }


@dataclass
class FusionReport:
    """Summary of compiler fusions, active precisions, L2-residency regions, and detected cliffs."""

    model_name: str
    total_nodes: int
    fused_counts: dict[str, int] = field(default_factory=dict)
    precision_breakdown: dict[str, int] = field(default_factory=dict)
    cliffs: list[FusionCliff] = field(default_factory=list)

    @property
    def error_cliffs(self) -> list[FusionCliff]:
        return [c for c in self.cliffs if c.severity == "error"]

    @property
    def warning_cliffs(self) -> list[FusionCliff]:
        return [c for c in self.cliffs if c.severity == "warning"]

    @property
    def has_cliffs(self) -> bool:
        return bool(self.error_cliffs or self.warning_cliffs)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "total_nodes": self.total_nodes,
            "fused_counts": dict(self.fused_counts),
            "precision_breakdown": dict(self.precision_breakdown),
            "cliffs": [c.to_dict() for c in self.cliffs],
            "num_errors": len(self.error_cliffs),
            "num_warnings": len(self.warning_cliffs),
        }

    def summary(self) -> str:
        fc = self.fused_counts
        prec_s = ", ".join(f"{k}={v}" for k, v in sorted(self.precision_breakdown.items())) or "none"
        saved_mb = fc.get("est_l2_dram_saved_bytes", 0) / (1024 * 1024)
        lines = [
            f"FusionReport[{self.model_name}]: nodes={self.total_nodes} | precisions=[{prec_s}]",
            (
                "  fusions: "
                f"ew={fc.get('fused_elemwise', 0)}/{fc.get('fused_elemwise_bwd', 0)} "
                f"macro={fc.get('fused_macro', 0)} "
                f"horiz={fc.get('gemm_horiz', 0)}/{fc.get('bwd_gemm_horiz', 0)} "
                f"horiz_gated={fc.get('gemm_horiz_gated', 0)} "
                f"gemm_epi={fc.get('gemm_epilogue', 0)} res_add={fc.get('gemm_res_add', 0)} "
                f"qsink_fwd={fc.get('fwd_quant_sinks', 0)} qsink_bwd={fc.get('bwd_quant_sinks', 0)} "
                f"rope_pack={fc.get('rope_attn_pack', 0)} "
                f"x_qcache={fc.get('shared_x_qcache', 0)}"
            ),
            (
                "  l2_plan: "
                f"regions={fc.get('l2_chunk_regions', 0)} chunked_nodes={fc.get('l2_chunked_nodes', 0)} "
                f"discards={fc.get('l2_discard_events', 0)} pinned_w={fc.get('l2_pinned_weights', 0)} "
                f"est_dram_saved={saved_mb:.2f} MB"
            ),
        ]
        if not self.cliffs:
            lines.append("  cliffs: NONE (0 errors, 0 warnings)")
        else:
            lines.append(
                f"  cliffs: {len(self.error_cliffs)} error(s), {len(self.warning_cliffs)} warning(s)"
            )
            for c in self.cliffs[:24]:
                mb = f" [{c.bytes_impact / (1024 * 1024):.1f} MB]" if c.bytes_impact >= 1024 * 1024 else ""
                lines.append(f"    [{c.severity.upper()}] {c.code} node#{c.node_id} ({c.op_name}){mb}: {c.message}")
            if len(self.cliffs) > 24:
                lines.append(f"    ... +{len(self.cliffs) - 24} more")
        return "\n".join(lines)


def _node_resolved_prec(nd: Node) -> str | None:
    if nd.op == OpKind.GEMM and len(nd.inputs) >= 2:
        x, w = nd.inputs[0], nd.inputs[1]
        return _resolve_gemm_prec(nd, numel(x.shape[:-1]), w.shape[0], x.shape[-1])
    if nd.op == OpKind.BWD_GEMM:
        n_dy = int(nd.attrs.get("n_out_grads", 1))
        if len(nd.inputs) > n_dy + 1:
            x, w = nd.inputs[n_dy], nd.inputs[n_dy + 1]
            return _resolve_gemm_prec(nd, numel(x.shape[:-1]), x.shape[-1], w.shape[0])
    if nd.op == OpKind.GEMM_HORIZ:
        m = int(nd.attrs.get("_horiz_mode", 0))
        return {0: "nvfp4", 1: "nvfp4_sparse", 2: "mxfp8", 3: "mxfp8_sparse", 5: "nvfp4_e8", 6: "fp8"}.get(m, "nvfp4")
    if nd.op == OpKind.BWD_GEMM_HORIZ:
        m = int(nd.attrs.get("_horiz_dx_mode", 0))
        return {0: "nvfp4", 1: "nvfp4_sparse", 2: "mxfp8", 3: "mxfp8_sparse", 5: "nvfp4_e8", 6: "fp8"}.get(m, "nvfp4")
    if nd.op in (OpKind.ATTN, OpKind.BWD_ATTN):
        return str(nd.attrs.get("precision", "nvfp4")).lower()
    return None


def analyze_fusion(graph: IRGraph) -> FusionReport:
    """Audit compiled IRGraph for fusion coverage, L2-residency, and silent fallback cliffs."""
    nodes = graph.nodes
    cons = graph.value_consumers()
    protected_ids = (
        {v.id for v in graph.outputs}
        | {v.id for v in graph.param_grads.values()}
        | {v.id for v in graph.input_grads.values()}
    )

    fc: Counter[str] = Counter()
    precs: Counter[str] = Counter()
    cliffs: list[FusionCliff] = []

    regions = list(getattr(graph, "l2_regions", ()) or ())
    chunked_val_ids: set[int] = set()
    chunked_node_indices: set[int] = set()
    pinned_w_ids: set[int] = set()
    for reg in regions:
        chunked_val_ids.update(reg.internal_val_ids)
        for ni in range(reg.start_idx, reg.end_idx + 1):
            chunked_node_indices.add(ni)
        pinned_w_ids.update(reg.pinned_weight_ids)
        fc["l2_discard_events"] += sum(len(v) for v in reg.discard_after_node.values())
        fc["est_l2_dram_saved_bytes"] += int(reg.est_dram_saved_bytes)
    fc["l2_discard_events"] += sum(len(v) for v in (getattr(graph, "l2_discards", None) or {}).values())
    fc["l2_chunk_regions"] = len(regions)
    fc["l2_chunked_nodes"] = len(chunked_node_indices)
    fc["l2_pinned_weights"] = len(pinned_w_ids)

    macro_ops = frozenset({
        OpKind.RES_RMSNORM,
        OpKind.BWD_RES_RMSNORM,
        OpKind.FUSED_GATED_ACT,
        OpKind.BWD_FUSED_GATED_ACT,
        OpKind.QK_NORM_ROPE,
        OpKind.BWD_QK_NORM_ROPE,
    })

    for idx, nd in enumerate(nodes):
        attrs = nd.attrs
        rp = _node_resolved_prec(nd)
        if rp is not None:
            precs[rp] += 1

        if nd.op == OpKind.FUSED_ELEMWISE:
            fc["fused_elemwise"] += 1
        elif nd.op == OpKind.FUSED_ELEMWISE_BWD:
            fc["fused_elemwise_bwd"] += 1
        elif nd.op in macro_ops:
            fc["fused_macro"] += 1
        elif nd.op == OpKind.GEMM_HORIZ:
            fc["gemm_horiz"] += 1
        elif nd.op == OpKind.BWD_GEMM_HORIZ:
            fc["bwd_gemm_horiz"] += 1
        elif nd.op == OpKind.HIRE_CE:
            fc["hire_ce"] += 1
        elif nd.op == OpKind.BWD_HIRE_CE:
            fc["bwd_hire_ce"] += 1

        if "_fused_horiz_gated" in attrs:
            fc["gemm_horiz_gated"] += 1
        if "_fused_gemm_epilogue" in attrs:
            fc["gemm_epilogue"] += 1
        if "_fused_res_add_in_idx" in attrs:
            fc["gemm_res_add"] += 1
        if any(
            k in attrs
            for k in (
                "_fused_ew_fwd_q",
                "_fused_norm_gemm_q",
                "_fused_norm_dual_gemm_q",
                "_fused_fwd_gemm_q",
                "_fused_fwd_dual_gemm_q",
                "_fused_attn_o_q",
            )
        ):
            fc["fwd_quant_sinks"] += 1
        if any(
            k in attrs
            for k in (
                "_fused_ew_bwd_dy",
                "_fused_bwd_dy_quant",
                "_fused_bwd_res_rmsnorm_dy",
                "_fused_bwd_rope_dy",
            )
        ):
            fc["bwd_quant_sinks"] += 1
        if "_fwd_x_qcache" in attrs:
            fc["shared_x_qcache"] += 1
        if "_dw_x_qcache" in attrs or "_dw_x_aux_id" in attrs:
            fc["shared_dwx_qcache"] += 1
        if "_fused_attn_qk_pack" in attrs:
            fc["rope_attn_pack"] += 1
        if "_dx_accum_in_idx" in attrs:
            fc["bwd_dx_accum"] += 1
        if "_dw_accum_in_idx" in attrs or "_dw_accum_in_map" in attrs:
            fc["bwd_dw_accum"] += 1
        if "_embed_accum_in_idx" in attrs:
            fc["bwd_embed_accum"] += 1
        if "_l2_discard_after" in attrs:
            fc["l2_discard_events"] += len(attrs["_l2_discard_after"])

        # --- Cliff checks ---
        # 1. Silent BF16 fallback on GEMM / BWD_GEMM when low-precision was explicitly requested
        if nd.op in (OpKind.GEMM, OpKind.BWD_GEMM):
            req_p = str(attrs.get("precision", "auto")).lower()
            if req_p not in ("auto", "bf16", "f16", "f32") and rp == "bf16":
                cliffs.append(FusionCliff(
                    severity="error",
                    code="SILENT_BF16_FALLBACK",
                    node_id=nd.id,
                    op_name=nd.op.name,
                    message=f"Requested precision={req_p!r} silently fell back to bf16",
                ))

        # 2. Unsupported Attention head dim (would fail or fall off SM121 Flash kernel)
        if nd.op == OpKind.ATTN and len(nd.inputs) >= 3:
            q_v = nd.inputs[0]
            dh = int(q_v.shape[-1]) if len(q_v.shape) >= 2 else 0
            p_attn = str(attrs.get("precision", "nvfp4")).lower()
            max_dh = 128 if p_attn in ("mxfp8", "fp8", "qmma") else 512
            if dh <= 0 or dh > max_dh:
                cliffs.append(FusionCliff(
                    severity="error",
                    code="UNSUPPORTED_ATTENTION_DH",
                    node_id=nd.id,
                    op_name=nd.op.name,
                    message=f"Attention Dh={dh} (precision={p_attn}) exceeds native SM121 Flash limit <= {max_dh}",
                ))

        # 3. Unfused adjacent single-consumer pointwise chain (forward)
        if (not nd.is_backward) and nd.op in ELEMWISE_POINTWISE_OPS and len(nd.outputs) == 1:
            ov = nd.outputs[0]
            ob = nbytes(ov.shape, ov.dtype)
            c_list = cons.get(ov.id, ())
            if (
                ob >= 128 * 1024
                and ov.id not in protected_ids
                and ov.id not in chunked_val_ids
                and len(c_list) == 1
                and c_list[0].op in ELEMWISE_POINTWISE_OPS
                and c_list[0].stream == nd.stream
                and not c_list[0].is_backward
            ):
                cliffs.append(FusionCliff(
                    severity="warning",
                    code="UNFUSED_ELEMWISE_CHAIN",
                    node_id=nd.id,
                    op_name=nd.op.name,
                    message=f"Single-consumer pointwise output feeds {c_list[0].op.name} (node#{c_list[0].id}) unfused",
                    bytes_impact=ob,
                ))

        # 4. Missed direct QuantSink on zero-amax block-scaled edge (NVFP4-E8 / MXFP8) outside L2 chunking
        if (
            (not nd.is_backward)
            and nd.op in (OpKind.FUSED_ELEMWISE, OpKind.LAYERNORM, OpKind.RMSNORM, OpKind.RES_RMSNORM, OpKind.FUSED_GATED_ACT)
            and not any(
                k in attrs
                for k in (
                    "_fused_ew_fwd_q",
                    "_fused_norm_gemm_q",
                    "_fused_norm_dual_gemm_q",
                    "_fused_fwd_gemm_q",
                    "_fused_fwd_dual_gemm_q",
                    "_elided_by_gemm_horiz_gated",
                )
            )
            and not attrs.get("has_dropout")
        ):
            ov = nd.outputs[0]
            if len(ov.shape) >= 2 and ov.dtype == "bf16" and ov.id not in chunked_val_ids:
                M_o, K_o = numel(ov.shape[:-1]), int(ov.shape[-1])
                if M_o >= 128 and K_o >= 128 and (K_o % 16 == 0):
                    fwd_gs = [
                        c for c in cons.get(ov.id, ())
                        if c.op in (OpKind.GEMM, OpKind.GEMM_HORIZ)
                        and not c.is_backward
                        and c.inputs[0].id == ov.id
                        and c.stream == nd.stream
                    ]
                    if fwd_gs:
                        g_precs = {_node_resolved_prec(g) for g in fwd_gs}
                        if len(g_precs) == 1 and next(iter(g_precs)) in ("nvfp4_e8", "mxfp8"):
                            cliffs.append(FusionCliff(
                                severity="warning",
                                code="UNFUSED_QUANT_EDGE",
                                node_id=nd.id,
                                op_name=nd.op.name,
                                message=(
                                    f"Output [{M_o}, {K_o}] feeds {next(iter(g_precs))} GEMM(s) "
                                    f"without QuantSink or L2 token chunking"
                                ),
                                bytes_impact=nbytes(ov.shape, ov.dtype),
                            ))

        # 5. Missed RoPE -> NVFP4 Attention direct QK pack
        if (not nd.is_backward) and nd.op in (OpKind.ROPE, OpKind.QK_NORM_ROPE) and "_fused_attn_qk_pack" not in attrs:
            if len(nd.outputs) >= 2:
                q_c = cons.get(nd.outputs[0].id, ())
                k_c = cons.get(nd.outputs[1].id, ())
                attn_q = [c for c in q_c if c.op == OpKind.ATTN and str(c.attrs.get("precision", "nvfp4")).lower() == "nvfp4"]
                if len(attn_q) == 1 and attn_q[0] in k_c and int(nd.outputs[0].shape[-1]) in (64, 128):
                    cliffs.append(FusionCliff(
                        severity="warning",
                        code="UNFUSED_ROPE_ATTN",
                        node_id=nd.id,
                        op_name=nd.op.name,
                        message=f"RoPE outputs feed NVFP4 ATTN (node#{attn_q[0].id}) without fused QK pack",
                        bytes_impact=nbytes(nd.outputs[0].shape, nd.outputs[0].dtype),
                    ))

        # 6. Large (>20 MB) transient intermediate outside L2 token-chunked region
        if nd.op not in VIEW_OPS and not nd.is_backward:
            dead_outs = set(attrs.get("_dead_outputs") or ())
            for oi, ov in enumerate(nd.outputs):
                if oi in dead_outs or ov.id in protected_ids or ov.id in chunked_val_ids:
                    continue
                ob = nbytes(ov.shape, ov.dtype)
                if ob > _GB10_L2_CLIFF_BYTES:
                    c_list = cons.get(ov.id, ())
                    # Only flag pure transient intermediates (consumed only in forward, not saved for backward)
                    if c_list and all((not c.is_backward) for c in c_list):
                        cliffs.append(FusionCliff(
                            severity="info",
                            code="LARGE_DRAM_TRANSIENT",
                            node_id=nd.id,
                            op_name=nd.op.name,
                            message=(
                                f"Forward transient output[{oi}] shape={ov.shape} ({ov.dtype}) "
                                f"exceeds 20 MB GB10 L2 budget without chunking"
                            ),
                            bytes_impact=ob,
                        ))

    return FusionReport(
        model_name=graph.name,
        total_nodes=len(nodes),
        fused_counts=dict(fc),
        precision_breakdown=dict(precs),
        cliffs=cliffs,
    )
