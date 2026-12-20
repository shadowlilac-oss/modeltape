"""Top-level coordinator for the quant-sharing and QuantSink fusion pass."""

from __future__ import annotations

import sys

from modeltape.ir.graph import IRGraph
from modeltape.ir.passes.quant_share.attention_pack import (
    _plan_attn_o_proj_quant,
    _plan_qk_rope_attn_pack,
)
from modeltape.ir.passes.quant_share.bwd_share import (
    _plan_elemwise_bwd_quant,
    _plan_gated_act_bwd_quant,
    _plan_res_rmsnorm_bwd_quant,
    _plan_rope_bwd_quant,
)
from modeltape.ir.passes.quant_share.fwd_sink import (
    _plan_elemwise_fwd_quant,
    _plan_norm_fwd_quant,
)
from modeltape.ir.passes.quant_share.gemm_share import (
    _plan_gated_act_fwd_quant,
    _plan_gemm_horiz_gated,
    _plan_gemm_res_add_fusion,
    _plan_shared_bwd_dw_x,
    _plan_shared_fwd_x,
)


def plan_quant_sharing(graph: IRGraph) -> IRGraph:
    """Annotate SSA graph with zero-copy shared quant cache slots and gated-act <-> quant fusions."""
    if not graph.nodes:
        return graph

    # 0. Fuse GEMM -> RES_RMSNORM / ADD residual addition straight into GEMM epilogue (`gC = acc + gRes`)
    _plan_gemm_res_add_fusion(graph)

    nodes = graph.nodes
    if not nodes:
        return graph

    cons = graph.value_consumers()
    param_grad_ids = {v.id for v in graph.param_grads.values()}
    graph_out_ids = {v.id for v in graph.outputs}
    node_pos = {nd.id: idx for idx, nd in enumerate(nodes)}

    # 1. Shared Forward `X` quantization across sibling GEMMs (Q/K/V, gate/up, PaLM parallel blocks, etc.)
    next_fwd_slot = _plan_shared_fwd_x(nodes)

    # 2. Shared Backward `dW` `X` quantization across sibling BWD_GEMM / BWD_GEMM_HORIZ nodes
    _plan_shared_bwd_dw_x(nodes)

    # 3. Fused Forward `FUSED_GATED_ACT -> GEMM(h, w_d)` direct quantization (and dual fwd+bwd when h is private!)
    next_fwd_slot = _plan_gated_act_fwd_quant(nodes, cons, node_pos, graph_out_ids, next_fwd_slot)

    # 3a. Fused `GEMM_HORIZ(gate, up) + FUSED_GATED_ACT` -> 2-CTA/SM single-load X + `.s2f6x2` checkpoints!
    protected_hg = graph_out_ids | param_grad_ids | {v.id for v in graph.input_grads.values()}
    _plan_gemm_horiz_gated(nodes, cons, node_pos, protected_hg)

    # 3b. Fused Forward `RMSNORM / RES_RMSNORM -> GEMM` direct quantization (eliminates BF16 re-read!)
    next_fwd_slot = _plan_norm_fwd_quant(nodes, cons, node_pos, graph_out_ids, next_fwd_slot)

    # 3b1. Universal Codegen Forward `FUSED_ELEMWISE / LAYERNORM / wide-RMSNORM -> GEMM` direct QuantSink!
    next_fwd_slot = _plan_elemwise_fwd_quant(nodes, cons, node_pos, graph_out_ids, next_fwd_slot)

    # 3b2. Fused Forward `ATTN -> o_proj GEMM` direct register quantization (eliminates BF16 O re-read!)
    _plan_attn_o_proj_quant(nodes, cons, node_pos, graph_out_ids, next_fwd_slot)

    # 3c. Fused Forward `QK_NORM_ROPE / ROPE -> ATTN` direct NVFP4 pack (eliminates BF16 Q_r/K_r DRAM round-trip!)
    # Resolve via package attribute so test monkeypatching of `quant_share._plan_qk_rope_attn_pack` takes effect.
    pkg = sys.modules.get("modeltape.ir.passes.quant_share")
    qk_plan_fn = getattr(pkg, "_plan_qk_rope_attn_pack", _plan_qk_rope_attn_pack)
    qk_plan_fn(nodes, cons, graph_out_ids)

    # 4. Fused Backward `BWD_FUSED_GATED_ACT -> (BWD_GEMM_g, BWD_GEMM_u) or BWD_GEMM_HORIZ` dual-dy quant!
    next_dy_slot = _plan_gated_act_bwd_quant(nodes, cons, node_pos, param_grad_ids, graph_out_ids)

    # 5. Fused Backward `BWD_RES_RMSNORM -> BWD_GEMM / BWD_GEMM_HORIZ` dual-dy quantization!
    protected_dy = param_grad_ids | graph_out_ids
    next_dy_slot = _plan_res_rmsnorm_bwd_quant(nodes, cons, node_pos, protected_dy, next_dy_slot)

    # 6. Fused Backward `BWD_ROPE -> BWD_GEMM / BWD_GEMM_HORIZ` dual-dy quantization!
    next_dy_slot = _plan_rope_bwd_quant(nodes, cons, node_pos, protected_dy, next_dy_slot)

    # 7. Universal Codegen Backward `FUSED_ELEMWISE_BWD / BWD_LAYERNORM / BWD_RMSNORM -> BWD_GEMM*` QuantSink!
    _plan_elemwise_bwd_quant(nodes, cons, node_pos, protected_dy, next_dy_slot)

    return graph
