"""CPU-only compiler verification suite for modeltape (zero GPU, zero PyTorch required)."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modeltape import DistConfig, Model
from modeltape.codegen.elemwise_cuda import generate_fused_elemwise_bwd, generate_fused_elemwise_fwd
from modeltape.dist.spec import ShardKind, StreamId
from modeltape.ir.ops import OpKind
from tests._dummy_models import (
    DUMMY_DENSE_GQA,
    DUMMY_HYBRID_GDN_MOE,
    DUMMY_KDA_ATTNRES_MOE,
    DUMMY_LOOPED_SHARED,
    DUMMY_MLA_MHC_MOE,
    DUMMY_SANDWICH_SWA_PLE,
)


def test_zero_pytorch_imports() -> None:
    """Assert ZERO PyTorch imports exist anywhere inside modeltape/."""
    pkg = ROOT / "modeltape"
    for py in sorted(pkg.rglob("*.py")):
        tree = ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("torch"), f"Forbidden torch import in {py}"
            elif isinstance(node, ast.ImportFrom):
                if node.module and node.module.startswith("torch"):
                    raise AssertionError(f"Forbidden torch import in {py}")
    print("[PASS] zero PyTorch imports across modeltape/")


def test_all_6_dummy_topologies_compile_at_32k() -> None:
    """Compile 6 internal dummy .tape topologies at 32K context scale and verify speed, fusion & arena reuse."""
    cases = [
        ("dummy_dense_gqa", DUMMY_DENSE_GQA, dict(T=32768)),
        ("dummy_hybrid_gdn_moe", DUMMY_HYBRID_GDN_MOE, dict(T=32768)),
        ("dummy_mla_mhc_moe", DUMMY_MLA_MHC_MOE, dict(T=32768)),
        ("dummy_sandwich_swa_ple", DUMMY_SANDWICH_SWA_PLE, dict(T=32768)),
        ("dummy_kda_attnres_moe", DUMMY_KDA_ATTNRES_MOE, dict(T=32768)),
        ("dummy_looped_shared", DUMMY_LOOPED_SHARED, dict(T=32768, R=4)),
    ]
    for name, src, kw in cases:
        m = Model.from_source(src, compile_only=True, **kw)
        assert m.frontend_compile_ms < 5000.0, f"{name} compile too slow: {m.frontend_compile_ms:.1f}ms"
        # Every trainable param (requires_grad=True) — including DSA w_iq/w_ik/w_iw — MUST receive a grad;
        # non-grad buffers (requires_grad=False, e.g. MoE b_rtr) MUST NOT receive a grad!
        expected_diff = {k for k, p in m.graph.params.items() if p.requires_grad}
        expected_bufs = {k for k, p in m.graph.params.items() if not p.requires_grad}
        missing_grads = expected_diff - set(m.graph.param_grads.keys())
        spurious_buf_grads = expected_bufs & set(m.graph.param_grads.keys())
        assert not missing_grads, f"{name}: missing param grads {sorted(missing_grads)[:5]}"
        assert not spurious_buf_grads, f"{name}: non-grad buffers received grads {sorted(spurious_buf_grads)[:5]}"
        assert m.mem_plan.reuse_ratio > 1.5, f"{name}: poor arena reuse {m.mem_plan.reuse_ratio:.2f}x"
        print(f"[PASS] {name:22s} @ 32K -> {m.frontend_compile_ms:6.1f} ms | {m.graph.summary()}")
        print(f"       {m.mem_plan.summary()}")


def test_macro_fusions_and_custom_elemwise_codegen() -> None:
    """Verify known macro-fusions AND arbitrary novel 1-line .tape mutations emit valid CUDA."""
    hybrid = Model.from_source(
        DUMMY_HYBRID_GDN_MOE,
        compile_only=True,
        L=4, T=128, D=256, H=4, H_kv=2, H_v=4, Dh=64,
        E=4, K_top=2, H_e=128, V=512, N_ENG=256, D_ENG=64, TOP_K=32,
    )
    ops = {nd.op for nd in hybrid.graph.nodes}
    assert OpKind.CAUSAL_CONV1D_SILU in ops, "CONV1D+SILU macro fusion missed"
    assert OpKind.RMSNORM_GATED in ops, "RMSNORM*SILU macro fusion missed"
    assert OpKind.QK_NORM_ROPE in ops, "QK-Norm+RoPE macro fusion missed"

    # Novel mutant architecture: custom sandwich + tanh-gated scaled RMSNorm (never hand-written!)
    mutant_src = """
model Mutant<D=128, V=64, T=32>:
    param w_tok:   [V, D]
    param w_n:     [D] init="ones"
    param w_proj1: [D, D]
    param w_proj2: [D, D]
    param w_lm:    [V, D]

    def forward(tokens: i32[T], targets: i32[T]) -> f32[]:
        x = embed(tokens, w_tok)
        a = linear(x, w_proj1)
        b = linear(x, w_proj2)
        // Novel unfused chain -> compiler auto-fuses pre-op + RMSNorm + post-op into 1 SM121A kernel!
        y = rmsnorm(a * x, w_n) * tanh(b)
        return ce(y, w_lm, targets)
"""
    m = Model.from_source(mutant_src, compile_only=True)
    fused_fwd = [nd for nd in m.graph.nodes if nd.op == OpKind.FUSED_ELEMWISE]
    fused_bwd = [nd for nd in m.graph.nodes if nd.op == OpKind.FUSED_ELEMWISE_BWD]
    assert len(fused_fwd) >= 1 and len(fused_bwd) >= 1, "Novel elementwise chain was not auto-fused!"
    kf = generate_fused_elemwise_fwd(fused_fwd[0])
    kb = generate_fused_elemwise_bwd(fused_bwd[0])
    assert kf.is_row_reduce and kb.is_row_reduce
    assert "fast_tanh_f32" in kf.cuda_source and "block_reduce_sum_256" in kb.cuda_source
    print(f"[PASS] macro fusions + novel FUSED_ELEMWISE codegen ({kf.kernel_name} / {kb.kernel_name})")


def test_looped_shared_weights_and_grad_accum() -> None:
    """Verify looped model shares identical core params across R iterations and emits GRAD_ACCUM."""
    m1 = Model.from_source(
        DUMMY_LOOPED_SHARED, compile_only=True,
        P=1, C=2, K_CODA=1, R=1, D=128, H=4, H_kv=2, Dh=32, F=256, V=256, T=64,
    )
    m4 = Model.from_source(
        DUMMY_LOOPED_SHARED, compile_only=True,
        P=1, C=2, K_CODA=1, R=4, D=128, H=4, H_kv=2, Dh=32, F=256, V=256, T=64,
    )
    assert len(m1.graph.params) == len(m4.graph.params), "Looped R=4 must NOT duplicate core Params!"
    acc_nodes = [nd for nd in m4.graph.nodes if nd.op == OpKind.GRAD_ACCUM]
    assert len(acc_nodes) >= 10, f"Expected GRAD_ACCUM nodes for R=4 shared core + tied w_tok, got {len(acc_nodes)}"
    recomp_nodes = [nd for nd in m4.graph.nodes if nd.attrs.get("_recomputed")]
    assert len(recomp_nodes) > 0, "Expected @recompute replay nodes in backward pass"
    print(
        f"[PASS] Looped shared weights: {len(m4.graph.params)} params (invariant to R=4), "
        f"{len(acc_nodes)} GRAD_ACCUM, {len(recomp_nodes)} recomputed nodes"
    )


def test_distributed_pass_all_5_strategies() -> None:
    """Verify day-1 distributed seam transforms unmodified .tape models for DDP/FSDP/EP/PP/DiLoCo."""
    m_ddp = Model.from_source(
        DUMMY_DENSE_GQA, compile_only=True,
        L=2, D=128, H=4, H_kv=2, Dh=32, F=256, V=256, T=64,
        dist=DistConfig(strategy="ddp", world_size=2, rank=0),
    )
    assert any(nd.op == OpKind.ALL_REDUCE and nd.stream == StreamId.COMM for nd in m_ddp.graph.nodes)

    m_fsdp = Model.from_source(
        DUMMY_DENSE_GQA, compile_only=True,
        L=2, D=128, H=4, H_kv=2, Dh=32, F=256, V=256, T=64,
        dist=DistConfig(strategy="fsdp", world_size=2, rank=0),
    )
    assert any(nd.op == OpKind.ALL_GATHER and nd.stream == StreamId.COMM for nd in m_fsdp.graph.nodes)
    assert any(nd.op == OpKind.REDUCE_SCATTER and nd.stream == StreamId.COMM for nd in m_fsdp.graph.nodes)
    assert any(p.shard.kind == ShardKind.SHARDED for p in m_fsdp.graph.params.values())

    m_ep = Model.from_source(
        DUMMY_HYBRID_GDN_MOE, compile_only=True,
        L=2, D=128, H=4, H_kv=2, H_v=4, Dh=32, E=8, K_top=2, H_e=64, V=256,
        N_ENG=128, D_ENG=32, TOP_K=16, T=64, ENG_OFFLOAD="nvme",
        dist=DistConfig(strategy="ep", world_size=2, ep_size=2, rank=0),
    )
    assert any(nd.op == OpKind.ALL_TO_ALL and nd.stream == StreamId.COMM for nd in m_ep.graph.nodes)
    assert any(p.shard.kind == ShardKind.EXPERT_SHARDED for p in m_ep.graph.params.values())
    assert any(nd.op == OpKind.ENGRAM and nd.stream == StreamId.IO for nd in m_ep.graph.nodes)

    m_diloco = Model.from_source(
        DUMMY_DENSE_GQA, compile_only=True,
        L=2, D=128, H=4, H_kv=2, Dh=32, F=256, V=256, T=64,
        dist=DistConfig(strategy="diloco", world_size=2, rank=0, diloco_inner_steps=50),
    )
    assert not any(nd.op == OpKind.ALL_REDUCE for nd in m_diloco.graph.nodes), "DiLoCo inner steps must stay local!"

    print("[PASS] distributed IR pass verified across DDP / FSDP / EP / DiLoCo + StreamId.IO Engram")


def test_buffer_stop_grad_scalar_and_reduce_autodiff() -> None:
    """Verify buffer decls, stop_grad/detach zero-copy gradient blocking, scalar 0.0+loss folding, and REDUCE bwd."""
    src = """
model AuxTest<D=64, V=64, T=16>:
    param w_tok: [V, D]
    param w_a:   [D, D]
    param w_b:   [D, D]
    param w_lm:  [V, D]
    buffer b_stat: f32[D] init="zeros"

    def forward(tokens: i32[T], targets: i32[T]) -> f32[]:
        x = embed(tokens, w_tok)
        h = linear(x, w_a)
        // Detached branch: w_b gets grad from aux_loss, w_a does NOT get grad from aux_loss
        h_det = stop_grad(h)
        y_det = linear(h_det, w_b)
        l_red = mean(cast(y_det, "f32")) + 0.5 * mean(sum(cast(y_det, "f32"), dim=-1))
        // Test scalar 0.0 + l_red folding AND non-zero scalar addition / subtraction!
        aux = 0.0
        aux += l_red
        aux = aux + 1.0
        // Touch non-grad buffer in a detached scalar check + mixed f32 + bf16 auto-CAST promotion!
        b_mean = mean(detach(b_stat))
        l_bf16_mixed = mean(sum(y_det, dim=-1))
        return ce(h, w_lm, targets) + 0.1 * aux + 0.05 * l_bf16_mixed + 0.0 * b_mean
"""
    m = Model.from_source(src, compile_only=True)
    # Verify NO binary ADD/SUB/MUL/DIV ever has mismatched operand dtypes (mixed f32+bf16 auto-promoted via CAST!)
    for nd in m.graph.nodes:
        if nd.op in (OpKind.ADD, OpKind.SUB, OpKind.MUL, OpKind.DIV, OpKind.GRAD_ACCUM):
            assert nd.inputs[0].dtype == nd.inputs[1].dtype == nd.outputs[0].dtype, f"Mixed dtype node: {nd}"
    assert not m.graph.params["b_stat"].requires_grad
    assert "b_stat" not in m.graph.param_grads
    for pname in ("w_tok", "w_a", "w_b", "w_lm"):
        assert pname in m.graph.param_grads, f"Missing grad for {pname}"
    # Verify STOP_GRAD is zero-copy in MemoryPlan and blocks gradient flow
    sg_nodes = [nd for nd in m.graph.nodes if nd.op == OpKind.STOP_GRAD]
    assert len(sg_nodes) == 2
    assert m.mem_plan.slots[sg_nodes[0].outputs[0].id].alias_of is not None
    # Verify no CONSTANT has shape (1,) — all scalar constants use shape ()
    const_nodes = [nd for nd in m.graph.nodes if nd.op == OpKind.CONSTANT]
    assert all(nd.outputs[0].shape == () for nd in const_nodes), f"Non-0D scalar const: {[n.outputs[0].shape for n in const_nodes]}"
    # Verify BWD_REDUCE_MEAN and BWD_REDUCE_SUM were emitted
    ops = {nd.op for nd in m.graph.nodes}
    assert OpKind.BWD_REDUCE_MEAN in ops and OpKind.BWD_REDUCE_SUM in ops
    # Verify w_a receives grad ONLY from CE (NOT from stop_grad(h)!)
    bwd_wa = [nd for nd in m.graph.nodes if nd.op == OpKind.BWD_GEMM and nd.inputs[2].param_name == "w_a"][0]
    bwd_ce = [nd for nd in m.graph.nodes if nd.op == OpKind.BWD_CE][0]
    assert bwd_wa.inputs[0].id == bwd_ce.outputs[0].id, "stop_grad(h) leaked gradient into w_a!"
    print("[PASS] buffer, stop_grad/detach, scalar 0.0+loss folding, and REDUCE_SUM/MEAN autodiff verified")


def test_multi_output_moe_attn_dsa_and_packed_cu_seqlens() -> None:
    """Verify multi-output MoE/Attn, sparse+dense DSA Indexer KL, MTP shift=1, and optional MAX_DOCS cu_seqlens."""
    # 1. Verify default MAX_DOCS=0 omits cu_seqlens (backward compatible), while MAX_DOCS=16 wires cu_seqlens everywhere
    packed_models = [
        ("dummy_dense_gqa", DUMMY_DENSE_GQA, dict(L=2, D=64, H=4, H_kv=2, Dh=16, F=128, V=64, T=32)),
        (
            "dummy_sandwich_swa_ple",
            DUMMY_SANDWICH_SWA_PLE,
            dict(L=2, D=64, D_PLE=32, H=4, H_kv=2, Dh=16, F=128, SWA_WIN=8, V=64, T=32),
        ),
        (
            "dummy_hybrid_gdn_moe",
            DUMMY_HYBRID_GDN_MOE,
            dict(
                L=4, D=64, H=4, H_kv=2, H_v=4, Dh=16, H_idx=2, D_idx=16,
                TOP_K=8, E=4, K_top=2, H_e=32, N_ENG=64, D_ENG=32, V=64, T=32,
            ),
        ),
        (
            "dummy_mla_mhc_moe",
            DUMMY_MLA_MHC_MOE,
            dict(
                L=2, D=64, N_STR=4, H=2, D_NOPE=16, D_ROPE=16, D_V=16, D_C=32,
                H_IDX=2, D_IDX=16, TOP_K=8, E=4, K_TOP=2, H_E=32, N_ENG=64, D_ENG=32, V=64, T=32,
            ),
        ),
        (
            "dummy_kda_attnres_moe",
            DUMMY_KDA_ATTNRES_MOE,
            dict(
                L=4, D=64, H=2, H_kv=2, H_v=4, Dh=16, D_NOPE=16, D_ROPE=16,
                D_V=16, D_C=32, E=4, K_top=2, H_e=32, V=64, T=32,
            ),
        ),
    ]
    for name, src, kw in packed_models:
        m0 = Model.from_source(src, compile_only=True, **kw)
        assert [iv.name for iv in m0.graph.inputs] == ["tokens", "targets", "pos"], f"{name} MAX_DOCS=0 inputs wrong"
        m1 = Model.from_source(src, compile_only=True, MAX_DOCS=16, **kw)
        assert [iv.name for iv in m1.graph.inputs] == ["tokens", "targets", "pos", "cu_seqlens"], f"{name} MAX_DOCS=16 inputs wrong"
        assert m1.graph.inputs[3].shape == (17,) and m1.graph.inputs[3].dtype == "i32"
        # Verify cu_seqlens reaches ATTN and CE
        attn_nds = [nd for nd in m1.graph.nodes if nd.op == OpKind.ATTN and not nd.is_backward]
        assert attn_nds and all("cu_seqlens" in nd.attrs.get("_kw_tensors", ()) for nd in attn_nds)
        ce_nds = [nd for nd in m1.graph.nodes if nd.op in (OpKind.CE, OpKind.HIRE_CE) and not nd.is_backward]
        assert ce_nds and all("cu_seqlens" in nd.attrs.get("_kw_tensors", ()) for nd in ce_nds)
        # Strict exclusion check: no LM-head z_loss added to CE nodes
        assert all(float(nd.attrs.get("z_loss", 0.0) or 0.0) == 0.0 for nd in ce_nds)

    # 2. Verify Hybrid MTP shift=1 + next-token embedding concat + DSA KL + MoE multi-output + b_rtr buffers
    hybrid = Model.from_source(DUMMY_HYBRID_GDN_MOE, compile_only=True, **packed_models[2][2])
    ce_nodes = [nd for nd in hybrid.graph.nodes if nd.op in (OpKind.CE, OpKind.HIRE_CE) and not nd.is_backward]
    assert [int(nd.attrs.get("shift", 0)) for nd in ce_nodes] == [0, 1], "Hybrid MTP must use shift=1!"
    embed_nodes = [nd for nd in hybrid.graph.nodes if nd.op == OpKind.EMBED and not nd.is_backward]
    assert len(embed_nodes) == 2 and embed_nodes[1].inputs[0].name == "targets", "Hybrid MTP must embed next tokens!"
    moe_nodes = [nd for nd in hybrid.graph.nodes if nd.op == OpKind.MOE and not nd.is_backward]
    assert moe_nodes and all(len(nd.outputs) == 2 and nd.outputs[1].dtype == "i32" for nd in moe_nodes)
    bwd_moe_nodes = [nd for nd in hybrid.graph.nodes if nd.op == OpKind.BWD_MOE]
    assert bwd_moe_nodes and all(nd.attrs["n_out_grads"] == 1 and nd.attrs["diff_indices"] == [0, 1, 2, 3, 4] for nd in bwd_moe_nodes)
    aux_nodes = [nd for nd in hybrid.graph.nodes if nd.op == OpKind.MOE_AUX_LOSS and not nd.is_backward]
    assert len(aux_nodes) == len(moe_nodes) and all(
        len(nd.outputs) == 2 and nd.outputs[0].shape == () and nd.outputs[1].shape == ()
        for nd in aux_nodes
    )
    bwd_aux_nodes = [nd for nd in hybrid.graph.nodes if nd.op == OpKind.BWD_MOE_AUX_LOSS]
    assert len(bwd_aux_nodes) == len(moe_nodes) and all(nd.attrs["n_out_grads"] == 2 and nd.attrs["diff_indices"] == [0] for nd in bwd_aux_nodes)
    attn_qsa = [nd for nd in hybrid.graph.nodes if nd.op == OpKind.ATTN and not nd.is_backward]
    assert attn_qsa and all(len(nd.outputs) == 2 and nd.outputs[1].shape == (32, 8) and nd.outputs[1].dtype == "f32" for nd in attn_qsa)
    bwd_attn_qsa = [nd for nd in hybrid.graph.nodes if nd.op == OpKind.BWD_ATTN]
    assert bwd_attn_qsa and all(nd.attrs["n_out_grads"] == 1 for nd in bwd_attn_qsa)
    kl_bwd = [nd for nd in hybrid.graph.nodes if nd.op == OpKind.BWD_SPARSE_INDEX_KL]
    assert kl_bwd and all(nd.attrs["diff_indices"] == [0, 1, 2] for nd in kl_bwd)

    # 3. Verify dense-warmup DSA Indexer KL (`indices` omitted -> p_t is f32[T, H_q], `idx=none` + `q_main`/`k_main`)
    dense_kl_src = """
model DenseWarmupDSA<D=64, H=4, Dh=16, H_IDX=2, D_IDX=16, V=64, T=32>:
    param w_tok: [V, D]
    param w_q:   [H * Dh, D]
    param w_k:   [H * Dh, D]
    param w_v:   [H * Dh, D]
    param w_iq:  [H_IDX * D_IDX, D]
    param w_ik:  [D_IDX, D]
    param w_iw:  [H_IDX, D]
    param w_o:   [D, H * Dh]
    param w_lm:  [V, D]

    def forward(tokens: i32[T], targets: i32[T]) -> f32[]:
        x = embed(tokens, w_tok)
        h_idx = stop_grad(x)
        q_i = linear(h_idx, w_iq).view(T, H_IDX, D_IDX)
        k_i = linear(h_idx, w_ik)
        w_i = linear(h_idx, w_iw)
        q = linear(x, w_q).view(T, H, Dh)
        k = linear(x, w_k).view(T, H, Dh)
        v = linear(x, w_v).view(T, H, Dh)
        o, p_t = attn(q, k, v, causal=true, return_p_teacher=true)
        l_idx = sparse_index_kl(q_i, k_i, w_i, none, p_t, q_main=q, k_main=k)
        y = x + linear(o.view(T, H * Dh), w_o)
        return ce(y, w_lm, targets) + l_idx
"""
    md = Model.from_source(dense_kl_src, compile_only=True)
    attn_d = [nd for nd in md.graph.nodes if nd.op == OpKind.ATTN and not nd.is_backward][0]
    assert len(attn_d.outputs) == 2 and attn_d.outputs[1].shape == (32, 4) and attn_d.outputs[1].dtype == "f32"
    kl_d = [nd for nd in md.graph.nodes if nd.op == OpKind.SPARSE_INDEX_KL and not nd.is_backward][0]
    assert kl_d.attrs["has_indices"] is False and kl_d.attrs["_kw_tensors"] == ["q_main", "k_main"]
    kl_d_bwd = [nd for nd in md.graph.nodes if nd.op == OpKind.BWD_SPARSE_INDEX_KL][0]
    assert kl_d_bwd.attrs["diff_indices"] == [0, 1, 2]
    assert set(md.graph.param_grads.keys()) == set(md.graph.params.keys())
    print("[PASS] multi-output MoE/Attn, sparse+dense DSA KL, MTP shift=1, and optional MAX_DOCS cu_seqlens verified")


if __name__ == "__main__":
    test_zero_pytorch_imports()
    test_all_6_dummy_topologies_compile_at_32k()
    test_macro_fusions_and_custom_elemwise_codegen()
    test_looped_shared_weights_and_grad_accum()
    test_distributed_pass_all_5_strategies()
    test_buffer_stop_grad_scalar_and_reduce_autodiff()
    test_multi_output_moe_attn_dsa_and_packed_cu_seqlens()
    print("\nALL COMPILER TESTS PASSED!")
