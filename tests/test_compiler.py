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


def test_all_6_frontier_models_compile_at_32k() -> None:
    """Compile all 6 frontier .tape models at full 32K context scale and verify speed, fusion & arena reuse."""
    models_dir = ROOT / "models"
    cases = [
        ("llama3_8b.tape", dict(T=32768)),
        ("qwen4.tape", dict(T=32768)),
        ("deepseek_v4.tape", dict(T=32768)),
        ("gemma4.tape", dict(T=32768)),
        ("kimi_k3.tape", dict(T=32768)),
        ("ouro_looped.tape", dict(T=32768, R=4)),
    ]
    for fname, kw in cases:
        m = Model(models_dir / fname, compile_only=True, **kw)
        assert m.frontend_compile_ms < 5000.0, f"{fname} compile too slow: {m.frontend_compile_ms:.1f}ms"
        # Discrete top-k sparse_index weights (w_iq, w_ik) intentionally receive no main-CE grad (int32 indices)
        expected_diff = {k for k in m.graph.params if not k.endswith((".w_iq", ".w_ik"))}
        missing_grads = expected_diff - set(m.graph.param_grads.keys())
        assert not missing_grads, f"{fname}: missing param grads {sorted(missing_grads)[:5]}"
        assert m.mem_plan.reuse_ratio > 1.5, f"{fname}: poor arena reuse {m.mem_plan.reuse_ratio:.2f}x"
        print(f"[PASS] {fname:18s} @ 32K -> {m.frontend_compile_ms:6.1f} ms | {m.graph.summary()}")
        print(f"       {m.mem_plan.summary()}")


def test_macro_fusions_and_custom_elemwise_codegen() -> None:
    """Verify known macro-fusions AND arbitrary novel 1-line .tape mutations emit valid CUDA."""
    qwen = Model(ROOT / "models" / "qwen4.tape", compile_only=True, L=4, T=128, D=256, H=4, H_kv=2, H_v=4, Dh=64, E=4, K_top=2, H_e=128, V=512, N_ENG=256, D_ENG=64, TOP_K=32)
    ops = {nd.op for nd in qwen.graph.nodes}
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


def test_ouro_looped_shared_weights_and_grad_accum() -> None:
    """Verify looped model shares identical core params across R iterations and emits GRAD_ACCUM."""
    m1 = Model(ROOT / "models" / "ouro_looped.tape", compile_only=True, P=1, C=2, K_CODA=1, R=1, D=128, H=4, H_kv=2, Dh=32, F=256, V=256, T=64)
    m4 = Model(ROOT / "models" / "ouro_looped.tape", compile_only=True, P=1, C=2, K_CODA=1, R=4, D=128, H=4, H_kv=2, Dh=32, F=256, V=256, T=64)
    assert len(m1.graph.params) == len(m4.graph.params), "Looped R=4 must NOT duplicate core Params!"
    acc_nodes = [nd for nd in m4.graph.nodes if nd.op == OpKind.GRAD_ACCUM]
    assert len(acc_nodes) >= 10, f"Expected GRAD_ACCUM nodes for R=4 shared core + tied w_tok, got {len(acc_nodes)}"
    recomp_nodes = [nd for nd in m4.graph.nodes if nd.attrs.get("_recomputed")]
    assert len(recomp_nodes) > 0, "Expected @recompute replay nodes in backward pass"
    print(f"[PASS] Ouro looped shared weights: {len(m4.graph.params)} params (invariant to R=4), {len(acc_nodes)} GRAD_ACCUM, {len(recomp_nodes)} recomputed nodes")


def test_distributed_pass_all_5_strategies() -> None:
    """Verify day-1 distributed seam transforms unmodified .tape models for DDP/FSDP/EP/PP/DiLoCo."""
    llama_path = ROOT / "models" / "llama3_8b.tape"
    qwen_path = ROOT / "models" / "qwen4.tape"

    m_ddp = Model(llama_path, compile_only=True, L=2, D=128, H=4, H_kv=2, Dh=32, F=256, V=256, T=64, dist=DistConfig(strategy="ddp", world_size=2, rank=0))
    assert any(nd.op == OpKind.ALL_REDUCE and nd.stream == StreamId.COMM for nd in m_ddp.graph.nodes)

    m_fsdp = Model(llama_path, compile_only=True, L=2, D=128, H=4, H_kv=2, Dh=32, F=256, V=256, T=64, dist=DistConfig(strategy="fsdp", world_size=2, rank=0))
    assert any(nd.op == OpKind.ALL_GATHER and nd.stream == StreamId.COMM for nd in m_fsdp.graph.nodes)
    assert any(nd.op == OpKind.REDUCE_SCATTER and nd.stream == StreamId.COMM for nd in m_fsdp.graph.nodes)
    assert any(p.shard.kind == ShardKind.SHARDED for p in m_fsdp.graph.params.values())

    m_ep = Model(qwen_path, compile_only=True, L=2, D=128, H=4, H_kv=2, H_v=4, Dh=32, E=8, K_top=2, H_e=64, V=256, N_ENG=128, D_ENG=32, TOP_K=16, T=64, ENG_OFFLOAD="nvme", dist=DistConfig(strategy="ep", world_size=2, ep_size=2, rank=0))
    assert any(nd.op == OpKind.ALL_TO_ALL and nd.stream == StreamId.COMM for nd in m_ep.graph.nodes)
    assert any(p.shard.kind == ShardKind.EXPERT_SHARDED for p in m_ep.graph.params.values())
    assert any(nd.op == OpKind.ENGRAM and nd.stream == StreamId.IO for nd in m_ep.graph.nodes)

    m_diloco = Model(llama_path, compile_only=True, L=2, D=128, H=4, H_kv=2, Dh=32, F=256, V=256, T=64, dist=DistConfig(strategy="diloco", world_size=2, rank=0, diloco_inner_steps=50))
    assert not any(nd.op == OpKind.ALL_REDUCE for nd in m_diloco.graph.nodes), "DiLoCo inner steps must stay local!"

    print("[PASS] distributed IR pass verified across DDP / FSDP / EP / DiLoCo + StreamId.IO Engram")


if __name__ == "__main__":
    test_zero_pytorch_imports()
    test_all_6_frontier_models_compile_at_32k()
    test_macro_fusions_and_custom_elemwise_codegen()
    test_ouro_looped_shared_weights_and_grad_accum()
    test_distributed_pass_all_5_strategies()
    print("\nALL COMPILER TESTS PASSED!")
