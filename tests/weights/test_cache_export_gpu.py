"""Live GB10 (SM121A) GPU tests 7-9: concat/slice/FSDP/EP/NVMe, atomic disk cache, exporter, and optimizer handoff."""

from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modeltape import DistConfig, Model, SafeTensors
from tests._dummy_models import DUMMY_DENSE_GQA
from modeltape.runtime.tensor import bf16_bytes_to_f32_numpy, f32_to_bf16_bytes
from tests.weights.fixtures import np, tiny_linear_model, write_st_dict


def test_gpu_7_concat_slice_fsdp_ep_nvme_and_errors() -> None:
    rng = np.random.default_rng(707)

    q = rng.normal(0.0, 0.3, size=(32, 64)).astype(np.float32)
    k = rng.normal(0.0, 0.3, size=(32, 64)).astype(np.float32)
    v = rng.normal(0.0, 0.3, size=(64, 64)).astype(np.float32)
    with tempfile.TemporaryDirectory() as td:
        sf = Path(td) / "qkv.safetensors"
        write_st_dict(
            sf,
            {
                "q": ("BF16", q.shape, f32_to_bf16_bytes(q)),
                "k": ("BF16", k.shape, f32_to_bf16_bytes(k)),
                "v": ("BF16", v.shape, f32_to_bf16_bytes(v)),
                "unused.extra": ("F32", (4,), bytes(16)),
            },
        )
        m_fsdp = tiny_linear_model(
            128, 64, init=False, dist=DistConfig(strategy="fsdp", rank=1, world_size=2, backend="stub")
        )
        with SafeTensors(sf) as hf:
            with m_fsdp.weight_loader(hf, ignore=("unused.*",)) as wl:
                wl.load_concat("w", [hf["q"], hf["k"], hf["v"]], dim=0)
            assert wl.stats["skipped_chunks"] == 2, f"Rank 1 should skip q & k! got {wl.stats}"
            assert hf.bytes_read == v.size * 2, f"Rank 1 should ONLY read v ({v.size*2}B), read {hf.bytes_read}B"
        ref_v = bf16_bytes_to_f32_numpy(f32_to_bf16_bytes(v), v.shape)
        assert np.array_equal(m_fsdp.param_dict()["w"].to_numpy(), ref_v)
        m_fsdp.close()

        c1 = rng.normal(0.0, 0.3, size=(64, 32)).astype(np.float32)
        c2 = rng.normal(0.0, 0.3, size=(64, 32)).astype(np.float32)
        sf_c = Path(td) / "colcat.safetensors"
        write_st_dict(sf_c, {"c1": ("BF16", c1.shape, f32_to_bf16_bytes(c1)), "c2": ("BF16", c2.shape, f32_to_bf16_bytes(c2))})
        m_c = tiny_linear_model(64, 64, init=False)
        with SafeTensors(sf_c) as hf:
            with m_c.weight_loader(hf) as wl:
                wl.load_concat("w", [hf["c1"], hf["c2"]], dim=1)
        ref_cc = np.concatenate(
            [bf16_bytes_to_f32_numpy(f32_to_bf16_bytes(c1), c1.shape), bf16_bytes_to_f32_numpy(f32_to_bf16_bytes(c2), c2.shape)],
            axis=1,
        )
        assert np.array_equal(m_c.param_dict()["w"].to_numpy(), ref_cc)
        m_c.close()

    moe_src = """
model TinyMoeEng<E=4, H_E=32, D=64, N_ENG=128, D_ENG=32, T=16>:
    param w_eg:      [E, H_E, D]
    param w_eng_tbl: [N_ENG, D_ENG]
    def forward(x: [T, D]) -> [T, D]:
        return x
"""
    m_ep = Model.from_source(
        moe_src,
        init=False,
        enable_autodiff=False,
        cudagraph=False,
        dist=DistConfig(strategy="ep", rank=1, world_size=2, ep_size=2, backend="stub"),
    )
    exps = [rng.normal(0.0, 0.2, size=(32, 64)).astype(np.float32) for _ in range(4)]
    eng = rng.normal(0.0, 0.2, size=(128, 32)).astype(np.float32)

    with tempfile.TemporaryDirectory() as td:
        sf_e = Path(td) / "moe.safetensors"
        d_e = {f"exp.{i}": ("BF16", exps[i].shape, f32_to_bf16_bytes(exps[i])) for i in range(4)}
        d_e["engram"] = ("BF16", eng.shape, f32_to_bf16_bytes(eng))
        write_st_dict(sf_e, d_e)
        nvme_bin = Path(td) / "engram_offload.bin"

        with SafeTensors(sf_e) as hf:
            with m_ep.weight_loader(hf) as wl:
                assert wl.local_experts("w_eg") == range(2, 4)
                for e in range(4):
                    wl.load_slice("w_eg", e, hf[f"exp.{e}"])
                wl.load("w_eng_tbl", hf["engram"], offload=nvme_bin)
            assert wl.stats["skipped_experts"] == 2
            expected_read = 2 * (32 * 64 * 2) + (128 * 32 * 2)
            assert hf.bytes_read == expected_read, f"EP read non-local experts: {hf.bytes_read} vs {expected_read}"

        t_eng = m_ep.param_dict()["w_eng_tbl"]
        assert t_eng.ptr == 0 and t_eng.allocated_gpu_bytes() == 0 and t_eng.nvme_path == str(nvme_bin)
        assert nvme_bin.read_bytes() == f32_to_bf16_bytes(eng)

        got_eg = m_ep.param_dict()["w_eg"].to_numpy()
        ref_eg = np.stack([bf16_bytes_to_f32_numpy(f32_to_bf16_bytes(exps[i]), exps[i].shape) for i in (2, 3)], axis=0)
        assert np.array_equal(got_eg, ref_eg)

        m_err = Model.from_source(moe_src, init=False, enable_autodiff=False, cudagraph=False)
        try:
            with SafeTensors(sf_e) as hf:
                with m_err.weight_loader(hf, strict=False, check_unused_hf=False) as wl:
                    wl.load("w_eng_tbl", hf["engram"])
                    wl.load("w_eng_tbl", hf["engram"])
            raise AssertionError("Expected duplicate write error")
        except ValueError as ex:
            assert "Duplicate" in str(ex)

        try:
            with SafeTensors(sf_e) as hf:
                with m_err.weight_loader(hf, strict=False, check_unused_hf=False) as wl:
                    wl.load_slice("w_eg", 0, hf["exp.0"])
                    wl.load_slice("w_eg", 0, hf["exp.0"])
            raise AssertionError("Expected duplicate slice error")
        except ValueError as ex:
            assert "Duplicate" in str(ex)

        try:
            with SafeTensors(sf_e) as hf:
                with m_err.weight_loader(hf, strict=True, check_unused_hf=False) as wl:
                    for e in range(3):
                        wl.load_slice("w_eg", e, hf[f"exp.{e}"])
                    wl.load("w_eng_tbl", hf["engram"])
            raise AssertionError("Expected missing slice error")
        except ValueError as ex:
            assert "Incomplete slice" in str(ex)

        try:
            with SafeTensors(sf_e) as hf:
                with m_err.weight_loader(hf, strict=True, check_unused_hf=False) as wl:
                    wl.load("w_eng_tbl", hf["engram"])
            raise AssertionError("Expected missing param error")
        except ValueError as ex:
            assert "were not loaded" in str(ex)

        sf_u = Path(td) / "unused.safetensors"
        d_u = dict(d_e)
        d_u["rogue.key"] = ("F32", (4,), bytes(16))
        write_st_dict(sf_u, d_u)
        try:
            with SafeTensors(sf_u) as hf:
                with m_err.weight_loader(hf, strict=True, check_unused_hf=True) as wl:
                    for e in range(4):
                        wl.load_slice("w_eg", e, hf[f"exp.{e}"])
                    wl.load("w_eng_tbl", hf["engram"])
            raise AssertionError("Expected unused HF key error")
        except ValueError as ex:
            assert "rogue.key" in str(ex)

        m_err.close()
    m_ep.close()
    print("[GB10 PASS] 7. load_concat (dim 0/1 + FSDP skip), load_slice (EP skip), NVMe offload (0 GPU RAM), and all 5 error guards verified!")


def test_gpu_8_disk_cache_and_sharded_exporter_roundtrip() -> None:
    T, V, D, H, H_kv, Dh, F_dim, L = 32, 64, 64, 4, 2, 16, 128, 2
    m_orig = Model.from_source(DUMMY_DENSE_GQA, cudagraph=True, L=L, V=V, D=D, H=H, H_kv=H_kv, Dh=Dh, F=F_dim, T=T, seed=88)
    rng = np.random.default_rng(808)
    tokens = rng.integers(0, V, size=(T,), dtype=np.int32)
    targets = rng.integers(0, V, size=(T,), dtype=np.int32)
    pos = np.arange(T, dtype=np.int32)
    loss_orig = m_orig.fwd_bwd(tokens=tokens, targets=targets, pos=pos).item()

    with tempfile.TemporaryDirectory() as td:
        export_dir = Path(td) / "llama_export"
        cache_dir = Path(td) / "quant_cache"

        with m_orig.weight_exporter(export_dir, max_shard_bytes=32 * 1024) as we:
            we.save_all()
        assert (export_dir / "model.safetensors.index.json").is_file()
        assert len(we.written_files) >= 3

        m_bf = Model.from_source(DUMMY_DENSE_GQA, init=False, cudagraph=True, L=L, V=V, D=D, H=H, H_kv=H_kv, Dh=Dh, F=F_dim, T=T)
        assert m_bf.executor is not None and m_bf.executor.param_allocated_bytes() == 0
        assert not m_bf.executor._graph_runner.is_captured
        try:
            m_bf.fwd_bwd(tokens=tokens, targets=targets, pos=pos)
            raise AssertionError("Expected RuntimeError on uninitialized init=False model")
        except RuntimeError:
            pass

        with SafeTensors(export_dir) as hf:
            with m_bf.weight_loader(hf) as wl:
                for pname in m_bf.graph.params:
                    wl.load(pname, hf[pname])
        loss_bf1 = m_bf.fwd_bwd(tokens=tokens, targets=targets, pos=pos).item()
        loss_bf2 = m_bf.fwd_bwd(tokens=tokens, targets=targets, pos=pos).item()
        assert abs(loss_bf1 - loss_orig) < 1e-6 and abs(loss_bf1 - loss_bf2) < 1e-6
        assert m_bf.executor._graph_runner.is_captured
        m_bf.close()

        m_c1 = Model.from_source(DUMMY_DENSE_GQA, init=False, cudagraph=True, L=L, V=V, D=D, H=H, H_kv=H_kv, Dh=Dh, F=F_dim, T=T)
        with SafeTensors(export_dir) as hf1:
            with m_c1.weight_loader(hf1, default_dtype="fp4", quant="mse", cache=cache_dir) as wl1:
                assert not wl1.cached
                for pname in m_c1.graph.params:
                    dt = "bf16" if (pname in ("w_tok", "w_lm", "w_out") or pname.endswith((".w_n1", ".w_n2"))) else "fp4"
                    wl1.load(pname, hf1[pname], dtype=dt)
            assert wl1.stats["cache_written"] == 1
            assert hf1.bytes_read > 0

        assert (cache_dir / "manifest.json").is_file()
        manifest = json.loads((cache_dir / "manifest.json").read_text(encoding="utf-8"))
        assert all(k in manifest for k in ("model_fp", "hf_fp", "quant_fp", "calib_fp"))
        with SafeTensors(cache_dir) as cst:
            assert "layers.0.w_q.__qdata" in cst and "layers.0.w_q.__qscale" in cst and "layers.0.w_q.__tscale" in cst
            assert "layers.0.w_q" not in cst, "Cache must NOT store redundant BF16 shadow copy for fp4 params!"

        m_c2 = Model.from_source(DUMMY_DENSE_GQA, init=False, cudagraph=True, L=L, V=V, D=D, H=H, H_kv=H_kv, Dh=Dh, F=F_dim, T=T)
        with SafeTensors(export_dir) as hf2:
            with m_c2.weight_loader(hf2, default_dtype="fp4", quant="mse", cache=cache_dir) as wl2:
                assert wl2.cached, "Expected cache HIT!"
                if not wl2.cached:
                    raise AssertionError("Should NOT enter cache-miss branch on hit!")
            assert hf2.bytes_read == 0, f"Cache hit must NOT read HF checkpoint! Read {hf2.bytes_read}B"

        for pname in m_c1.graph.params:
            t1, t2 = m_c1.param_dict()[pname], m_c2.param_dict()[pname]
            assert t1.master_dtype == t2.master_dtype
            if t1.master_dtype == "fp4":
                assert t1.q_data is not None and t2.q_data is not None
                assert t1.q_scale is not None and t2.q_scale is not None
                assert t1.q_data.to_bytes() == t2.q_data.to_bytes()
                assert t1.q_scale.to_bytes() == t2.q_scale.to_bytes()
                assert abs(t1.tensor_scale - t2.tensor_scale) < 1e-12
            else:
                assert t1.to_bytes() == t2.to_bytes()

        loss_c1 = m_c1.fwd_bwd(tokens=tokens, targets=targets, pos=pos).item()
        loss_c2 = m_c2.fwd_bwd(tokens=tokens, targets=targets, pos=pos).item()
        assert abs(loss_c1 - loss_c2) < 1e-6

        m_c3 = Model.from_source(DUMMY_DENSE_GQA, init=False, cudagraph=False, L=L, V=V, D=D, H=H, H_kv=H_kv, Dh=Dh, F=F_dim, T=T)
        with SafeTensors(export_dir) as hf3:
            with m_c3.weight_loader(hf3, default_dtype="fp4", quant="rtn", cache=cache_dir, strict=False, check_unused_hf=False) as wl3:
                assert not wl3.cached, "Changing quant='rtn' MUST invalidate cache!"
                for pname in m_c3.graph.params:
                    dt = "bf16" if (pname in ("w_tok", "w_lm", "w_out") or pname.endswith((".w_n1", ".w_n2"))) else "fp4"
                    wl3.load(pname, hf3[pname], dtype=dt)

        first_shard = we.written_files[0]
        os.utime(first_shard, (time.time() + 10, time.time() + 10))
        with SafeTensors(export_dir) as hf4:
            with m_c3.weight_loader(hf4, default_dtype="fp4", quant="rtn", cache=cache_dir, strict=False, check_unused_hf=False) as wl4:
                assert not wl4.cached, "Modifying HF shard mtime MUST invalidate cache!"

        exp_nv4 = Path(td) / "export_nv4"
        with m_c2.weight_exporter(exp_nv4) as we2:
            we2.save_nvfp4("q.w", "q.s", "layers.0.w_q", "q.ts")
            we2.save_split(["q_a", "q_b"], "layers.0.w_q", dim=0, dtype="bf16")
        with SafeTensors(exp_nv4) as hf_nv:
            assert set(hf_nv.keys()) == {"q.w", "q.s", "q.ts", "q_a", "q_b"}
            assert hf_nv["q.w"].shape == (D, D // 2) and hf_nv["q.s"].shape == (D, D // 16)
            assert hf_nv["q_a"].shape == (D // 2, D) and hf_nv["q_b"].shape == (D // 2, D)

        m_c1.close()
        m_c2.close()
        m_c3.close()
    m_orig.close()
    print("[GB10 PASS] 8. init=False -> sharded export -> bit-exact Llama3 fwd_bwd + atomic disk cache (miss/hit/invalidation) verified!")


def test_gpu_9_optimizer_handoff_and_buffers() -> None:
    """Verify WeightLoader -> QAdafactor / QSOAP (fp4 master handoff) training step + requires_grad=False buffers."""
    from modeltape.optim import QAdafactor, QSOAP

    src = """
model SwiGluNet<D=64, F=128, V=64, T=32>:
    param w_tok:  [V, D]
    param w_n1:   [D] init="ones"
    param w_gate: [F, D]
    param w_up:   [F, D]
    param w_down: [D, F]
    param w_out:  [D] init="ones"
    param w_lm:   [V, D]

    def forward(tokens: i32[T], targets: i32[T]) -> f32[]:
        x = embed(tokens, w_tok)
        h = rmsnorm(x, w_n1)
        x = x + linear(silu(linear(h, w_gate)) * linear(h, w_up), w_down)
        return ce(rmsnorm(x, w_out), w_lm, targets)
"""
    m_src = Model.from_source(src, cudagraph=False, seed=91)
    rng = np.random.default_rng(909)
    tokens = rng.integers(0, 64, size=(32,), dtype=np.int32)
    targets = rng.integers(0, 64, size=(32,), dtype=np.int32)

    with tempfile.TemporaryDirectory() as td:
        ckpt = Path(td) / "swiglu_ckpt"
        with m_src.weight_exporter(ckpt) as we:
            we.save_all()

        for opt_name, opt_cls in (("QAdafactor", QAdafactor), ("QSOAP", QSOAP)):
            m = Model.from_source(src, init=False, cudagraph=True)
            m.graph.params["w_n1"].requires_grad = False
            assert len(m.buffers()) == 1 and m.buffers()[0].name == "w_n1"
            assert all(p.name != "w_n1" for p in m.params())

            with SafeTensors(ckpt) as hf:
                with m.weight_loader(hf, default_dtype="fp4", quant="mse", ignore=("w_n1",)) as wl:
                    for pname, p in m.graph.params.items():
                        if not p.requires_grad:
                            continue
                        dt = "bf16" if pname in ("w_tok", "w_lm", "w_out") else "fp4"
                        wl.load(pname, hf[pname], dtype=dt)

            assert np.allclose(m.buffer_dict()["w_n1"].to_numpy(), np.ones(64, dtype=np.float32))
            assert m.param_dict()["w_gate"].master_dtype == "fp4"
            m.materialize_compute_weights()

            opt = opt_cls(m.params(), lr=3e-3, master_dtype="fp4")
            losses = []
            for _ in range(10):
                losses.append(m.fwd_bwd(tokens=tokens, targets=targets).item())
                opt.step()
            assert all(math.isfinite(x) for x in losses), f"{opt_name} non-finite loss: {losses}"
            assert losses[-1] < losses[0], f"{opt_name} did not decrease loss: {losses[0]:.4f} -> {losses[-1]:.4f}"
            print(f"  [{opt_name:10s} handoff] 10 steps: {losses[0]:.4f} -> {losses[-1]:.4f}")
            opt.close()
            m.close()

    m_src.close()
    print("[GB10 PASS] 9. WeightLoader -> QAdafactor / QSOAP (fp4) handoff & model.buffers() filtering verified!")


def run_cache_export_gpu_tests() -> None:
    test_gpu_7_concat_slice_fsdp_ep_nvme_and_errors()
    test_gpu_8_disk_cache_and_sharded_exporter_roundtrip()
    test_gpu_9_optimizer_handoff_and_buffers()


if __name__ == "__main__":
    run_cache_export_gpu_tests()
