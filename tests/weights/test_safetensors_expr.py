"""CPU-only verification tests for SafeTensors sharding, byte-seek slicing, WeightExpr, and zero-PyTorch checks."""

from __future__ import annotations

import ast
import struct
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modeltape import Model, SafeTensors
from modeltape.runtime.tensor import f32_to_bf16_bytes
from tests.weights.fixtures import np, write_st_dict


def test_cpu_1_zero_pytorch_imports() -> None:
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
    print("[CPU PASS] 1. Zero PyTorch imports verified across modeltape/")


def test_cpu_2_safetensors_sharded_mmap_byteseek_and_tracking() -> None:
    a_vals = [float((i * 13 - 7) % 97) * 0.125 for i in range(64 * 32)]
    a_bf16 = f32_to_bf16_bytes(a_vals)
    b_vals = [float(i) for i in range(16 * 32)]
    b_f32 = struct.pack(f"<{len(b_vals)}f", *b_vals)
    c_f32 = struct.pack("<8f", *[float(i + 1) for i in range(8)])

    with tempfile.TemporaryDirectory() as td:
        d = Path(td) / "sharded"
        write_st_dict(
            d,
            {
                "layer.0.weight": ("BF16", (64, 32), a_bf16),
                "layer.1.weight": ("F32", (16, 32), b_f32),
                "layer.0.rotary_emb.inv_freq": ("F32", (8,), c_f32),
            },
            max_shard_bytes=4096,
        )
        assert (d / "model.safetensors.index.json").is_file()
        shards = sorted(d.glob("model-*.safetensors"))
        assert len(shards) >= 2, f"Expected >=2 shards, got {shards}"

        with SafeTensors(d) as hf:
            assert len(hf) == 3
            assert hf.bytes_read == 0, "SafeTensors init must NOT read tensor bodies!"
            fp1 = hf.header_fingerprint()

            sl = hf["layer.0.weight"][10:18]
            assert sl.shape == (8, 32)
            assert not sl.has_gpu_ops
            raw = sl.read_bytes()
            assert len(raw) == 8 * 32 * 2
            assert hf.bytes_read == 8 * 32 * 2, f"Byte-seek read too much: {hf.bytes_read}"
            assert raw == a_bf16[10 * 32 * 2 : 18 * 32 * 2]

            sl2 = hf["layer.1.weight"][:, 4:12].transpose(0, 1)
            assert sl2.shape == (8, 16) and sl2.has_gpu_ops
            if np is not None:
                got2 = np.frombuffer(sl2.read_bytes(), dtype=np.float32).reshape(8, 16)
                b_arr = np.asarray(b_vals, dtype=np.float32).reshape(16, 32)
                assert np.array_equal(got2, b_arr[:, 4:12].T)
            else:
                hf.mark_consumed("layer.1.weight")

            assert hf.unconsumed_keys() == ["layer.0.rotary_emb.inv_freq"]
            assert hf.unconsumed_keys(ignore=("*.inv_freq",)) == []
            assert hf.header_fingerprint() == fp1

        sf = Path(td) / "single.safetensors"
        write_st_dict(sf, {"w": ("F32", (8,), c_f32)})
        with SafeTensors(sf) as hf_single:
            assert hf_single.keys() == ["w"]
            assert hf_single["w"].read_bytes() == c_f32

    print("[CPU PASS] 2. SafeTensors single/sharded mmap, dim-0 byte-seek, and key tracking verified")


def test_cpu_3_quant_expr_shape_inference_and_buffers() -> None:
    from modeltape.runtime.weight_loader import WeightExpr, _infer_fp8_spec, _infer_mxfp4_spec, _infer_nvfp4_spec

    with tempfile.TemporaryDirectory() as td:
        sf = Path(td) / "q.safetensors"
        write_st_dict(
            sf,
            {
                "fp8.w": ("F8_E4M3", (256, 512), bytes(256 * 512)),
                "fp8.s": ("F32", (2, 4), bytes(2 * 4 * 4)),
                "fp8.s_row": ("F32", (256, 1), bytes(256 * 4)),
                "fp8.s_t": ("F32", (), bytes(4)),
                "nv4.w": ("U8", (64, 128), bytes(64 * 128)),
                "nv4.s": ("U8", (64, 16), bytes(64 * 16)),
                "mx4.w": ("U8", (64, 8, 16), bytes(64 * 8 * 16)),
                "mx4.s": ("F8_E8M0", (64, 8), bytes(64 * 8)),
            },
        )
        with SafeTensors(sf) as hf:
            sp_blk = _infer_fp8_spec(hf["fp8.w"], hf["fp8.s"], block=128)
            assert (sp_blk.bm, sp_blk.bk) == (128, 128)
            e_fp8 = WeightExpr("fp8", sp_blk, (256, 512), (256, 512), "bf16")
            e_sub = e_fp8[100:200]
            assert e_sub.shape == (100, 512) and not e_sub.ops
            assert e_sub.payload.row_off == 100 and e_sub.payload.s_slice.shape == (2, 4)

            assert _infer_fp8_spec(hf["fp8.w"], hf["fp8.s_row"], block=128).bm == 1
            assert _infer_fp8_spec(hf["fp8.w"], hf["fp8.s_t"], block=128).bm == 256

            sp4 = _infer_nvfp4_spec(hf["nv4.w"], hf["nv4.s"], None)
            assert sp4.logical_shape == (64, 256)
            e4 = WeightExpr("nvfp4", sp4, sp4.logical_shape, sp4.logical_shape, "bf16")
            assert e4.can_nvfp4_passthrough()
            assert e4[16:48].can_nvfp4_passthrough()
            assert e4[16:48].shape == (32, 256)
            assert not e4[:, 16:48].can_nvfp4_passthrough()

            spm = _infer_mxfp4_spec(hf["mx4.w"], hf["mx4.s"])
            assert spm.logical_shape == (64, 256) and spm.block_size == 32

    src = """
model Tiny<D=64, V=64, T=16>:
    param w_tok: [V, D]
    param w_lm:  [V, D]
    def forward(tokens: i32[T], targets: i32[T]) -> f32[]:
        return ce(embed(tokens, w_tok), w_lm, targets)
"""
    m = Model.from_source(src, compile_only=True)
    m.graph.params["w_tok"].requires_grad = True
    assert len(m.graph.params) == 2
    print("[CPU PASS] 3. Quant format shape inference, dim-0 pushdown, and compile_only verified")


def run_cpu_tests() -> None:
    test_cpu_1_zero_pytorch_imports()
    test_cpu_2_safetensors_sharded_mmap_byteseek_and_tracking()
    test_cpu_3_quant_expr_shape_inference_and_buffers()


if __name__ == "__main__":
    run_cpu_tests()
