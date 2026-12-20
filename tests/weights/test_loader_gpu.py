"""Live GB10 (SM121A) GPU tests 1-6: 0-spill/SASS, casts, FP8/NVFP4/MXFP4, ScaleSweep, and streaming calibration."""

from __future__ import annotations

import math
import os
import struct
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modeltape import Model, SafeTensors
from tests._dummy_models import DUMMY_DENSE_GQA
from modeltape.runtime.tensor import bf16_bytes_to_f32_numpy, f32_to_bf16_bytes
from modeltape.weights.quant.kernels import WEIGHT_KERNEL_MODULES
from tests.weights.fixtures import (
    cosine_sim,
    decode_e2m1_packed,
    decode_ue8m0,
    encode_e2m1_nibbles,
    encode_ue4m3_nearest,
    get_e4m3_lut,
    np,
    tiny_linear_model,
    write_st_dict,
)


def test_gpu_1_0_spill_and_sass() -> None:
    from modeltape.codegen.nvcc_cache import compile_csrc_file

    expected = ("F2FP.", "LDG.E.EF.ENL2.LTC256B.256", "STG.E.EF.ENL2.256", "SHFL.BFLY")
    total_kernels = 0
    max_regs = 0
    max_stack = 0
    agg_sass: dict[str, int] = {pat: 0 for pat in expected}

    for mod in WEIGHT_KERNEL_MODULES:
        cubin = compile_csrc_file(mod, strict_spills=True, verify_sass=True)
        max_spill = max(max(k.spill_stores, k.spill_loads) for k in cubin.kernels)
        assert max_spill == 0, f"{mod} spilled: {cubin.kernels}"
        total_kernels += len(cubin.kernels)
        max_regs = max(max_regs, max(k.regs for k in cubin.kernels))
        max_stack = max(max_stack, max(k.stack_bytes for k in cubin.kernels))
        for pat in expected:
            agg_sass[pat] += int(cubin.sass_counts.get(pat, 0))

    missing = [pat for pat, cnt in agg_sass.items() if cnt <= 0]
    assert not missing, f"Missing expected SM121A SASS across csrc/weights/*.cu: {missing} ({agg_sass})"
    print(
        f"[GB10 PASS] 1. csrc/weights/*.cu ({len(WEIGHT_KERNEL_MODULES)} modules, {total_kernels} kernels): "
        f"max_regs={max_regs}, max_stack={max_stack}B, max_spill=0B, sass={agg_sass}"
    )


def test_gpu_2_raw_casts_and_transforms() -> None:
    rng = np.random.default_rng(202)
    w_f32 = rng.normal(0.0, 0.5, size=(128, 128)).astype(np.float32)
    w_f16 = rng.normal(0.0, 0.5, size=(128, 128)).astype(np.float16)
    w_big = rng.normal(0.0, 0.5, size=(192, 160)).astype(np.float32)
    w_tr = rng.normal(0.0, 0.5, size=(128, 64)).astype(np.float32)

    with tempfile.TemporaryDirectory() as td:
        sf = Path(td) / "raw.safetensors"
        write_st_dict(
            sf,
            {
                "f32": ("F32", w_f32.shape, w_f32.tobytes()),
                "f16": ("F16", w_f16.shape, w_f16.tobytes()),
                "big": ("BF16", w_big.shape, f32_to_bf16_bytes(w_big)),
                "tr": ("BF16", w_tr.shape, f32_to_bf16_bytes(w_tr)),
            },
        )
        src = """
model MultiRaw<T=16>:
    param w1: [128, 128]
    param w2: [128, 128]
    param w3: [64, 96]
    param w4: [64, 128]
    def forward(x: [T, 128]) -> [T, 64]:
        return linear(linear(x, w1), w4)
"""
        m = Model.from_source(src, init=False, enable_autodiff=False, cudagraph=False)
        assert m.executor is not None and m.executor.param_allocated_bytes() == 0

        with SafeTensors(sf) as hf:
            with m.weight_loader(hf) as wl:
                wl.load("w1", hf["f32"])
                wl.load("w2", hf["f16"])
                wl.load("w3", hf["big"][32:96, 16:112])
                wl.load("w4", hf["tr"].transpose(0, 1))

            assert wl.stats["staging_allocs"] == 1
            if os.name == "posix":
                assert hf.evict_calls > 0 and hf.evicted_bytes > 0

        p = m.param_dict()
        assert np.allclose(p["w1"].to_numpy(), bf16_bytes_to_f32_numpy(f32_to_bf16_bytes(w_f32), w_f32.shape), atol=1e-5)
        assert np.allclose(p["w2"].to_numpy(), bf16_bytes_to_f32_numpy(f32_to_bf16_bytes(w_f16.astype(np.float32)), w_f16.shape), atol=1e-5)
        ref_big = bf16_bytes_to_f32_numpy(f32_to_bf16_bytes(w_big), w_big.shape)[32:96, 16:112]
        assert np.array_equal(p["w3"].to_numpy(), ref_big)
        ref_tr = bf16_bytes_to_f32_numpy(f32_to_bf16_bytes(w_tr), w_tr.shape).T
        assert np.array_equal(p["w4"].to_numpy(), ref_tr)
        m.close()
    print("[GB10 PASS] 2. Raw F32/F16/BF16 GPU casts + 2D slice & 32x32 SMEM transpose verified")


def test_gpu_3_fp8_blockwise_perrow_pertensor() -> None:
    e4m3_lut = get_e4m3_lut()
    rng = np.random.default_rng(303)
    M, K = 160, 256
    w_q = rng.integers(0, 126, size=(M, K), dtype=np.uint8) | (rng.integers(0, 2, size=(M, K), dtype=np.uint8) << 7)
    s_blk = rng.uniform(0.05, 0.5, size=(math.ceil(M / 128), math.ceil(K / 128))).astype(np.float32)
    s_row = rng.uniform(0.05, 0.5, size=(M, 1)).astype(np.float32)
    s_ten = np.array(0.25, dtype=np.float32)

    w_f = e4m3_lut[w_q]
    ref_blk = np.zeros_like(w_f)
    for r in range(M):
        for c in range(K):
            ref_blk[r, c] = w_f[r, c] * s_blk[r // 128, c // 128]
    ref_ten = w_f * float(s_ten)

    with tempfile.TemporaryDirectory() as td:
        sf = Path(td) / "fp8.safetensors"
        write_st_dict(
            sf,
            {
                "w": ("F8_E4M3", (M, K), w_q.tobytes()),
                "s_blk": ("F32", s_blk.shape, s_blk.tobytes()),
                "s_row": ("BF16", s_row.shape, f32_to_bf16_bytes(s_row)),
                "s_ten": ("F32", (), struct.pack("<f", float(s_ten))),
            },
        )
        src = f"""
model Fp8Test<T=16>:
    param w_blk:   [{M}, {K}]
    param w_slice: [80, {K}]
    param w_row:   [{M}, {K}]
    param w_ten:   [{M}, {K}]
    def forward(x: [T, {K}]) -> [T, {M}]:
        return linear(x, w_blk)
"""
        m = Model.from_source(src, init=False, enable_autodiff=False, cudagraph=False)
        with SafeTensors(sf) as hf:
            with m.weight_loader(hf) as wl:
                wl.load("w_blk", wl.fp8("w", "s_blk", block=128))
                wl.load("w_slice", wl.fp8("w", "s_blk", block=128)[64:144])
                wl.load("w_row", wl.fp8("w", "s_row"))
                wl.load("w_ten", wl.fp8("w", "s_ten"))

        p = m.param_dict()
        assert cosine_sim(p["w_blk"].to_numpy(), ref_blk) > 0.99998
        assert cosine_sim(p["w_slice"].to_numpy(), ref_blk[64:144]) > 0.99998
        s_row_bf = bf16_bytes_to_f32_numpy(f32_to_bf16_bytes(s_row), s_row.shape)
        assert cosine_sim(p["w_row"].to_numpy(), w_f * s_row_bf) > 0.99998
        assert cosine_sim(p["w_ten"].to_numpy(), ref_ten) > 0.99998
        m.close()
    print("[GB10 PASS] 3. Native HF FP8 (block=128, cross-block slice, BF16 per-row, per-tensor) verified (cos > 0.99998)")


def test_gpu_4_nvfp4_passthrough_and_mxfp4() -> None:
    e4m3_lut = get_e4m3_lut()
    rng = np.random.default_rng(404)
    M, K = 64, 128

    raw_f = rng.normal(0.0, 0.8, size=(M, K)).astype(np.float32)
    ts = 0.05
    blks = raw_f.reshape(M, K // 16, 16)
    s_ideal = np.maximum(np.max(np.abs(blks), axis=-1) / (6.0 * ts), 1e-4)
    s_u8 = encode_ue4m3_nearest(s_ideal)
    s_dec = e4m3_lut[s_u8] * ts
    q_u8 = encode_e2m1_nibbles(blks / s_dec[..., None]).reshape(M, K // 2)
    ref_nv4 = (decode_e2m1_packed(q_u8).reshape(M, K // 16, 16) * s_dec[..., None]).reshape(M, K)

    blks32 = raw_f.reshape(M, K // 32, 32)
    e_codes = np.clip(np.ceil(np.log2(np.maximum(np.max(np.abs(blks32), axis=-1) / 6.0, 2.0 ** -30))).astype(np.int32) + 127, 1, 254).astype(np.uint8)
    s32 = decode_ue8m0(e_codes)
    q32_u8 = encode_e2m1_nibbles(blks32 / s32[..., None]).reshape(M, K // 2)
    q32_gptoss = q32_u8.reshape(M, K // 32, 16)
    ref_mx4 = (decode_e2m1_packed(q32_u8).reshape(M, K // 32, 32) * s32[..., None]).reshape(M, K)

    with tempfile.TemporaryDirectory() as td:
        sf = Path(td) / "fp4.safetensors"
        write_st_dict(
            sf,
            {
                "nv.w": ("U8", q_u8.shape, q_u8.tobytes()),
                "nv.s": ("U8", s_u8.shape, s_u8.tobytes()),
                "nv.ts": ("F32", (), struct.pack("<f", ts)),
                "mx.w": ("U8", q32_u8.shape, q32_u8.tobytes()),
                "mx.s": ("F8_E8M0", e_codes.shape, e_codes.tobytes()),
                "mxg.w": ("U8", q32_gptoss.shape, q32_gptoss.tobytes()),
                "mxg.s": ("U8", e_codes.shape, e_codes.tobytes()),
            },
        )
        src = f"""
model Fp4Test<T=16>:
    param w_nv_pass: [{M}, {K}]
    param w_nv_bf16: [{M}, {K}]
    param w_mx_bf16: [{M}, {K}]
    param w_mxg_pass: [{M}, {K}]
    def forward(x: [T, {K}]) -> [T, {M}]:
        return linear(x, w_nv_pass)
"""
        m = Model.from_source(src, init=False, enable_autodiff=False, cudagraph=False)
        with SafeTensors(sf) as hf:
            with m.weight_loader(hf) as wl:
                wl.load("w_nv_pass", wl.nvfp4("nv.w", "nv.s", "nv.ts"), dtype="fp4")
                wl.load("w_nv_bf16", wl.nvfp4("nv.w", "nv.s", "nv.ts"), dtype="bf16")
                wl.load("w_mx_bf16", wl.mxfp4("mx.w", "mx.s"), dtype="bf16")
                wl.load("w_mxg_pass", wl.mxfp4("mxg.w", "mxg.s"), dtype="mxfp4")

            assert wl.stats["nvfp4_passthrough"] == 1
            assert wl.stats["mxfp4_passthrough"] == 1
            assert wl.stats["gpu_dequant_ops"] == 2

        p = m.param_dict()
        t_nv = p["w_nv_pass"]
        assert t_nv.master_dtype == "fp4" and t_nv.dtype == "fp4"
        assert t_nv.q_data is not None and t_nv.q_scale is not None
        assert t_nv.allocated_gpu_bytes() == q_u8.nbytes + s_u8.nbytes
        assert np.array_equal(np.frombuffer(t_nv.q_data.to_bytes(), dtype=np.uint8), q_u8.ravel())
        assert np.array_equal(np.frombuffer(t_nv.q_scale.to_bytes(), dtype=np.uint8), s_u8.ravel())
        assert abs(t_nv.tensor_scale - ts) < 1e-7

        assert cosine_sim(p["w_nv_bf16"].to_numpy(), ref_nv4) > 0.99998
        assert cosine_sim(p["w_mx_bf16"].to_numpy(), ref_mx4) > 0.99998

        x_in = rng.normal(0.0, 0.5, size=(16, K)).astype(np.float32)
        y_out = m.forward(x=x_in).to_numpy()
        y_ref = x_in @ ref_nv4.T
        assert cosine_sim(y_out, y_ref) > 0.9999
        assert t_nv.dtype == "bf16" and t_nv.master_dtype == "fp4" and t_nv.q_data is not None
        m.close()
    print("[GB10 PASS] 4. NVFP4 zero-dequant passthrough, MXFP4 (standard + gpt-oss), and lazy compute materialization verified")


def test_gpu_5_scalesweep_beats_rtn_all_formats() -> None:
    rng = np.random.default_rng(505)
    M, K = 128, 256
    w = (rng.normal(0.0, 0.05, size=(M, K)) + rng.standard_t(df=4, size=(M, K)) * 0.02).astype(np.float32)
    w_bf_ref = bf16_bytes_to_f32_numpy(f32_to_bf16_bytes(w), w.shape)

    with tempfile.TemporaryDirectory() as td:
        sf = Path(td) / "w.safetensors"
        write_st_dict(sf, {"w": ("BF16", w.shape, f32_to_bf16_bytes(w))})

        for dt in ("fp4", "mxfp4", "fp6", "fp8", "mxfp8"):
            m_rtn = tiny_linear_model(M, K, init=False)
            m_mse = tiny_linear_model(M, K, init=False)
            with SafeTensors(sf) as hf1:
                with m_rtn.weight_loader(hf1, default_dtype=dt, quant="rtn", for_training=True) as wl:
                    wl.load("w", hf1["w"])
            with SafeTensors(sf) as hf2:
                with m_mse.weight_loader(hf2, default_dtype=dt, quant="mse", for_training=True) as wl:
                    wl.load("w", hf2["w"])

            t_rtn = m_rtn.param_dict()["w"]
            t_mse = m_mse.param_dict()["w"]
            if dt == "fp4":
                exp_ts = max(float(np.max(np.abs(w_bf_ref))) / (6.0 * 128.0), 1e-12)
                assert abs(t_mse.tensor_scale - exp_ts) / exp_ts < 1e-3
            elif dt == "fp6":
                exp_ts = max(float(np.max(np.abs(w_bf_ref))) / (7.5 * 128.0), 1e-12)
                assert abs(t_mse.tensor_scale - exp_ts) / exp_ts < 1e-3

            m_rtn.materialize_compute_weights()
            m_mse.materialize_compute_weights()
            mse_rtn = float(np.mean((t_rtn.to_numpy() - w_bf_ref) ** 2))
            mse_ss = float(np.mean((t_mse.to_numpy() - w_bf_ref) ** 2))
            assert mse_ss <= mse_rtn, f"{dt}: ScaleSweep MSE {mse_ss:.3e} > RTN {mse_rtn:.3e}"
            if dt in ("fp4", "mxfp4", "fp6"):
                assert mse_ss < mse_rtn * 0.95, f"{dt}: expected >=5% MSE win, got {mse_ss:.3e} vs {mse_rtn:.3e}"
            print(f"  [ScaleSweep {dt:5s}] MSE: RTN={mse_rtn:.3e} -> ScaleSweep={mse_ss:.3e} ({(1 - mse_ss / max(mse_rtn, 1e-30)) * 100:+.1f}%)")
            m_rtn.close()
            m_mse.close()
    print("[GB10 PASS] 5. Hardware-legal discrete ScaleSweep beats RTN across fp4/mxfp4/fp6/fp8/mxfp8!")


def test_gpu_6_streaming_calib_wmse_and_gptq() -> None:
    T, V, D, H, H_kv, Dh, F_dim, L = 32, 64, 64, 4, 2, 16, 128, 2
    m_ref = Model.from_source(DUMMY_DENSE_GQA, cudagraph=False, L=L, V=V, D=D, H=H, H_kv=H_kv, Dh=Dh, F=F_dim, T=T, seed=42)
    rng = np.random.default_rng(606)
    calib_toks = rng.integers(0, V, size=(4, T), dtype=np.int32)
    eval_toks = calib_toks[0]
    eval_tgts = rng.integers(0, V, size=(T,), dtype=np.int32)
    eval_pos = np.arange(T, dtype=np.int32)

    with tempfile.TemporaryDirectory() as td:
        ckpt_dir = Path(td) / "llama_bf16"
        with m_ref.weight_exporter(ckpt_dir) as we:
            we.save_all()

        ref_loss = m_ref.fwd_bwd(tokens=eval_toks, targets=eval_tgts, pos=eval_pos).item()

        results: dict[str, float] = {}
        for qmode, use_calib in (("rtn", False), ("mse", False), ("wmse", True), ("gptq", True)):
            m_q = Model.from_source(DUMMY_DENSE_GQA, init=False, cudagraph=True, L=L, V=V, D=D, H=H, H_kv=H_kv, Dh=Dh, F=F_dim, T=T)
            assert m_q.executor is not None and m_q.executor.param_allocated_bytes() == 0
            with SafeTensors(ckpt_dir) as hf:
                with m_q.weight_loader(
                    hf,
                    default_dtype="fp4",
                    quant=qmode,
                    calib=(calib_toks if use_calib else None),
                    for_training=True,
                ) as wl:
                    for pname in m_q.graph.params:
                        dt = "bf16" if (pname in ("w_tok", "w_lm", "w_out") or pname.endswith((".w_n1", ".w_n2"))) else "fp4"
                        wl.load(pname, hf[pname], dtype=dt)
                if use_calib:
                    assert wl.stats["calib_stages_run"] >= 2, f"Expected layer-by-layer calib stages, got {wl.stats}"
            assert m_q.param_dict()["layers.0.w_q"].master_dtype == "fp4"
            loss_q = m_q.fwd_bwd(tokens=eval_toks, targets=eval_tgts, pos=eval_pos).item()
            assert math.isfinite(loss_q)
            results[qmode] = abs(loss_q - ref_loss)
            m_q.close()

        print("  [Calib Llama3] |loss - bf16_ref|: " + ", ".join(f"{k}={v:.4f}" for k, v in results.items()))
        assert all(math.isfinite(v) and v < 1.0 for v in results.values())
    m_ref.close()
    print("[GB10 PASS] 6. Layer-by-layer streaming calibration (wmse + gptq) on dummy dense model verified!")


def run_loader_gpu_tests() -> None:
    test_gpu_1_0_spill_and_sass()
    test_gpu_2_raw_casts_and_transforms()
    test_gpu_3_fp8_blockwise_perrow_pertensor()
    test_gpu_4_nvfp4_passthrough_and_mxfp4()
    test_gpu_5_scalesweep_beats_rtn_all_formats()
    test_gpu_6_streaming_calib_wmse_and_gptq()


if __name__ == "__main__":
    run_loader_gpu_tests()
