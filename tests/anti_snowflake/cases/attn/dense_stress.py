"""Dense Flex-Attention functional & adversarial stress suite (>= 28 cases, tiny T=1 through 128K)."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from tests.anti_snowflake.cases.attn.reference import (
    make_qkv_tensors,
    make_uneven_cu_seqlens,
    precision_gates,
    ref_dense_full_fp32,
    ref_dense_sampled_fp32,
    sample_row_indices,
    verify_cudagraph_replays,
)
from tests.anti_snowflake.harness import check_finite, run_case
from tests.bench.runner import SingleOpRunner, cosine_sim, min_cos_dict


@dataclass(frozen=True)
class DenseStressSpec:
    name: str
    T: int
    Hq: int
    Hk: int
    Dk: int
    Dv: int
    prec: str
    causal: bool = True
    win: int = 0
    cap: float = 0.0
    use_sink: bool = False
    do_eq_o: bool = False
    cg_replays: int = 1
    outlier: bool = False
    qk_scale: float = 0.4
    cu_list: tuple[int, ...] | None = None
    uneven_docs: int = 0


def _build_dense_specs() -> list[DenseStressSpec]:
    return [
        DenseStressSpec("Dense T=1 Dh=32 MQA bf16", 1, 4, 1, 32, 32, "bf16"),
        DenseStressSpec("Dense T=7 odd Dh=48 G=3 nc bf16", 7, 6, 2, 48, 48, "bf16", causal=False),
        DenseStressSpec("Dense T=17 Dh=64 nc mxfp8", 17, 8, 4, 64, 64, "mxfp8", causal=False),
        DenseStressSpec("Dense T=63 Dh=80 G=7 SWA1+cap15", 63, 7, 1, 80, 80, "nvfp4", win=1, cap=15.0),
        DenseStressSpec("Dense T=131 Dh=96 SWA16+cap30 fp8", 131, 8, 2, 96, 96, "mxfp8", win=16, cap=30.0),
        DenseStressSpec("Dense T=131 Dh=112 G=16 SWA63 fp4", 131, 16, 1, 112, 112, "nvfp4", win=63),
        DenseStressSpec(
            "Dense T=131 d128 sink+dO=O+CG3 fp4", 131, 8, 2, 128, 128, "nvfp4",
            win=16, cap=50.0, use_sink=True, do_eq_o=True, cg_replays=3,
        ),
        DenseStressSpec(
            "Dense T=131 d128 sink+dO=O+CG3 fp8", 131, 8, 2, 128, 128, "mxfp8",
            cap=30.0, use_sink=True, do_eq_o=True, cg_replays=3,
        ),
        DenseStressSpec(
            "Dense T=131 d128 sink+dO=O+CG3 bf", 131, 8, 2, 128, 128, "bf16",
            use_sink=True, do_eq_o=True, cg_replays=3,
        ),
        DenseStressSpec(
            "Dense T=257 d128 nvfp4_sp+sink+CG3", 257, 8, 2, 128, 128, "nvfp4_sp",
            use_sink=True, do_eq_o=True, cg_replays=3, qk_scale=1.0,
        ),
        DenseStressSpec(
            "Dense T=257 d128 nvfp4_qat+cap50", 257, 8, 2, 128, 128, "nvfp4_qat",
            win=63, cap=50.0, use_sink=True, do_eq_o=True, cg_replays=3,
        ),
        DenseStressSpec("Dense T=131 MLA 96/64 MHA nvfp4", 131, 8, 8, 96, 64, "nvfp4"),
        DenseStressSpec("Dense T=131 MLA 128/64 G=8 nc fp8", 131, 16, 2, 128, 64, "mxfp8", causal=False),
        DenseStressSpec("Dense T=131 MLA 192/128 nvfp4_qat", 131, 8, 8, 192, 128, "nvfp4_qat", cap=30.0),
        DenseStressSpec("Dense T=131 odd Dh=160 bf16", 131, 8, 2, 160, 160, "bf16"),
        DenseStressSpec("Dense T=131 odd Dh=208 nvfp4", 131, 8, 2, 208, 208, "nvfp4"),
        DenseStressSpec("Dense T=131 MLA 256/128 MQA32 fp4", 131, 32, 1, 256, 128, "nvfp4"),
        DenseStressSpec("Dense T=257 Dh=256 nc mxfp8", 257, 8, 2, 256, 256, "mxfp8", causal=False),
        DenseStressSpec("Dense T=131 asym 320/256 nvfp4", 131, 4, 2, 320, 256, "nvfp4"),
        DenseStressSpec("Dense T=131 MLA 512/256 G8 fp4", 131, 16, 2, 512, 256, "nvfp4", cap=30.0),
        DenseStressSpec("Dense T=131 Dh=512 MQA64 cap50 fp4", 131, 64, 1, 512, 512, "nvfp4", cap=50.0),
        DenseStressSpec("Dense T=131 Dh=512 mxfp8", 131, 8, 2, 512, 512, "mxfp8"),
        DenseStressSpec("Dense T=131 MLA 576/512 G16 fp4", 131, 16, 1, 576, 512, "nvfp4", use_sink=True, do_eq_o=True),
        DenseStressSpec("Dense T=131 MLA 576/512 G8 fp8", 131, 8, 1, 576, 512, "mxfp8"),
        DenseStressSpec("Dense T=131 MLA 576/512 G4 bf16", 131, 4, 1, 576, 512, "bf16"),
        DenseStressSpec(
            "Dense T=513 outliers>25 dO=1e-4", 513, 8, 2, 128, 128, "nvfp4",
            win=257, cap=30.0, outlier=True,
        ),
        DenseStressSpec(
            "Dense Ragged 1tok+empty nvfp4", 131, 8, 2, 128, 128, "nvfp4",
            cu_list=(0, 1, 1, 18, 19, 67, 131, 131, 131),
        ),
        DenseStressSpec(
            "Dense Ragged pad cu[-1]<T nvfp4", 193, 8, 2, 128, 128, "nvfp4",
            cu_list=(0, 1, 1, 18, 19, 67, 131, 131, 165),
        ),
        DenseStressSpec(
            "Dense Ragged pad cu[-1]<T mxfp8", 193, 8, 2, 128, 128, "mxfp8",
            cu_list=(0, 1, 1, 18, 19, 67, 131, 131, 165),
        ),
        DenseStressSpec(
            "Dense Ragged pad cu[-1]<T bf16", 193, 8, 2, 128, 128, "bf16",
            cu_list=(0, 1, 1, 18, 19, 67, 131, 131, 165),
        ),
        DenseStressSpec(
            "Dense Ragged MAX_DOCS=16 mxfp8", 256, 8, 2, 64, 64, "mxfp8",
            cu_list=(0, 1, 1, 17, 18, 50, 99, 145, 145, 190, 220, 240, 250, 255, 256, 256, 256),
        ),
        DenseStressSpec("Dense T=3000 wide Hq=128/16 nvfp4", 3000, 128, 16, 128, 128, "nvfp4", win=257),
        DenseStressSpec("Dense T=16384 causal 32/8 mxfp8", 16384, 32, 8, 128, 128, "mxfp8"),
        DenseStressSpec("Dense T=32768 causal 32/8 nvfp4", 32768, 32, 8, 128, 128, "nvfp4"),
        DenseStressSpec(
            "Dense T=65536 SWA4096+cap+s fp4", 65536, 32, 8, 128, 128, "nvfp4",
            win=4096, cap=50.0, use_sink=True, do_eq_o=True,
        ),
        DenseStressSpec(
            "Dense T=65536 ragged8 MLA192 fp4", 65536, 32, 32, 192, 128, "nvfp4", uneven_docs=8,
        ),
        DenseStressSpec("Dense T=131072 SWA1024 32/8 nvfp4", 131072, 32, 8, 128, 128, "nvfp4", win=1024),
        DenseStressSpec(
            "Dense T=131072 ragged16 32/8 bf16", 131072, 32, 8, 128, 128, "bf16", uneven_docs=16,
        ),
    ]


def _build_dense_source(spec: DenseStressSpec, cu_len: int) -> str:
    attrs = [f"causal={'true' if spec.causal else 'false'}", f'precision="{spec.prec}"']
    if spec.win > 0:
        attrs.append(f"window={spec.win}")
    if spec.cap > 0.0:
        attrs.append(f"softcap={spec.cap}")
    if spec.use_sink:
        attrs.append("sink=w_sink")
    if cu_len > 0:
        attrs.append("cu_seqlens=cu")
    sink_decl = '    param w_sink: [Hq] init="zeros"\n' if spec.use_sink else ""
    cu_arg = f", cu: i32[{cu_len}]" if cu_len > 0 else ""
    return (
        f"model SfDense<T={spec.T}, Hq={spec.Hq}, Hk={spec.Hk}, Dk={spec.Dk}, Dv={spec.Dv}>:\n"
        f"{sink_decl}"
        f"    def forward(q: [T, Hq, Dk], k: [T, Hk, Dk], v: [T, Hk, Dv]{cu_arg}) -> [T, Hq, Dv]:\n"
        f"        return attn(q, k, v, {', '.join(attrs)})\n"
    )


def _check_dense_small_parity(
    spec: DenseStressSpec,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    do: torch.Tensor,
    sink: torch.Tensor | None,
    cu_list: list[int] | None,
    o_mt: torch.Tensor,
    dq_mt: torch.Tensor,
    dk_mt: torch.Tensor,
    dv_mt: torch.Tensor,
    ds_mt: torch.Tensor | None,
) -> tuple[float, bool, str]:
    o_gate, g_gate, ds_rel_gate = precision_gates(spec.prec)
    qr = q.float().requires_grad_(True)
    kr = k.float().requires_grad_(True)
    vr = v.float().requires_grad_(True)
    sr = sink.float().requires_grad_(True) if (spec.use_sink and sink is not None) else None
    or_ = ref_dense_full_fp32(
        qr, kr, vr, causal=spec.causal, window=spec.win, softcap=spec.cap, sink=sr, cu_list=cu_list,
    )
    or_.backward(do.float())
    pairs = {"o": (o_mt, or_), "dv": (dv_mt, vr.grad)}
    zero_qk = (qr.grad.norm().item() == 0.0) and (kr.grad.norm().item() == 0.0)
    if zero_qk:
        dv_n = max(vr.grad.norm().item(), 1e-6)
        qk_rel = max(dq_mt.float().norm().item(), dk_mt.float().norm().item()) / dv_n
        qk_ok = qk_rel <= 0.05
    else:
        pairs["dq"] = (dq_mt, qr.grad)
        pairs["dk"] = (dk_mt, kr.grad)
        qk_rel = 0.0
        qk_ok = True

    ds_note = ""
    ds_ok = True
    if spec.use_sink and ds_mt is not None and sr is not None:
        pairs["dsink"] = (ds_mt, sr.grad)
        sr_n = sr.grad.norm().item()
        ds_rel = (ds_mt.float() - sr.grad).norm().item() / max(sr_n, 1e-6)
        ds_ok = ds_rel <= ds_rel_gate
        ds_note = f" ds_rel={ds_rel:.3f}"

    c_min, worst = min_cos_dict(pairs)
    o_cos = cosine_sim(o_mt, or_)
    if zero_qk:
        worst = f"{worst} (zqk={qk_rel:.3f})"
    ok = (o_cos >= o_gate) and (c_min >= g_gate) and qk_ok and ds_ok
    return c_min, ok, f"{worst}{ds_note}"


def _run_dense_case(spec: DenseStressSpec) -> tuple:
    cu_list: list[int] | None = None
    if spec.cu_list is not None:
        cu_list = list(spec.cu_list)
    elif spec.uneven_docs > 0:
        cu_list = make_uneven_cu_seqlens(spec.T, spec.uneven_docs)

    q, k, v, do = make_qkv_tensors(
        spec.T, spec.Hq, spec.Hk, spec.Dk, spec.Dv,
        outlier=spec.outlier, qk_scale=spec.qk_scale,
    )
    sink = torch.randn(spec.Hq, device="cuda", dtype=torch.bfloat16) * 0.25 if spec.use_sink else None
    cu = torch.tensor(cu_list, device="cuda", dtype=torch.int32) if cu_list is not None else None
    src = _build_dense_source(spec, len(cu_list) if cu_list is not None else 0)

    r = SingleOpRunner(src)
    try:
        r.set_input("q", q)
        r.set_input("k", k)
        r.set_input("v", v)
        if spec.use_sink and sink is not None:
            r.set_param("w_sink", sink)
        if cu is not None:
            r.set_input("cu", cu)
        if spec.do_eq_o:
            r.run_fwd()
            do = r.get_out(0).clone()
        r.set_grad_out(do, 0)
        r.run_fwdbwd()
        o_mt = r.get_out(0)
        dq_mt, dk_mt, dv_mt = r.get_input_grad("q"), r.get_input_grad("k"), r.get_input_grad("v")
        ds_mt = r.get_param_grad("w_sink") if spec.use_sink else None

        cg_note = ""
        if spec.cg_replays > 1:
            cg_ok, cg_note = verify_cudagraph_replays(
                r, replays=spec.cg_replays, sink_param=("w_sink" if spec.use_sink else None),
            )
        elif spec.T <= 4096:
            cg_ok = r.test_cudagraph()
        else:
            cg_ok = True
        sp = r.max_spills()
    finally:
        r.close()

    fin = check_finite(o_mt, dq_mt, dk_mt, dv_mt, ds_mt)
    if spec.T <= 513:
        c_min, num_ok, detail = _check_dense_small_parity(
            spec, q, k, v, do, sink, cu_list, o_mt, dq_mt, dk_mt, dv_mt, ds_mt,
        )
    else:
        o_gate, _, _ = precision_gates(spec.prec)
        row_ids = sample_row_indices(spec.T, 16)
        o_ref_s = ref_dense_sampled_fp32(
            q, k, v, row_ids, causal=spec.causal, window=spec.win, softcap=spec.cap, sink=sink, cu_list=cu_list,
        )
        idx_t = torch.tensor(row_ids, device="cuda", dtype=torch.long)
        o_cos = cosine_sim(o_mt[idx_t], o_ref_s)
        nz_ok = (
            o_mt.float().norm().item() > 0.0
            and dq_mt.float().norm().item() > 0.0
            and dk_mt.float().norm().item() > 0.0
            and dv_mt.float().norm().item() > 0.0
        )
        if spec.use_sink and ds_mt is not None:
            nz_ok = nz_ok and (ds_mt.float().norm().item() > 0.0)
        c_min = o_cos
        num_ok = fin and nz_ok and (o_cos >= o_gate)
        detail = f"samp16_o={o_cos:.5f} nz={nz_ok}"

    if cg_note:
        detail = f"{detail} {cg_note}"
    ok = fin and (sp == 0) and bool(cg_ok) and num_ok
    return c_min, sp, cg_ok, ok, f"[{spec.prec}] {detail}"


def stress_dense_attn() -> None:
    specs = _build_dense_specs()
    print(f"\n=== [ANTI-SNOWFLAKE 4A] Dense Flex-Attention Stress ({len(specs)} cases: T=1..128K, D=32..576, 5 precs) ===")
    torch.manual_seed(401)
    for spec in specs:
        shape = f"T={spec.T},{spec.Hq}/{spec.Hk},{spec.Dk}/{spec.Dv}"
        run_case("attn", spec.name, shape, lambda s=spec: _run_dense_case(s))
