"""Real linear-SSM, parallel-hybrid, and gated short-conv architectures (02 Nemotron-H, 03 Falcon-H1, 12 LFM2.5)."""

from __future__ import annotations

import textwrap

from tests.anti_snowflake.arch_cases.spec import ArchSpec


def build_linear_hybrid_cases() -> list[ArchSpec]:
    """Return real SSD/hybrid/short-conv architecture cases (02, 03, 12)."""
    specs: list[ArchSpec] = []

    # 02. nvidia/Nemotron-H-56B (Zero-Attention Mamba-2 SSD + Conv1D + Gated RMSNorm + ReLU^2 FFN, B=8 x 4096)
    specs.append(ArchSpec(
        name="02_nemotron_h_56b_ssd_relu2",
        category="real",
        tier="large",
        regime="batch-32k",
        source=textwrap.dedent("""\
            model Arch02NemotronH<T=32768, D=8192, F=32768, H_m=128, H_g=8, Dh_m=64, K_conv=4>:
                param w_n1:    [D] init="ones"
                param w_qkv:   [H_g * Dh_m + H_g * Dh_m + H_m * Dh_m, D]
                param w_conv:  [H_g * Dh_m + H_g * Dh_m + H_m * Dh_m, K_conv]
                param w_z:     [H_m * Dh_m, D]
                param w_dt:    [H_m, D]
                param w_onorm: [Dh_m] init="ones"
                param w_o:     [D, H_m * Dh_m]
                param w_n2:    [D] init="ones"
                param w_up:    [F, D]
                param w_down:  [D, F]
                def forward(x: bf16[T, D], cu_seqlens: i32[9], dy: bf16[T, D]):
                    h = rmsnorm(x, w_n1)
                    qkv = silu(conv1d(linear(h, w_qkv, precision="nvfp4_e8"), w_conv, cu_seqlens=cu_seqlens))
                    q, k, v = split(qkv, [H_g * Dh_m, H_g * Dh_m, H_m * Dh_m])
                    g = -softplus(linear(h, w_dt, precision="nvfp4_e8"))
                    o = ssd(q.view(T, H_g, Dh_m), k.view(T, H_g, Dh_m), v.view(T, H_m, Dh_m), g, cu_seqlens=cu_seqlens, l2norm=false)
                    z = linear(h, w_z, precision="nvfp4_e8").view(T, H_m, Dh_m)
                    o = (rmsnorm(o, w_onorm) * silu(z)).view(T, H_m * Dh_m)
                    x = x + linear(o, w_o, precision="nvfp4_e8")
                    h2 = rmsnorm(x, w_n2)
                    u = relu(linear(h2, w_up, precision="nvfp4_e8"))
                    y = x + linear(u * u, w_down, precision="nvfp4_e8")
                    return sum(cast(y * dy, "f32")), y
        """),
        input_specs={
            "x": ((32768, 8192), "bf16"), "cu_seqlens": ((9,), "i32"), "dy": ((32768, 8192), "bf16"),
        },
        min_y_cos=0.98, min_g_cos=0.88, min_speedup=1.35, bench_iters=3,
    ))

    # 03. tiiuae/Falcon-H1-34B-Base (Parallel Mamba-2 SSD + GQA Softmax Attn Sharing ONE Norm, B=8 x 4096)
    specs.append(ArchSpec(
        name="03_falcon_h1_34b_par_ssd_attn",
        category="real",
        tier="large",
        regime="batch-32k",
        source=textwrap.dedent("""\
            model Arch03FalconH1<T=32768, D=5120, F=18432, H_a=40, H_kv=8, Dh=128, H_m=32, H_g=4, Dh_m=64, K_conv=4>:
                param w_n1:    [D] init="ones"
                param w_q:     [H_a * Dh, D]
                param w_k:     [H_kv * Dh, D]
                param w_v:     [H_kv * Dh, D]
                param w_oa:    [D, H_a * Dh]
                param w_mqkv:  [H_g * Dh_m + H_g * Dh_m + H_m * Dh_m, D]
                param w_mconv: [H_g * Dh_m + H_g * Dh_m + H_m * Dh_m, K_conv]
                param w_mz:    [H_m * Dh_m, D]
                param w_mdt:   [H_m, D]
                param w_mnorm: [Dh_m] init="ones"
                param w_om:    [D, H_m * Dh_m]
                param w_n2:    [D] init="ones"
                param w_gate:  [F, D]
                param w_up:    [F, D]
                param w_down:  [D, F]
                def forward(x: bf16[T, D], pos: i32[T], cu_seqlens: i32[9], dy: bf16[T, D]):
                    h = rmsnorm(x, w_n1)
                    q = linear(h, w_q, precision="nvfp4_e8").view(T, H_a, Dh)
                    k = linear(h, w_k, precision="nvfp4_e8").view(T, H_kv, Dh)
                    v = linear(h, w_v, precision="nvfp4_e8").view(T, H_kv, Dh)
                    q, k = rope(q, k, pos, theta=1000000.0)
                    y_attn = linear(attn(q, k, v, causal=true, cu_seqlens=cu_seqlens, precision="nvfp4").view(T, H_a * Dh), w_oa, precision="nvfp4_e8")
                    mqkv = silu(conv1d(linear(h, w_mqkv, precision="nvfp4_e8"), w_mconv, cu_seqlens=cu_seqlens))
                    mq, mk, mv = split(mqkv, [H_g * Dh_m, H_g * Dh_m, H_m * Dh_m])
                    mg = -softplus(linear(h, w_mdt, precision="nvfp4_e8"))
                    mo = ssd(mq.view(T, H_g, Dh_m), mk.view(T, H_g, Dh_m), mv.view(T, H_m, Dh_m), mg, cu_seqlens=cu_seqlens, l2norm=false)
                    mz = linear(h, w_mz, precision="nvfp4_e8").view(T, H_m, Dh_m)
                    y_mamba = linear((rmsnorm(mo, w_mnorm) * silu(mz)).view(T, H_m * Dh_m), w_om, precision="nvfp4_e8")
                    x = x + y_attn + y_mamba
                    h2 = rmsnorm(x, w_n2)
                    y = x + linear(silu(linear(h2, w_gate, precision="nvfp4_e8")) * linear(h2, w_up, precision="nvfp4_e8"), w_down, precision="nvfp4_e8")
                    return sum(cast(y * dy, "f32")), y
        """),
        input_specs={
            "x": ((32768, 5120), "bf16"), "pos": ((32768,), "i32"),
            "cu_seqlens": ((9,), "i32"), "dy": ((32768, 5120), "bf16"),
        },
        min_y_cos=0.98, min_g_cos=0.88, min_speedup=1.35, bench_iters=3,
    ))

    # 12. LiquidAI/LFM2.5 (Zero-Attention, Zero-SSM Multiplicative Gated Short-Conv, B=8 x 4096)
    specs.append(ArchSpec(
        name="12_lfm25_gated_shortconv",
        category="real",
        tier="medium",
        regime="batch-32k",
        source=textwrap.dedent("""\
            model Arch12LFM25<T=32768, D=2048, F=8192, K_conv=4>:
                param w_n1:   [D] init="ones"
                param w_in:   [3 * D, D]
                param w_conv: [D, K_conv]
                param w_out:  [D, D]
                param w_n2:   [D] init="ones"
                param w_gate: [F, D]
                param w_up:   [F, D]
                param w_down: [D, F]
                def forward(x: bf16[T, D], cu_seqlens: i32[9], dy: bf16[T, D]):
                    h = rmsnorm(x, w_n1)
                    b_g, c_g, x_in = split(linear(h, w_in, precision="nvfp4_e8"), [D, D, D])
                    conv_y = conv1d(b_g * x_in, w_conv, cu_seqlens=cu_seqlens) * c_g
                    x = x + linear(conv_y, w_out, precision="nvfp4_e8")
                    h2 = rmsnorm(x, w_n2)
                    y = x + linear(silu(linear(h2, w_gate, precision="nvfp4_e8")) * linear(h2, w_up, precision="nvfp4_e8"), w_down, precision="nvfp4_e8")
                    return sum(cast(y * dy, "f32")), y
        """),
        input_specs={
            "x": ((32768, 2048), "bf16"), "cu_seqlens": ((9,), "i32"), "dy": ((32768, 2048), "bf16"),
        },
        min_y_cos=0.98, min_g_cos=0.88, min_speedup=1.35, bench_iters=4,
    ))

    return specs
