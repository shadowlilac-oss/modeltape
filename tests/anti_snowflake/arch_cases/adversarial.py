"""Adversarial non-standard stress architectures (cases 14..18 across Small, Medium, and Frontier tiers)."""

from __future__ import annotations

import textwrap

from tests.anti_snowflake.arch_cases.spec import ArchSpec


def build_adversarial_cases() -> list[ArchSpec]:
    """Return nonsensical adversarial stress architecture cases (14..18)."""
    specs: list[ArchSpec] = []

    # 14. Small Odd-Width Large-Batch Triple-Branch Salad (T=32768, D=384, F=1152)
    specs.append(ArchSpec(
        name="14_bs_small_d384_triple_salad",
        category="bullshit",
        tier="small",
        regime="batch-32k",
        source=textwrap.dedent("""\
            model BS14SmallSalad<T=32768, D=384, F=1152>:
                param wa:  [F, D]
                param wb:  [F, D]
                param wc:  [F, D]
                param ba:  [F] init="zeros"
                param bb:  [F] init="zeros"
                param lnw: [F] init="ones"
                param lnb: [F] init="zeros"
                param rnw: [F] init="ones"
                param wo:  [D, F]
                def forward(x: bf16[T, D], dy: bf16[T, D]):
                    a = linear(x, wa, precision="nvfp4_e8")
                    b = linear(x, wb, precision="nvfp4_e8")
                    c = linear(x, wc, precision="nvfp4_e8")
                    rc = relu(c)
                    h = tanh(a + ba) * gelu(b - bb) + rc * rc
                    n1 = layernorm(h, lnw, lnb)
                    n2 = rmsnorm(n1 + 0.25 * a, rnw)
                    y = linear(n2, wo, precision="nvfp4_e8")
                    z = 0.7 * x + 0.3 * clamp(y, -4.0, 4.0)
                    return sum(cast(z * dy, "f32")), z
        """),
        input_specs={"x": ((32768, 384), "bf16"), "dy": ((32768, 384), "bf16")},
        min_y_cos=0.98, min_g_cos=0.88, min_speedup=1.35, bench_iters=6,
    ))

    # 15. Medium Large-Batch Hourglass + Abs-Diff Residual + ALL 6 Native SM121A Precisions!
    specs.append(ArchSpec(
        name="15_bs_med_hourglass_all6prec",
        category="bullshit",
        tier="medium",
        regime="batch-32k",
        source=textwrap.dedent("""\
            model BS15AllPrec<T=32768, D=1536, B=640, F=3840>:
                param w_dn:   [B, D]
                param w_up:   [F, D]
                param lnw_b:  [B] init="ones"
                param lnb_b:  [B] init="zeros"
                param w_exp:  [F, B]
                param w_back: [D, F]
                param rnw_p:  [D] init="ones"
                param w_sp:   [F, D]
                param w_bf:   [D, F]
                def forward(x: bf16[T, D], dy: bf16[T, D]):
                    u = linear(x, w_dn, precision="mxfp8")
                    v = linear(x, w_up, precision="fp8")
                    u2 = linear(softplus(layernorm(u, lnw_b, lnb_b)), w_exp, precision="nvfp4_e8")
                    m = abs(u2 - v) * sigmoid(u2 + v)
                    y = rmsnorm(linear(clamp(m, -6.0, 6.0), w_back, precision="nvfp4"), rnw_p) + x
                    z = linear(silu(linear(y, w_sp, precision="nvfp4_sparse")), w_bf, precision="bf16") + 0.5 * x
                    return sum(cast(z * dy, "f32")), z
        """),
        input_specs={"x": ((32768, 1536), "bf16"), "dy": ((32768, 1536), "bf16")},
        min_y_cos=0.96, min_g_cos=0.88, min_speedup=1.15, bench_iters=4,
    ))

    # 16. Large-Batch @recompute L2-Chunking Adversarial Graph (T=32768, F=3072, D=1536, B=1024, unfusable multi-norm + sin/tanh)
    specs.append(ArchSpec(
        name="16_bs_tall6k_l2chunk_recompute",
        category="bullshit",
        tier="medium",
        regime="batch-32k",
        source=textwrap.dedent("""\
            @recompute
            block BS16ChunkBlock<D=1536, F=3072, B=1024>:
                param wn1:  [D] init="ones"
                param wg:   [F, D]
                param wu:   [F, D]
                param wd:   [D, F]
                param lnw:  [D] init="ones"
                param lnb:  [D] init="zeros"
                param wn2:  [D] init="ones"
                param lnw2: [D] init="ones"
                param lnb2: [D] init="zeros"
                param wb1:  [B, D]
                param wb2:  [D, B]
                def forward(x: [T, D]) -> [T, D]:
                    h = rmsnorm(x, wn1)
                    g = linear(h, wg, precision="nvfp4_e8")
                    u = linear(h, wu, precision="nvfp4_e8")
                    m = tanh(g) * silu(u) + 0.1 * gelu(g + u) + 0.05 * sin(g - u)
                    y0 = linear(m, wd, precision="nvfp4_e8") + 0.5 * x
                    n1 = layernorm(y0, lnw, lnb)
                    n2 = rmsnorm(n1 + 0.25 * tanh(y0), wn2)
                    n3 = layernorm(n2 + 0.2 * n1, lnw2, lnb2)
                    b = clamp(softplus(linear(n3, wb1, precision="nvfp4_e8")), -5.0, 5.0)
                    return linear(b, wb2, precision="nvfp4_e8") + 0.7 * x

            model BS16L2Chunk<T=32768, D=1536, F=3072, B=1024>:
                b0 = BS16ChunkBlock<D=D, F=F, B=B>()
                b1 = BS16ChunkBlock<D=D, F=F, B=B>()
                def forward(x: bf16[T, D], dy: bf16[T, D]):
                    x = b0(x)
                    z = b1(x)
                    return sum(cast(z * dy, "f32")), z
        """),
        input_specs={"x": ((32768, 1536), "bf16"), "dy": ((32768, 1536), "bf16")},
        min_y_cos=0.98, min_g_cos=0.88, min_speedup=1.35, min_l2_regions=1, bench_iters=4,
    ))

    # 17. Frontier 120B+ Large-Batch 3-Branch Mixed-Precision Chaos (T=32768, D=12288, F=36864)
    specs.append(ArchSpec(
        name="17_bs_frontier_120b_chaos_t768",
        category="bullshit",
        tier="frontier",
        regime="batch-32k",
        source=textwrap.dedent("""\
            model BS17FrontierChaos<T=32768, D=12288, F=36864>:
                param w_ln:  [D] init="ones"
                param b_ln:  [D] init="zeros"
                param w_a:   [F, D]
                param b_a:   [F] init="zeros"
                param w_b:   [F, D]
                param w_c:   [F, D]
                param w_out: [D, F]
                param w_sn:  [D] init="ones"
                param alpha: [D] init="ones"
                def forward(x: bf16[T, D], dy: bf16[T, D]):
                    h = layernorm(x, w_ln, b_ln)
                    a = linear(h, w_a, precision="nvfp4_e8") + b_a
                    b = linear(h, w_b, precision="mxfp8")
                    c = linear(h, w_c, precision="nvfp4_e8")
                    rc = relu(c)
                    act = tanh(a) * gelu(b) + 0.1 * (rc * rc) + clamp(sin(a), -1.0, 1.0)
                    y = linear(act, w_out, precision="nvfp4_e8")
                    z = x + alpha * rmsnorm(y, w_sn)
                    return sum(cast(z * dy, "f32")), z
        """),
        input_specs={"x": ((32768, 12288), "bf16"), "dy": ((32768, 12288), "bf16")},
        min_y_cos=0.98, min_g_cos=0.88, min_speedup=1.35, bench_iters=2,
    ))

    # 18. Frontier 2^31 Int32-Boundary Tied Large-Vocab CE (T=32768, D=8192, V=262,144)
    specs.append(ArchSpec(
        name="18_bs_frontier_ce_262k_d8192",
        category="bullshit",
        tier="frontier",
        regime="batch-32k",
        source=textwrap.dedent("""\
            model BS18FrontierCE<T=32768, V=262144, D=8192>:
                param w_tok: [V, D]
                param w_out: [D] init="ones"
                def forward(tokens: i32[T], targets: i32[T]):
                    x = embed(tokens, w_tok)
                    x = rmsnorm(x, w_out)
                    return ce(x, w_tok, targets, softcap=30.0)
        """),
        input_specs={"tokens": ((32768,), "i32"), "targets": ((32768,), "i32")},
        min_y_cos=0.999, min_g_cos=0.99, min_speedup=3.0, bench_iters=2,
    ))

    return specs
