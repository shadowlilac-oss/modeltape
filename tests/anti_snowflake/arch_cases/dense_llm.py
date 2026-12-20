"""Real dense-LLM & ragged-sequence architectures (07 Command-A, 09 Gemma-4, 13 Ragged 12K MTP)."""

from __future__ import annotations

import textwrap

from tests.anti_snowflake.arch_cases.spec import ArchSpec


def build_dense_llm_cases() -> list[ArchSpec]:
    """Return real dense-LLM and tall ragged sequence architecture cases (07, 09, 13)."""
    specs: list[ArchSpec] = []

    # 07. CohereForAI/c4ai-command-a-03-2025 (111B Parallel Shared-LN, D=12288, F=36864, Native MXFP8, B=8 x 4096)
    specs.append(ArchSpec(
        name="07_command_a_111b_par_ln_mxfp8",
        category="real",
        tier="frontier",
        regime="batch-32k",
        source=textwrap.dedent("""\
            model Arch07CommandA<T=32768, D=12288, F=36864, H=96, H_kv=8, Dh=128, WIN=4096>:
                param w_ln:   [D] init="ones"
                param w_q:    [H * Dh, D]
                param w_k:    [H_kv * Dh, D]
                param w_v:    [H_kv * Dh, D]
                param w_o:    [D, H * Dh]
                param w_gate: [F, D]
                param w_up:   [F, D]
                param w_down: [D, F]
                def forward(x: bf16[T, D], pos: i32[T], cu_seqlens: i32[9], dy: bf16[T, D]):
                    h = layernorm(x, w_ln)
                    q = linear(h, w_q, precision="mxfp8").view(T, H, Dh)
                    k = linear(h, w_k, precision="mxfp8").view(T, H_kv, Dh)
                    v = linear(h, w_v, precision="mxfp8").view(T, H_kv, Dh)
                    q, k = rope(q, k, pos, theta=50000.0)
                    y_attn = linear(attn(q, k, v, causal=true, window=WIN, cu_seqlens=cu_seqlens, precision="mxfp8").view(T, H * Dh), w_o, precision="mxfp8")
                    y_mlp = linear(silu(linear(h, w_gate, precision="mxfp8")) * linear(h, w_up, precision="mxfp8"), w_down, precision="mxfp8")
                    y = x + y_attn + y_mlp
                    return sum(cast(y * dy, "f32")), y
        """),
        input_specs={
            "x": ((32768, 12288), "bf16"), "pos": ((32768,), "i32"),
            "cu_seqlens": ((9,), "i32"), "dy": ((32768, 12288), "bf16"),
        },
        min_y_cos=0.995, min_g_cos=0.97, min_speedup=1.20, bench_iters=3,
    ))

    # 09. google/gemma-4-31B (4-norm sandwich w_offset=1 + Dh=256 SWA / Dh=512 Global + partial RoPE + GeGLU + softcap + PLE V=262K, B=8 x 4096)
    specs.append(ArchSpec(
        name="09_gemma4_31b_sandwich_dh512_ple",
        category="real",
        tier="large",
        regime="batch-32k",
        source=textwrap.dedent("""\
            block Gemma4Layer<D=5376, V=262144, D_PLE=256, H=16, H_kv=8, Dh=512, RDIM=128, F=21504, WIN=0, SOFTCAP=50.0>:
                param w_pre_a:  [D] init="zeros"
                param w_post_a: [D] init="zeros"
                param w_q:      [H * Dh, D]
                param w_k:      [H_kv * Dh, D]
                param w_v:      [H_kv * Dh, D]
                param w_qn:     [Dh] init="zeros"
                param w_kn:     [Dh] init="zeros"
                param w_o:      [D, H * Dh]
                param w_pre_f:  [D] init="zeros"
                param w_post_f: [D] init="zeros"
                param w_gate:   [F, D]
                param w_up:     [F, D]
                param w_down:   [D, F]
                param w_ple:    [V, D_PLE]
                param w_ple_g:  [D_PLE, D]
                param w_ple_p:  [D, D_PLE]
                def forward(x: [T, D], tokens: i32[T], pos: i32[T], cu_seqlens: i32[9]) -> [T, D]:
                    h = rmsnorm(x, w_pre_a, w_offset=1.0)
                    q = rmsnorm(linear(h, w_q, precision="nvfp4_e8").view(T, H, Dh), w_qn, w_offset=1.0)
                    k = rmsnorm(linear(h, w_k, precision="nvfp4_e8").view(T, H_kv, Dh), w_kn, w_offset=1.0)
                    v = linear(h, w_v, precision="nvfp4_e8").view(T, H_kv, Dh)
                    q, k = rope(q, k, pos, rotary_dim=RDIM, theta=1000000.0)
                    o = attn(q, k, v, causal=true, window=WIN, softcap=SOFTCAP, cu_seqlens=cu_seqlens, precision="nvfp4").view(T, H * Dh)
                    x = x + rmsnorm(linear(o, w_o, precision="nvfp4_e8"), w_post_a, w_offset=1.0)
                    h2 = rmsnorm(x, w_pre_f, w_offset=1.0)
                    ffn = linear(gelu(linear(h2, w_gate, precision="nvfp4_e8")) * linear(h2, w_up, precision="nvfp4_e8"), w_down, precision="nvfp4_e8")
                    x = x + rmsnorm(ffn, w_post_f, w_offset=1.0)
                    return ple(x, tokens, w_ple, w_ple_g, w_ple_p)

            model Arch09Gemma4<T=32768, D=5376, V=262144, F=21504>:
                b_swa = Gemma4Layer<D=D, V=V, H=16, H_kv=8, Dh=256, RDIM=256, F=F, WIN=1024>()
                b_glb = Gemma4Layer<D=D, V=V, H=16, H_kv=4, Dh=512, RDIM=128, F=F, WIN=0>()
                def forward(x: bf16[T, D], tokens: i32[T], pos: i32[T], cu_seqlens: i32[9], dy: bf16[T, D]):
                    x = b_swa(x, tokens, pos, cu_seqlens)
                    y = b_glb(x, tokens, pos, cu_seqlens)
                    return sum(cast(y * dy, "f32")), y
        """),
        input_specs={
            "x": ((32768, 5376), "bf16"), "tokens": ((32768,), "i32"),
            "pos": ((32768,), "i32"), "cu_seqlens": ((9,), "i32"), "dy": ((32768, 5376), "bf16"),
        },
        min_y_cos=0.97, min_g_cos=0.88, min_speedup=1.30, bench_iters=3,
    ))

    # 13. Large-Batch 32K Ragged cu_seqlens + Non-Pow2 Widths + Looped Weight-Shared Block + HiRE CE + MTP
    specs.append(ArchSpec(
        name="13_ragged_tall12k_loop_mtp",
        category="real",
        tier="medium",
        regime="ragged-32k",
        source=textwrap.dedent("""\
            block SharedRecurrentStep<D=1536, F=4608>:
                param wn: [D] init="ones"
                param wg: [F, D]
                param wu: [F, D]
                param wd: [D, F]
                def forward(x: [T, D]) -> [T, D]:
                    h = rmsnorm(x, wn)
                    return x + linear(gelu(linear(h, wg, precision="nvfp4_e8")) * linear(h, wu, precision="nvfp4_e8"), wd, precision="nvfp4_e8")

            model Arch13TallRaggedMTP<T=32768, V=16384, D=1536, H=12, H_kv=4, Dh=128, F=4608>:
                param w_tok:      [V, D]
                param w_ln1:      [D] init="ones"
                param b_ln1:      [D] init="zeros"
                param w_q:        [H * Dh, D]
                param w_k:        [H_kv * Dh, D]
                param w_v:        [H_kv * Dh, D]
                param w_o:        [D, H * Dh]
                shared = SharedRecurrentStep<D=D, F=F>()
                param w_out:      [D] init="ones"
                param w_mtp_en:   [D] init="ones"
                param w_mtp_proj: [D, 2 * D]
                param w_mtp_out:  [D] init="ones"
                def forward(tokens: i32[T], targets: i32[T], pos: i32[T], cu_seqlens: i32[9]):
                    x = embed(tokens, w_tok)
                    h = layernorm(x, w_ln1, b_ln1)
                    q = linear(h, w_q, precision="nvfp4_e8").view(T, H, Dh)
                    k = linear(h, w_k, precision="nvfp4_e8").view(T, H_kv, Dh)
                    v = linear(h, w_v, precision="nvfp4_e8").view(T, H_kv, Dh)
                    q, k = rope(q, k, pos, rotary_dim=64, interleaved=true, theta=500000.0)
                    o = attn(q, k, v, causal=true, cu_seqlens=cu_seqlens, precision="nvfp4").view(T, H * Dh)
                    x = x + linear(o, w_o, precision="nvfp4_e8")
                    for _ in 0..2:
                        x = shared(x)
                    hm = rmsnorm(x, w_out)
                    l_main = ce(hm, w_tok, targets, hire=true, cu_seqlens=cu_seqlens)
                    en = rmsnorm(embed(targets, w_tok), w_mtp_en)
                    h_mtp = rmsnorm(linear(concat(hm, en, dim=-1), w_mtp_proj, precision="nvfp4_e8"), w_mtp_out)
                    l_mtp = ce(h_mtp, w_tok, targets, shift=1, hire=true, cu_seqlens=cu_seqlens, pos=pos)
                    return l_main + 0.3 * l_mtp
        """),
        input_specs={
            "tokens": ((32768,), "i32"), "targets": ((32768,), "i32"),
            "pos": ((32768,), "i32"), "cu_seqlens": ((9,), "i32"),
        },
        min_y_cos=0.99, min_g_cos=0.85, min_speedup=1.25, bench_iters=3, has_stochastic_ops=True,
    ))

    return specs
