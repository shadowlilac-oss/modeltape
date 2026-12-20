"""Real vision & multimodal diffusion architectures (01 FLUX.2-dev, 10 MiniMax-H3, 11 DINOv3-ViT)."""

from __future__ import annotations

import textwrap

from tests.anti_snowflake.arch_cases.spec import ArchSpec


def build_vision_dit_cases() -> list[ArchSpec]:
    """Return real bidirectional vision/DiT architecture cases (01, 10, 11)."""
    specs: list[ArchSpec] = []

    # 01. black-forest-labs/FLUX.2-dev (32B Dual-Stream AdaLN-Zero MMDiT + Bidirectional Joint Attn, B=8 x 4096)
    specs.append(ArchSpec(
        name="01_flux2_32b_mmdit",
        category="real",
        tier="large",
        regime="batch-32k",
        source=textwrap.dedent("""\
            block Flux2DualStream<D=6144, H=48, Dh=128, F=18432>:
                param w_img_qkv: [3 * H * Dh, D]
                param w_txt_qkv: [3 * H * Dh, D]
                param w_qn:      [Dh] init="ones"
                param w_kn:      [Dh] init="ones"
                param w_img_o:   [D, H * Dh]
                param w_txt_o:   [D, H * Dh]
                param w_img_up:  [F, D]
                param w_img_dn:  [D, F]
                param w_txt_up:  [F, D]
                param w_txt_dn:  [D, F]
                param s_i1:  [D] init="zeros"
                param sh_i1: [D] init="zeros"
                param g_i1:  [D] init="ones"
                param s_i2:  [D] init="zeros"
                param sh_i2: [D] init="zeros"
                param g_i2:  [D] init="ones"
                param s_t1:  [D] init="zeros"
                param sh_t1: [D] init="zeros"
                param g_t1:  [D] init="ones"
                param s_t2:  [D] init="zeros"
                param sh_t2: [D] init="zeros"
                param g_t2:  [D] init="ones"
                def forward(x_img: [T_I, D], x_txt: [T_T, D], pos_all: i32[T_I + T_T], cu_seqlens: i32[9]) -> ([T_I, D], [T_T, D]):
                    hi = layernorm(x_img) * (1.0 + s_i1) + sh_i1
                    ht = layernorm(x_txt) * (1.0 + s_t1) + sh_t1
                    iq, ik, iv = split(linear(hi, w_img_qkv, precision="nvfp4_e8"), [H * Dh, H * Dh, H * Dh])
                    tq, tk, tv = split(linear(ht, w_txt_qkv, precision="nvfp4_e8"), [H * Dh, H * Dh, H * Dh])
                    q = rmsnorm(concat(iq, tq, dim=0).view(T_I + T_T, H, Dh), w_qn)
                    k = rmsnorm(concat(ik, tk, dim=0).view(T_I + T_T, H, Dh), w_kn)
                    v = concat(iv, tv, dim=0).view(T_I + T_T, H, Dh)
                    q, k = rope(q, k, pos_all, theta=2000.0)
                    o_all = attn(q, k, v, causal=false, cu_seqlens=cu_seqlens, precision="nvfp4").view(T_I + T_T, H * Dh)
                    o_img, o_txt = split(o_all, [T_I, T_T], dim=0)
                    x_img = x_img + g_i1 * linear(o_img, w_img_o, precision="nvfp4_e8")
                    x_txt = x_txt + g_t1 * linear(o_txt, w_txt_o, precision="nvfp4_e8")
                    hi2 = layernorm(x_img) * (1.0 + s_i2) + sh_i2
                    ht2 = layernorm(x_txt) * (1.0 + s_t2) + sh_t2
                    x_img = x_img + g_i2 * linear(gelu(linear(hi2, w_img_up, precision="nvfp4_e8")), w_img_dn, precision="nvfp4_e8")
                    x_txt = x_txt + g_t2 * linear(gelu(linear(ht2, w_txt_up, precision="nvfp4_e8")), w_txt_dn, precision="nvfp4_e8")
                    return x_img, x_txt

            model Arch01Flux2<T_I=28672, T_T=4096, D=6144>:
                blk = Flux2DualStream<D=D>()
                def forward(x_img: bf16[T_I, D], x_txt: bf16[T_T, D], pos_all: i32[T_I + T_T], cu_seqlens: i32[9], dy_i: bf16[T_I, D], dy_t: bf16[T_T, D]):
                    xi, xt = blk(x_img, x_txt, pos_all, cu_seqlens)
                    return sum(cast(xi * dy_i, "f32")) + sum(cast(xt * dy_t, "f32")), xi
        """),
        input_specs={
            "x_img": ((28672, 6144), "bf16"), "x_txt": ((4096, 6144), "bf16"),
            "pos_all": ((32768,), "i32"), "cu_seqlens": ((9,), "i32"),
            "dy_i": ((28672, 6144), "bf16"), "dy_t": ((4096, 6144), "bf16"),
        },
        min_y_cos=0.98, min_g_cos=0.88, min_speedup=1.35, bench_iters=3,
    ))

    # 10. MiniMaxAI/MiniMax-H3 (3D Video DiT — Odd Non-Pow2 Dh=96 + Bidirectional + AdaLN + Native FP8, B=8 x 4096)
    specs.append(ArchSpec(
        name="10_minimax_h3_3d_dit_dh96_fp8",
        category="real",
        tier="large",
        regime="batch-32k",
        source=textwrap.dedent("""\
            model Arch10MiniMaxH3<T=32768, D=5376, H=56, Dh=96, F=14336>:
                param w_qkv: [3 * H * Dh, D]
                param w_qn:  [Dh] init="ones"
                param w_kn:  [Dh] init="ones"
                param w_o:   [D, H * Dh]
                param w_up:  [F, D]
                param b_up:  [F] init="zeros"
                param w_dn:  [D, F]
                param b_dn:  [D] init="zeros"
                param s1:    [D] init="zeros"
                param sh1:   [D] init="zeros"
                param g1:    [D] init="ones"
                param s2:    [D] init="zeros"
                param sh2:   [D] init="zeros"
                param g2:    [D] init="ones"
                def forward(x: bf16[T, D], pos: i32[T], cu_seqlens: i32[9], dy: bf16[T, D]):
                    h = layernorm(x) * (1.0 + s1) + sh1
                    q, k, v = split(linear(h, w_qkv, precision="fp8"), [H * Dh, H * Dh, H * Dh])
                    q = rmsnorm(q.view(T, H, Dh), w_qn)
                    k = rmsnorm(k.view(T, H, Dh), w_kn)
                    v = v.view(T, H, Dh)
                    q, k = rope(q, k, pos, theta=10000.0)
                    o = attn(q, k, v, causal=false, cu_seqlens=cu_seqlens, precision="nvfp4").view(T, H * Dh)
                    x = x + g1 * linear(o, w_o, precision="fp8")
                    h2 = layernorm(x) * (1.0 + s2) + sh2
                    y = x + g2 * (linear(gelu(linear(h2, w_up, precision="fp8") + b_up), w_dn, precision="fp8") + b_dn)
                    return sum(cast(y * dy, "f32")), y
        """),
        input_specs={
            "x": ((32768, 5376), "bf16"), "pos": ((32768,), "i32"),
            "cu_seqlens": ((9,), "i32"), "dy": ((32768, 5376), "bf16"),
        },
        min_y_cos=0.99, min_g_cos=0.93, min_speedup=1.25, bench_iters=3,
    ))

    # 11. facebook/dinov3-vit7b16 (7B Bidirectional Vision Encoder + LayerNorm(w,b) + LayerScale + 2:4 MXFP8-Sparse, B=8 x 4096)
    specs.append(ArchSpec(
        name="11_dinov3_vit_7b_mxfp8sp",
        category="real",
        tier="large",
        regime="batch-32k",
        source=textwrap.dedent("""\
            model Arch11DINOv3<T=32768, D=4096, H=32, Dh=128, F=8192>:
                param w_ln1: [D] init="ones"
                param b_ln1: [D] init="zeros"
                param w_qkv: [3 * H * Dh, D]
                param b_qkv: [3 * H * Dh] init="zeros"
                param w_o:   [D, H * Dh]
                param b_o:   [D] init="zeros"
                param ls1:   [D] init="ones"
                param w_ln2: [D] init="ones"
                param b_ln2: [D] init="zeros"
                param w_fc1: [F, D]
                param b_fc1: [F] init="zeros"
                param w_fc2: [D, F]
                param b_fc2: [D] init="zeros"
                param ls2:   [D] init="ones"
                def forward(x: bf16[T, D], pos: i32[T], cu_seqlens: i32[9], dy: bf16[T, D]):
                    h = layernorm(x, w_ln1, b_ln1)
                    q, k, v = split(linear(h, w_qkv, precision="mxfp8_sparse") + b_qkv, [H * Dh, H * Dh, H * Dh])
                    q, k = rope(q.view(T, H, Dh), k.view(T, H, Dh), pos, theta=100.0)
                    o = attn(q, k, v.view(T, H, Dh), causal=false, cu_seqlens=cu_seqlens, precision="mxfp8").view(T, H * Dh)
                    x = x + ls1 * (linear(o, w_o, precision="mxfp8_sparse") + b_o)
                    h2 = layernorm(x, w_ln2, b_ln2)
                    y = x + ls2 * (linear(gelu(linear(h2, w_fc1, precision="mxfp8_sparse") + b_fc1), w_fc2, precision="mxfp8_sparse") + b_fc2)
                    return sum(cast(y * dy, "f32")), y
        """),
        input_specs={
            "x": ((32768, 4096), "bf16"), "pos": ((32768,), "i32"),
            "cu_seqlens": ((9,), "i32"), "dy": ((32768, 4096), "bf16"),
        },
        min_y_cos=0.99, min_g_cos=0.95, min_speedup=1.20, bench_iters=3,
    ))

    return specs
