// Kimi K3 in modeltape (.tape):
// 3:1 KDA (per-key-dim decay + CausalConv1d+SiLU + RMSNormGated) + Asymmetric MLA
// + Aux-Loss-Free Top-K MoE (sigmoid + complementary seq balance loss) + Block AttnRes.
// Set BIAS_GAMMA=0.001 during pretraining (0.0 for cooldown/SFT/deterministic replay) and MAX_DOCS>0 for packed sequences.

block KDAMoELayer<D=4096, H_k=16, H_v=32, Dh=128, K_conv=4, E=64, K_top=6, H_e=1536, BIAS_GAMMA=0.0>:
    param w_n1:    [D] init="ones"
    param w_qkv:   [H_k * Dh + H_k * Dh + H_v * Dh, D]
    param w_conv:  [H_k * Dh + H_k * Dh + H_v * Dh, K_conv]
    param w_g_kda: [H_v * Dh, D]
    param w_beta:  [H_v, D]
    param w_z:     [H_v * Dh, D]
    param w_onorm: [Dh] init="ones"
    param w_o:     [D, H_v * Dh]

    param w_n2:    [D] init="ones"
    param w_rtr:   [E, D]
    buffer b_rtr:  f32[E] init="zeros"
    param w_eg:    [E, H_e, D]
    param w_eu:    [E, H_e, D]
    param w_ed:    [E, D, H_e]
    param w_ar_q:  [D]

    def forward(x: [T, D], bank: [T, D], pos: i32[T], cu_seqlens = none) -> ([T, D], f32[]):
        h = rmsnorm(x, w_n1)
        qkv = silu(conv1d(linear(h, w_qkv), w_conv, cu_seqlens=cu_seqlens))
        q, k, v = split(qkv, [H_k * Dh, H_k * Dh, H_v * Dh])
        g = -exp(linear(h, w_g_kda).view(T, H_v, Dh))
        beta = sigmoid(linear(h, w_beta))
        o = kda(q.view(T, H_k, Dh), k.view(T, H_k, Dh), v.view(T, H_v, Dh), g, beta, l2norm=true, cu_seqlens=cu_seqlens)
        z = linear(h, w_z).view(T, H_v, Dh)
        o = (rmsnorm(o, w_onorm) * silu(z)).view(T, H_v * Dh)
        x = x + linear(o, w_o)
        x = attn_res(x, bank, w_ar_q)

        h = rmsnorm(x, w_n2)
        ffn, l_lb, l_rz = moe(h, w_rtr, w_eg, w_eu, w_ed, top_k=K_top, norm_topk=true, routing="sigmoid", bias=b_rtr, bias_gamma=BIAS_GAMMA, aux_mode="seq", cu_seqlens=cu_seqlens, return_aux=true)
        return x + ffn, 0.0001 * l_lb


block MLAMoELayer<D=4096, H=32, D_NOPE=128, D_ROPE=64, D_V=128, D_C=512, E=64, K_top=6, H_e=1536, BIAS_GAMMA=0.0>:
    param w_n1:     [D] init="ones"
    param w_q_nope: [H * D_NOPE, D]
    param w_q_rope: [H * D_ROPE, D]
    param w_kv_c:   [D_C, D]
    param w_k_nope: [H * D_NOPE, D_C]
    param w_k_rope: [H * D_ROPE, D_C]
    param w_v_up:   [H * D_V, D_C]
    param w_o:      [D, H * D_V]

    param w_n2:     [D] init="ones"
    param w_rtr:    [E, D]
    buffer b_rtr:   f32[E] init="zeros"
    param w_eg:     [E, H_e, D]
    param w_eu:     [E, H_e, D]
    param w_ed:     [E, D, H_e]
    param w_ar_q:   [D]

    def forward(x: [T, D], bank: [T, D], pos: i32[T], cu_seqlens = none) -> ([T, D], f32[]):
        h = rmsnorm(x, w_n1)
        q_nope = linear(h, w_q_nope).view(T, H, D_NOPE)
        q_rope = rope(linear(h, w_q_rope).view(T, H, D_ROPE), pos, theta=10000.0)
        q = concat(q_nope, q_rope, dim=-1)

        c_kv = linear(h, w_kv_c)
        k_nope = linear(c_kv, w_k_nope).view(T, H, D_NOPE)
        k_rope = rope(linear(c_kv, w_k_rope).view(T, H, D_ROPE), pos, theta=10000.0)
        k = concat(k_nope, k_rope, dim=-1)
        v = linear(c_kv, w_v_up).view(T, H, D_V)

        o = attn(q, k, v, causal=true, cu_seqlens=cu_seqlens).view(T, H * D_V)
        x = x + linear(o, w_o)
        x = attn_res(x, bank, w_ar_q)

        h = rmsnorm(x, w_n2)
        ffn, l_lb, l_rz = moe(h, w_rtr, w_eg, w_eu, w_ed, top_k=K_top, norm_topk=true, routing="sigmoid", bias=b_rtr, bias_gamma=BIAS_GAMMA, aux_mode="seq", cu_seqlens=cu_seqlens, return_aux=true)
        return x + ffn, 0.0001 * l_lb


model KimiK3<L=32, V=163840, D=4096, H=32, H_kv=16, H_v=32, Dh=128, D_NOPE=128, D_ROPE=64, D_V=128, D_C=512, E=64, K_top=6, H_e=1536, T=4096, MAX_DOCS=0, BIAS_GAMMA=0.0>:
    param w_tok: [V, D]
    param w_out: [D] init="ones"
    param w_lm:  [V, D]

    layers = [
        MLAMoELayer<D=D, H=H, D_NOPE=D_NOPE, D_ROPE=D_ROPE, D_V=D_V, D_C=D_C, E=E, K_top=K_top, H_e=H_e, BIAS_GAMMA=BIAS_GAMMA>()
        if (i % 4 == 3)
        else KDAMoELayer<D=D, H_k=H_kv, H_v=H_v, Dh=Dh, E=E, K_top=K_top, H_e=H_e, BIAS_GAMMA=BIAS_GAMMA>()
        for i in 0..L
    ]

    def forward(tokens: i32[T], targets: i32[T], pos: i32[T], cu_seqlens: i32[MAX_DOCS + 1 if MAX_DOCS > 0 else 0] = none) -> f32[]:
        x = embed(tokens, w_tok)
        bank = x
        aux_loss = 0.0
        @recompute
        for idx, layer in enumerate(layers):
            x, l_aux = layer(x, bank, pos, cu_seqlens)
            aux_loss += l_aux
            if idx % 4 == 3:
                bank = x
        x = rmsnorm(x, w_out)
        return ce(x, w_lm, targets, cu_seqlens=cu_seqlens) + aux_loss / L
