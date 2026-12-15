// DeepSeek-V4 in modeltape (.tape):
// Asymmetric MLA (D_nope=128 + D_rope=64 -> D_k=192, D_v=128) + DSA Lightning Sparse Indexer
// + mHC (N_streams=4 Sinkhorn doubly-stochastic hyper-connections) + Top-K MoE + Engram.

block DeepSeekV4Layer<D=4096, N_STR=4, H=32, D_NOPE=128, D_ROPE=64, D_V=128, D_C=512, H_IDX=4, D_IDX=64, TOP_K=2048, E=64, K_TOP=6, H_E=1536>:
    param w_n1:     [D] init="ones"
    param w_q_nope: [H * D_NOPE, D]
    param w_q_rope: [H * D_ROPE, D]
    param w_kv_c:   [D_C, D]
    param w_k_nope: [H * D_NOPE, D_C]
    param w_k_rope: [H * D_ROPE, D_C]
    param w_v_up:   [H * D_V, D_C]
    param w_iq:     [H_IDX * D_IDX, D]
    param w_ik:     [D_IDX, D]
    param w_o:      [D, H * D_V]
    param mhc_a_m:  [N_STR, N_STR] init="eye"
    param mhc_a_o:  [N_STR] init="zeros"

    param w_n2:     [D] init="ones"
    param w_rtr:    [E, D]
    param w_eg:     [E, H_E, D]
    param w_eu:     [E, H_E, D]
    param w_ed:     [E, D, H_E]
    param mhc_f_m:  [N_STR, N_STR] init="eye"
    param mhc_f_o:  [N_STR] init="zeros"

    def forward(streams: [T, N_STR, D], pos: i32[T]) -> [T, N_STR, D]:
        // Read primary residual stream 0 -> MLA + DSA sparse attention -> mHC Sinkhorn update
        x0 = streams[:, 0, :].view(T, D)
        h = rmsnorm(x0, w_n1)

        idx = sparse_index(linear(h, w_iq).view(T, H_IDX, D_IDX), linear(h, w_ik), top_k=TOP_K)
        q_nope = linear(h, w_q_nope).view(T, H, D_NOPE)
        q_rope = rope(linear(h, w_q_rope).view(T, H, D_ROPE), pos, theta=10000.0)
        q = concat(q_nope, q_rope, dim=-1)

        c_kv = linear(h, w_kv_c)
        k_nope = linear(c_kv, w_k_nope).view(T, H, D_NOPE)
        k_rope = rope(linear(c_kv, w_k_rope).view(T, H, D_ROPE), pos, theta=10000.0)
        k = concat(k_nope, k_rope, dim=-1)
        v = linear(c_kv, w_v_up).view(T, H, D_V)

        o = attn(q, k, v, causal=true, indices=idx).view(T, H * D_V)
        streams = mhc(streams, linear(o, w_o), mhc_a_m, mhc_a_o, iters=4)

        // FFN MoE branch -> mHC Sinkhorn update
        x1 = streams[:, 0, :].view(T, D)
        h2 = rmsnorm(x1, w_n2)
        ffn = moe(h2, w_rtr, w_eg, w_eu, w_ed, top_k=K_TOP, norm_topk=true)
        return mhc(streams, ffn, mhc_f_m, mhc_f_o, iters=4)


model DeepSeekV4<L=24, V=129280, D=4096, N_STR=4, H=32, D_NOPE=128, D_ROPE=64, D_V=128, D_C=512, H_IDX=4, D_IDX=64, TOP_K=2048, E=64, K_TOP=6, H_E=1536, N_ENG=65536, D_ENG=256, T=4096>:
    param w_tok:     [V, D]
    param w_expand:  [N_STR * D, D]
    param w_eng_tbl: [N_ENG, D_ENG]
    param w_eng_k:   [D, D_ENG]
    param w_eng_v:   [D, D_ENG]
    param w_out:     [D] init="ones"
    param w_lm:      [V, D]

    layers = [
        DeepSeekV4Layer<D=D, N_STR=N_STR, H=H, D_NOPE=D_NOPE, D_ROPE=D_ROPE, D_V=D_V, D_C=D_C, H_IDX=H_IDX, D_IDX=D_IDX, TOP_K=TOP_K, E=E, K_TOP=K_TOP, H_E=H_E>()
        for _ in 0..L
    ]

    def forward(tokens: i32[T], targets: i32[T], pos: i32[T]) -> f32[]:
        x = embed(tokens, w_tok)
        x = engram(x, tokens, w_eng_tbl, w_eng_k, w_eng_v, n_hashes=4)
        streams = linear(x, w_expand).view(T, N_STR, D)
        @recompute
        for layer in layers:
            streams = layer(streams, pos)
        x_final = rmsnorm(streams[:, 0, :].view(T, D), w_out)
        return ce(x_final, w_lm, targets)
