// Gemma 4 in modeltape (.tape):
// Sandwich RMSNorm (pre + post norm on both Attn and FFN), alternating SWA / Full Attention,
// QK-Norm + RoPE, Attention & Final Logit Softcapping, PLE (Per-Layer Embeddings), and GeGLU.

block Gemma4Layer<D=3840, V=262144, D_PLE=256, H=16, H_kv=8, Dh=256, F=15360, WIN=1024, SOFTCAP=50.0>:
    param w_pre_a:   [D] init="ones"
    param w_post_a:  [D] init="ones"
    param w_q:       [H * Dh, D]
    param w_k:       [H_kv * Dh, D]
    param w_v:       [H_kv * Dh, D]
    param w_qn:      [Dh] init="ones"
    param w_kn:      [Dh] init="ones"
    param w_o:       [D, H * Dh]

    param w_pre_f:   [D] init="ones"
    param w_post_f:  [D] init="ones"
    param w_gate:    [F, D]
    param w_up:      [F, D]
    param w_down:    [D, F]

    param w_ple:     [V, D_PLE]
    param w_ple_g:   [D_PLE, D]
    param w_ple_p:   [D, D_PLE]

    def forward(x: [T, D], tokens: i32[T], pos: i32[T], cu_seqlens = none) -> [T, D]:
        h = rmsnorm(x, w_pre_a)
        q = rmsnorm(linear(h, w_q).view(T, H, Dh), w_qn)
        k = rmsnorm(linear(h, w_k).view(T, H_kv, Dh), w_kn)
        v = linear(h, w_v).view(T, H_kv, Dh)
        q, k = rope(q, k, pos, theta=1000000.0)
        o = attn(q, k, v, causal=true, window=WIN, softcap=SOFTCAP, cu_seqlens=cu_seqlens).view(T, H * Dh)
        // Post-Attention Sandwich RMSNorm!
        x = x + rmsnorm(linear(o, w_o), w_post_a)

        h = rmsnorm(x, w_pre_f)
        ffn = linear(gelu(linear(h, w_gate)) * linear(h, w_up), w_down)
        // Post-FFN Sandwich RMSNorm!
        x = x + rmsnorm(ffn, w_post_f)

        // Per-Layer Embedding residual modulation
        return ple(x, tokens, w_ple, w_ple_g, w_ple_p)


model Gemma4<L=32, V=262144, D=3840, D_PLE=256, H=16, H_kv=8, Dh=256, F=15360, SWA_WIN=1024, T=4096, MAX_DOCS=0>:
    param w_tok: [V, D]
    param w_out: [D] init="ones"

    // 5:1 alternating Sliding-Window (WIN=SWA_WIN) and Global Full Attention (WIN=0)
    layers = [
        Gemma4Layer<D=D, V=V, D_PLE=D_PLE, H=H, H_kv=H_kv, Dh=Dh, F=F, WIN=0>()
        if (i % 6 == 5)
        else Gemma4Layer<D=D, V=V, D_PLE=D_PLE, H=H, H_kv=H_kv, Dh=Dh, F=F, WIN=SWA_WIN>()
        for i in 0..L
    ]

    def forward(tokens: i32[T], targets: i32[T], pos: i32[T], cu_seqlens: i32[MAX_DOCS + 1 if MAX_DOCS > 0 else 0] = none) -> f32[]:
        x = embed(tokens, w_tok)
        @recompute
        for layer in layers:
            x = layer(x, tokens, pos, cu_seqlens)
        x = rmsnorm(x, w_out)
        // Tied w_tok head + final logit softcap=30.0
        return ce(x, w_tok, targets, softcap=30.0, cu_seqlens=cu_seqlens)
