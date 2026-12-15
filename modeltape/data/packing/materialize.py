"""Zero-malloc static-shape bin materialization for modeltape's bin-packer.

Fills caller-owned pre-allocated int32 ring-buffer arrays (`tokens`, `targets`, `pos`, `cu_seqlens`)
with:
- Zero cross-document target leakage (last token of every packed segment always has `ignore_index`).
- Exact SFT alignment: given `loss_mask`, token `i` predicts `tokens[i + 1]` iff `loss_mask[i + 1]`.
- Isolated trailing slack `[used, T)` in `cu_seqlens` whenever `num_docs < max_docs`.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from modeltape.data.packing.pack_types import PackedBatch, PackedDoc


def materialize_packed_bin(
    bin_docs: Sequence[PackedDoc],
    tokens_out: np.ndarray,
    targets_out: np.ndarray,
    pos_out: np.ndarray,
    cu_out: np.ndarray,
    *,
    seq_len: int,
    max_docs: int,
    pad_token_id: int,
    ignore_index: int,
    arange: np.ndarray,
    slot_index: int = -1,
) -> PackedBatch:
    """Materialize `bin_docs` IN-PLACE into pre-allocated int32 arrays (zero per-step malloc!)."""
    cu_out[0] = 0
    off = 0
    num_docs = len(bin_docs)
    num_loss = 0

    for idx, doc in enumerate(bin_docs):
        tok = doc.tokens
        length = int(tok.shape[0])
        end = off + length

        tokens_out[off:end] = tok
        pos_out[off:end] = arange[:length]

        if doc.explicit_targets is not None:
            tgt = doc.explicit_targets
            if length > 1:
                targets_out[off : end - 1] = tgt[: length - 1]
                num_loss += int(np.count_nonzero(tgt[: length - 1] != ignore_index))
            # Enforce zero cross-doc target leak unconditionally at segment end
            targets_out[end - 1] = ignore_index
        elif doc.loss_mask is None:
            # Standard causal pretraining: token i predicts token i+1; last token -> ignore_index
            if length > 1:
                targets_out[off : end - 1] = tok[1:]
                num_loss += length - 1
            targets_out[end - 1] = ignore_index
        else:
            # Exact SFT masking: token i predicts tok[i+1] iff loss_mask[i+1] is True
            if length > 1:
                m_next = doc.loss_mask[1:]
                tgt_slice = targets_out[off : end - 1]
                tgt_slice.fill(ignore_index)
                if m_next.any():
                    tgt_slice[m_next] = tok[1:][m_next]
                    num_loss += int(np.count_nonzero(m_next))
            targets_out[end - 1] = ignore_index

        cu_out[idx + 1] = end
        off = end

    # Trailing slack padding (isolated into its own cu_seqlens segment [off, seq_len) when room permits)
    if off < seq_len:
        slack = seq_len - off
        tokens_out[off:seq_len] = pad_token_id
        targets_out[off:seq_len] = ignore_index
        pos_out[off:seq_len] = arange[:slack]
        if num_docs < max_docs:
            # cu_out[num_docs] == off; [off, seq_len) is an isolated slack segment, rest padded with seq_len
            cu_out[num_docs + 1 :] = seq_len
        else:
            # max_docs == 1 partial bin (only 2 endpoints available): [0, seq_len]
            cu_out[num_docs:] = seq_len
    else:
        # 100% packed bin: cu_out[num_docs] == seq_len; pad remaining unused slots with seq_len
        cu_out[num_docs:] = seq_len

    return PackedBatch(
        tokens_out,
        targets_out,
        pos_out,
        cu_out,
        num_docs=num_docs,
        num_tokens=off,
        num_loss_tokens=num_loss,
        seq_len=seq_len,
        max_docs=max_docs,
        is_gpu=False,
        slot_index=slot_index,
    )
