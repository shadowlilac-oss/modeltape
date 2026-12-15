"""Zero-GIL Rust batch tokenizer adapter for modeltape (20-core Grace ARM parallelism, no fork)."""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np

from modeltape.data.packing.pack_types import PackedDoc


class _TokenizerAdapter:
    """Unified zero-GIL batch tokenizer wrapping Rust `tokenizers.Tokenizer`, HF fast tokenizers, or callables."""

    def __init__(
        self,
        tokenizer: Any,
        *,
        add_special_tokens: bool = False,
        add_bos: bool = False,
        add_eos: bool | None = None,
        bos_token_id: int | None = None,
        eos_token_id: int | None = None,
        num_workers: int = 8,
    ) -> None:
        self.raw_tokenizer = tokenizer
        self.rust_tokenizer: Any = None
        self.use_encode_batch_fast = False
        self.add_special_tokens = bool(add_special_tokens)
        self.add_bos = bool(add_bos)
        self.add_eos_setting = add_eos  # None => auto True for text, False for pre-tokenized IDs
        self.num_workers = max(1, int(num_workers))
        self._pool: ThreadPoolExecutor | None = None

        if tokenizer is not None:
            # Unwrap HF PreTrainedTokenizerFast -> Rust tokenizers.Tokenizer to bypass Python wrapper
            inner = getattr(tokenizer, "_tokenizer", None)
            if inner is None:
                inner = getattr(tokenizer, "backend_tokenizer", None)
            cand = inner if inner is not None else tokenizer
            if hasattr(cand, "encode_batch_fast") or (
                hasattr(cand, "encode_batch") and type(cand).__module__.startswith("tokenizers")
            ):
                os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")
                self.rust_tokenizer = cand
                self.use_encode_batch_fast = hasattr(cand, "encode_batch_fast")

        self.bos_token_id = self._resolve_special_id(
            bos_token_id,
            ("bos_token_id",),
            ("<s>", "<|begin_of_text|>", "<bos>", "<|startoftext|>"),
        )
        self.eos_token_id = self._resolve_special_id(
            eos_token_id,
            ("eos_token_id",),
            ("</s>", "<|end_of_text|>", "<|endoftext|>", "<eos>", "<|im_end|>"),
        )

    def _resolve_special_id(
        self,
        explicit: int | None,
        attr_names: tuple[str, ...],
        token_names: tuple[str, ...],
    ) -> int | None:
        if explicit is not None:
            return int(explicit)
        if self.raw_tokenizer is None:
            return None
        for attr in attr_names:
            val = getattr(self.raw_tokenizer, attr, None)
            if isinstance(val, int) and val >= 0:
                return int(val)
        tok_to_id = getattr(self.rust_tokenizer or self.raw_tokenizer, "token_to_id", None)
        if callable(tok_to_id):
            for name in token_names:
                tid = tok_to_id(name)
                if isinstance(tid, int) and tid >= 0:
                    return int(tid)
        return None

    @property
    def is_rust(self) -> bool:
        return self.rust_tokenizer is not None

    def _get_pool(self) -> ThreadPoolExecutor:
        if self._pool is None:
            self._pool = ThreadPoolExecutor(max_workers=self.num_workers, thread_name_prefix="mt-tok")
        return self._pool

    def encode_batch(self, texts: list[str], *, add_special_tokens: bool | None = None) -> list[list[int]]:
        if not texts:
            return []
        if self.raw_tokenizer is None:
            raise ValueError("Received raw text samples but `tokenizer=None` was passed to PackedDataLoader.")
        add_sp = self.add_special_tokens if add_special_tokens is None else bool(add_special_tokens)

        if self.rust_tokenizer is not None:
            if self.use_encode_batch_fast:
                encs = self.rust_tokenizer.encode_batch_fast(texts, add_special_tokens=add_sp)
            else:
                encs = self.rust_tokenizer.encode_batch(texts, add_special_tokens=add_sp)
            return [e.ids for e in encs]

        # Generic Python batch or single-string tokenizer -> parallelized with threads (NO fork)
        if hasattr(self.raw_tokenizer, "encode_batch"):
            encs = self.raw_tokenizer.encode_batch(texts)
            return [e.ids if hasattr(e, "ids") else list(e) for e in encs]

        def _enc_one(s: str) -> list[int]:
            if hasattr(self.raw_tokenizer, "encode"):
                try:
                    out = self.raw_tokenizer.encode(s, add_special_tokens=add_sp)
                except TypeError:
                    out = self.raw_tokenizer.encode(s)
                return list(out.ids) if hasattr(out, "ids") else list(out)
            out = self.raw_tokenizer(s)
            if isinstance(out, dict) and "input_ids" in out:
                return list(out["input_ids"])
            return list(out)

        if len(texts) <= 4 or self.num_workers <= 1:
            return [_enc_one(t) for t in texts]
        return list(self._get_pool().map(_enc_one, texts))

    def finalize_pretrain_ids(self, ids: Any, *, from_text: bool) -> np.ndarray:
        want_bos = from_text and self.add_bos and self.bos_token_id is not None
        want_eos = (self.add_eos_setting is True) or (self.add_eos_setting is None and from_text)
        want_eos = want_eos and self.eos_token_id is not None

        # Fast path for Python list[int] straight out of Rust `encode_batch_fast`: single allocation
        if isinstance(ids, list):
            n = len(ids)
            need_bos = want_bos and (n == 0 or ids[0] != self.bos_token_id)
            need_eos = want_eos and (n == 0 or ids[-1] != self.eos_token_id)
            if need_bos or need_eos:
                if need_bos and need_eos:
                    out = np.empty(n + 2, dtype=np.int32)
                    out[0] = self.bos_token_id  # type: ignore[assignment]
                    out[1 : n + 1] = ids
                    out[-1] = self.eos_token_id  # type: ignore[assignment]
                    return out
                if need_eos:
                    if from_text:
                        ids.append(self.eos_token_id)  # type: ignore[arg-type]
                        return np.asarray(ids, dtype=np.int32)
                    out = np.empty(n + 1, dtype=np.int32)
                    out[:n] = ids
                    out[n] = self.eos_token_id  # type: ignore[assignment]
                    return out
                out = np.empty(n + 1, dtype=np.int32)
                out[0] = self.bos_token_id  # type: ignore[assignment]
                out[1:] = ids
                return out
            return np.asarray(ids, dtype=np.int32)

        # Fast path for already-contiguous int32 numpy array (e.g. from PreTokenizedBinDataset)
        if isinstance(ids, np.ndarray) and ids.dtype == np.int32 and ids.ndim == 1 and ids.flags.c_contiguous:
            arr = ids
        else:
            arr = np.asarray(ids, dtype=np.int32).reshape(-1)
            if not arr.flags.c_contiguous:
                arr = np.ascontiguousarray(arr, dtype=np.int32)

        need_bos = want_bos and (arr.size == 0 or int(arr[0]) != self.bos_token_id)
        need_eos = want_eos and (arr.size == 0 or int(arr[-1]) != self.eos_token_id)
        if not need_bos and not need_eos:
            return arr
        out = np.empty(arr.size + (1 if need_bos else 0) + (1 if need_eos else 0), dtype=np.int32)
        off = 0
        if need_bos:
            out[0] = self.bos_token_id  # type: ignore[assignment]
            off = 1
        out[off : off + arr.size] = arr
        if need_eos:
            out[-1] = self.eos_token_id  # type: ignore[assignment]
        return out

    def build_sft_doc(self, prompt_ids: Any, completion_ids: Any, *, from_text: bool) -> PackedDoc:
        p = np.asarray(prompt_ids, dtype=np.int32).reshape(-1)
        c = np.asarray(completion_ids, dtype=np.int32).reshape(-1)
        need_bos = from_text and self.add_bos and self.bos_token_id is not None and (
            p.size == 0 or int(p[0]) != self.bos_token_id
        )
        want_eos = (self.add_eos_setting is True) or (self.add_eos_setting is None and from_text)
        need_eos = want_eos and self.eos_token_id is not None and (
            c.size == 0 or int(c[-1]) != self.eos_token_id
        )
        p_len = p.size + (1 if need_bos else 0)
        c_len = c.size + (1 if need_eos else 0)
        total = p_len + c_len
        tokens = np.empty(total, dtype=np.int32)
        mask = np.zeros(total, dtype=np.bool_)
        off = 0
        if need_bos:
            tokens[0] = self.bos_token_id  # type: ignore[assignment]
            off = 1
        if p.size > 0:
            tokens[off : off + p.size] = p
        c_start = p_len
        if c.size > 0:
            tokens[c_start : c_start + c.size] = c
        if need_eos:
            tokens[-1] = self.eos_token_id  # type: ignore[assignment]
        if c_len > 0:
            mask[c_start:] = True
        return PackedDoc(tokens=tokens, loss_mask=mask)

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=False)
            self._pool = None
