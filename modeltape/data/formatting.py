"""Batched raw-sample normalization and zero-GIL Rust tokenization into `PackedDoc` lists."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

from modeltape.data.packing.pack_types import PackedDoc
from modeltape.data.sources.source_base import _RawChunk
from modeltape.data.tokenizer import _TokenizerAdapter


class SampleFormatter:
    """Converts `_RawChunk` batches into 1-to-1 `list[PackedDoc | None]` (preserving doc index)."""

    def __init__(
        self,
        tokenizer: _TokenizerAdapter,
        *,
        text_column: str = "text",
        prompt_column: str = "prompt",
        completion_column: str = "completion",
        format_fn: Callable[[Any], Any] | None = None,
        tuple_format: Literal["auto", "prompt_completion", "input_mask"] = "auto",
    ) -> None:
        self._tokenizer = tokenizer
        self.text_column = text_column
        self.prompt_column = prompt_column
        self.completion_column = completion_column
        self.format_fn = format_fn
        self.tuple_format = tuple_format

    def _effective_tuple_mode(self) -> Literal["prompt_completion", "input_mask"]:
        if self.tuple_format == "prompt_completion":
            return "prompt_completion"
        if self.tuple_format == "input_mask":
            return "input_mask"
        return "input_mask" if self.format_fn is not None else "prompt_completion"

    def _handle_dict(
        self,
        sample: dict[str, Any],
        idx: int,
        out: list[PackedDoc | None],
        text_positions: list[int],
        text_strs: list[str],
        sft_positions: list[int],
        sft_prompts: list[str],
        sft_completions: list[str],
    ) -> None:
        tok = self._tokenizer
        if "input_ids" in sample:
            ids = sample["input_ids"]
            if len(ids) > 0:
                out[idx] = PackedDoc(
                    tokens=ids,
                    loss_mask=sample.get("loss_mask"),
                    explicit_targets=sample.get("targets"),
                )
        elif "tokens" in sample:
            ids = sample["tokens"]
            if len(ids) > 0:
                out[idx] = PackedDoc(
                    tokens=ids,
                    loss_mask=sample.get("loss_mask"),
                    explicit_targets=sample.get("targets"),
                )
        elif "prompt_ids" in sample and "completion_ids" in sample:
            doc = tok.build_sft_doc(sample["prompt_ids"], sample["completion_ids"], from_text=False)
            if doc.length > 0:
                out[idx] = doc
        elif self.prompt_column in sample and self.completion_column in sample:
            p_val, c_val = sample[self.prompt_column], sample[self.completion_column]
            if isinstance(p_val, str) and isinstance(c_val, str):
                sft_positions.append(idx)
                sft_prompts.append(p_val)
                sft_completions.append(c_val)
            else:
                doc = tok.build_sft_doc(p_val, c_val, from_text=False)
                if doc.length > 0:
                    out[idx] = doc
        elif self.text_column in sample:
            val = sample[self.text_column]
            if isinstance(val, str):
                if val:
                    text_positions.append(idx)
                    text_strs.append(val)
            elif val is not None and len(val) > 0:
                arr = tok.finalize_pretrain_ids(val, from_text=False)
                if arr.size > 0:
                    out[idx] = PackedDoc(tokens=arr)
        else:
            raise KeyError(
                f"Sample dict keys {sorted(sample.keys())} do not match text_column={self.text_column!r}, "
                f"({self.prompt_column!r}, {self.completion_column!r}), 'input_ids', or 'prompt_ids'. "
                f"Pass a custom `format_fn` to handle arbitrary schemas."
            )

    def _encode_pending_texts(
        self,
        out: list[PackedDoc | None],
        text_positions: list[int],
        text_strs: list[str],
        sft_positions: list[int],
        sft_prompts: list[str],
        sft_completions: list[str],
    ) -> None:
        tok = self._tokenizer
        # Single batched Rust encode_batch_fast for all raw texts in this chunk
        if text_strs:
            encoded = tok.encode_batch(text_strs)
            for idx_i, ids in zip(text_positions, encoded):
                arr = tok.finalize_pretrain_ids(ids, from_text=True)
                if arr.size > 0:
                    out[idx_i] = PackedDoc(tokens=arr)

        # Single batched Rust encode_batch_fast for all SFT (prompt, completion) string pairs
        if sft_prompts:
            enc_p = tok.encode_batch(sft_prompts, add_special_tokens=tok.add_special_tokens)
            # Never add BOS/special prefix to completion so there is zero double-BOS leakage
            enc_c = tok.encode_batch(sft_completions, add_special_tokens=False)
            for k in range(len(sft_prompts)):
                doc = tok.build_sft_doc(enc_p[k], enc_c[k], from_text=True)
                if doc.length > 0:
                    out[sft_positions[k]] = doc

    def chunk_to_docs(self, chunk: _RawChunk) -> list[PackedDoc | None]:
        """Convert a chunk of raw samples into a 1-to-1 list of PackedDoc | None (preserving doc index)."""
        items = chunk.items
        if not items:
            return []

        tok = self._tokenizer

        # Ultra-fast path 1: pre-tokenized int32 arrays from .bin mmap
        if chunk.is_pretokenized_batch and self.format_fn is None:
            return [
                PackedDoc(tokens=tok.finalize_pretrain_ids(a, from_text=False)) if len(a) > 0 else None
                for a in items
            ]

        # Ultra-fast path 2: uniform plain text batch straight into Rust encode_batch_fast
        if chunk.is_plain_text_batch and self.format_fn is None:
            valid_pos: list[int] = []
            valid_texts: list[str] = []
            for i, s in enumerate(items):
                if isinstance(s, str) and s:
                    valid_pos.append(i)
                    valid_texts.append(s)
            out: list[PackedDoc | None] = [None] * len(items)
            if valid_texts:
                encoded = tok.encode_batch(valid_texts)
                for idx_i, ids in zip(valid_pos, encoded):
                    arr = tok.finalize_pretrain_ids(ids, from_text=True)
                    if arr.size > 0:
                        out[idx_i] = PackedDoc(tokens=arr)
            return out

        # General path: apply optional format_fn and group texts/SFT-text-pairs for batched Rust encode
        out = [None] * len(items)
        text_positions: list[int] = []
        text_strs: list[str] = []
        sft_positions: list[int] = []
        sft_prompts: list[str] = []
        sft_completions: list[str] = []
        tmode = self._effective_tuple_mode()

        for i, raw in enumerate(items):
            sample = self.format_fn(raw) if self.format_fn is not None else raw
            if sample is None:
                continue
            if isinstance(sample, PackedDoc):
                if sample.length > 0:
                    out[i] = sample
                continue
            if isinstance(sample, str):
                if sample:
                    text_positions.append(i)
                    text_strs.append(sample)
                continue
            if isinstance(sample, dict):
                self._handle_dict(
                    sample, i, out, text_positions, text_strs, sft_positions, sft_prompts, sft_completions
                )
                continue
            if isinstance(sample, tuple) and len(sample) == 2:
                a, b = sample
                if isinstance(a, str) and isinstance(b, str):
                    sft_positions.append(i)
                    sft_prompts.append(a)
                    sft_completions.append(b)
                elif tmode == "input_mask":
                    if len(a) > 0:
                        out[i] = PackedDoc(tokens=a, loss_mask=b)
                else:
                    doc = tok.build_sft_doc(a, b, from_text=False)
                    if doc.length > 0:
                        out[i] = doc
                continue

            # Pre-tokenized 1D sequence / numpy array
            arr = tok.finalize_pretrain_ids(sample, from_text=False)
            if arr.size > 0:
                out[i] = PackedDoc(tokens=arr)

        self._encode_pending_texts(out, text_positions, text_strs, sft_positions, sft_prompts, sft_completions)
        return out
