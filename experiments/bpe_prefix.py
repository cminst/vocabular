"""Build a standalone BPE tokenizer from a merge-list prefix."""

from __future__ import annotations

import json
from pathlib import Path


def prefix_tokenizer_json(source_path: Path, vocab_size: int) -> str:
    source = json.loads(source_path.read_text(encoding="utf-8"))
    model = source.get("model", {})
    if model.get("type") != "BPE":
        raise ValueError(f"source tokenizer is not BPE: {source_path}")
    vocab = model.get("vocab")
    merges = model.get("merges")
    if not isinstance(vocab, dict) or not isinstance(merges, list):
        raise ValueError(f"source tokenizer has an invalid BPE model: {source_path}")

    full_vocab_size = len(vocab)
    base_vocab_size = full_vocab_size - len(merges)
    if not 0 < base_vocab_size <= vocab_size <= full_vocab_size:
        raise ValueError(
            f"vocab size must be between {base_vocab_size:,} and {full_vocab_size:,}"
        )
    if set(vocab.values()) != set(range(full_vocab_size)):
        raise ValueError("BPE vocabulary IDs must be contiguous from zero")

    merge_count = vocab_size - base_vocab_size
    source["model"]["vocab"] = {
        token: token_id for token, token_id in vocab.items() if token_id < vocab_size
    }
    source["model"]["merges"] = merges[:merge_count]
    return json.dumps(source)
