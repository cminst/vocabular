"""Audit mixed-tokenizer next-token supervision on cached FineWeb documents."""

import json
import random
from functools import lru_cache
from pathlib import Path

from tokenizers import Tokenizer

from experiments.bpe_prefix import prefix_tokenizer_json
from experiments.qwen_compression import MODEL, REVISION, tokenizer_path


@lru_cache(maxsize=1)
def byte_decoder() -> dict[str, int]:
    """Reverse the GPT-2 byte-to-Unicode alphabet used by Qwen's BPE."""
    direct = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    remaining = [value for value in range(256) if value not in direct]
    return {chr(code): value for value, code in zip(
        direct + remaining, direct + list(range(256, 256 + len(remaining)))
    )}


def encode_with_boundaries(tokenizer: Tokenizer, text: str, specials: set[str]):
    """Return token IDs and exact byte endpoints, verifying reconstruction."""
    decoder = byte_decoder()
    encoding = tokenizer.encode(text, add_special_tokens=False)
    parts = []
    for token in encoding.tokens:
        parts.append(token.encode("utf-8") if token in specials else bytes(decoder[c] for c in token))
    if b"".join(parts) != text.encode("utf-8"):
        raise ValueError("token bytes do not reconstruct the original text")
    ends = []
    position = 0
    for part in parts:
        position += len(part)
        ends.append(position)
    return encoding.ids, ends


def boundaries(tokenizer: Tokenizer, text: str, specials: set[str]) -> list[int]:
    return encode_with_boundaries(tokenizer, text, specials)[1]


def make_labels(small_ids, small_ends, large_ends, suffix_ids):
    """Build one small-vocab label per mixed input, masking unavailable positions."""
    after_boundary = {end: small_ids[index + 1]
                      for index, end in enumerate(small_ends[:-1])}
    prefix_labels = [after_boundary.get(end) for end in large_ends[:-1]]
    prefix_labels.append(suffix_ids[0] if suffix_ids else None)
    return prefix_labels + suffix_ids[1:] + ([None] if suffix_ids else [])


def check_prefix_labels(labels, large_ends, prefix, suffix, tokenizer, specials, cache):
    """Verify each constructed label's bytes start exactly at its input boundary."""
    raw = (prefix + suffix).encode("utf-8")
    prefix_length = len(prefix.encode("utf-8"))
    for position, (end, token_id) in enumerate(zip(large_ends, labels)):
        if token_id is None:
            continue
        if token_id not in cache:
            token = tokenizer.id_to_token(token_id)
            if token is None:
                raise ValueError(f"label ID {token_id} is not in the 16k tokenizer")
            cache[token_id] = (token.encode("utf-8") if token in specials else
                               bytes(byte_decoder()[c] for c in token))
        token_bytes = cache[token_id]
        if not token_bytes or raw[end:end + len(token_bytes)] != token_bytes:
            raise ValueError(f"label does not match text after byte {end}")
        if position < len(large_ends) - 1 and end + len(token_bytes) > prefix_length:
            raise ValueError("an internal prefix label crosses the cut")


def sample_documents(path: Path, count: int, rng: random.Random) -> tuple[list[str], int]:
    """Uniformly sample nonempty documents using reservoir sampling."""
    sample = []
    seen = 0
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            text = json.loads(line)["text"]
            if len(text) < 2:
                continue
            seen += 1
            if len(sample) < count:
                sample.append(text)
            else:
                index = rng.randrange(seen)
                if index < count:
                    sample[index] = text
    if len(sample) < count:
        raise ValueError(f"only {len(sample)} usable documents found, requested {count}")
    return sample, seen


def audit(texts: list[str], source: Path, seed: int, fractions=(0.25, 0.50, 0.75)) -> dict:
    data = json.loads(source.read_text(encoding="utf-8"))
    specials = {item["content"] for item in data["added_tokens"]}
    small = Tokenizer.from_str(prefix_tokenizer_json(source, 16_000))
    large = Tokenizer.from_str(prefix_tokenizer_json(source, 150_000))
    rng = random.Random(seed)
    label_bytes = {}
    results = []
    for fraction in fractions:
        if not 0.05 <= fraction <= 1.0:
            raise ValueError("prefix fractions must be between 0.05 and 1.0")
        totals = dict(documents=0, prefix_small_tokens=0, prefix_large_tokens=0,
                      continuation_tokens=0, baseline_targets=0, continuation_targets=0,
                      prefix_boundary_targets=0, unaligned_internal_boundaries=0,
                      unaligned_all_boundaries=0, input_utf8_bytes=0,
                      validated_internal_labels=0, validated_transition_labels=0,
                      constructed_continuation_labels=0)
        for text in texts:
            # Jitter the cut by up to 5 percentage points, at a Unicode character boundary.
            if fraction == 1.0:
                cut = len(text)
            else:
                fraction_jittered = fraction + rng.uniform(-0.05, 0.05)
                cut = max(1, min(len(text) - 1, round(len(text) * fraction_jittered)))
            prefix, suffix = text[:cut], text[cut:]
            small_ids, small_ends = encode_with_boundaries(small, prefix, specials)
            large_ends = boundaries(large, prefix, specials)
            suffix_ids, suffix_ends = encode_with_boundaries(small, suffix, specials)
            labels = make_labels(small_ids, small_ends, large_ends, suffix_ids)
            if len(labels) != len(large_ends) + len(suffix_ids):
                raise ValueError("label count does not match mixed input length")
            check_prefix_labels(labels, large_ends, prefix, suffix, small, specials, label_bytes)
            small_set = set(small_ends)
            aligned_internal = sum(end in small_set for end in large_ends[:-1])
            p, l, s = len(small_ends), len(large_ends), len(suffix_ends)
            totals["documents"] += 1
            totals["prefix_small_tokens"] += p
            totals["prefix_large_tokens"] += l
            totals["continuation_tokens"] += s
            totals["baseline_targets"] += p + s - 1
            totals["continuation_targets"] += s
            totals["prefix_boundary_targets"] += s + aligned_internal
            totals["unaligned_internal_boundaries"] += l - 1 - aligned_internal
            totals["unaligned_all_boundaries"] += sum(end not in small_set for end in large_ends)
            totals["input_utf8_bytes"] += len(text.encode("utf-8"))
            totals["validated_internal_labels"] += sum(label is not None for label in labels[:l - 1])
            totals["validated_transition_labels"] += int(bool(suffix_ids))
            totals["constructed_continuation_labels"] += len(labels[l:-1])
        results.append({"nominal_prefix_fraction": fraction, **totals})
        print(f"Completed {fraction:.0%} cuts: {len(texts):,} documents", flush=True)
    return {"tokenizer": MODEL, "revision": REVISION, "small_bpe_vocab": 16_000,
            "large_bpe_vocab": 150_000, "added_special_tokens": len(specials),
            "seed": seed, "sampling": "uniform documents, reservoir sampling",
            "cuts": "uniform jitter ±5 percentage points except at the exact 100% prefix endpoint",
            "results": results}
