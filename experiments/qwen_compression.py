"""Measure Qwen3 BPE prefixes on the cached FineWeb evaluation set."""

import json
from pathlib import Path

from huggingface_hub import hf_hub_download

from experiments.bpe_prefix import prefix_tokenizer_json
from experiments.compression_vs_vocab_size import measure_prefix


MODEL = "Qwen/Qwen3-0.6B"
REVISION = "c916fa4defd319b7d4e4da17604ca7338f4d99f5"
BPE_VOCAB_SIZE = 151_643
ADDED_TOKENS = 26
FULL_TOKEN_COUNT = 221_298_683


def tokenizer_path() -> Path:
    return Path(hf_hub_download(MODEL, "tokenizer.json", revision=REVISION))


def prefix_sizes(step: int) -> list[int]:
    if step <= 0:
        raise ValueError("vocabulary step must be positive")
    return list(range(step, BPE_VOCAB_SIZE, step)) + [BPE_VOCAB_SIZE]


def verify_sample(source: Path, heldout_dir: Path, vocab_size: int) -> None:
    """Compare token counts, including special-token matches, on real documents."""
    import gigatoken as gt
    from tokenizers import Tokenizer

    prefix = prefix_tokenizer_json(source, vocab_size)
    hf = Tokenizer.from_str(prefix)
    giga = gt.Tokenizer.from_json(prefix)
    with (heldout_dir / "heldout.jsonl").open(encoding="utf-8") as stream:
        texts = [json.loads(line)["text"] for _, line in zip(range(256), stream)]
    if not texts:
        raise ValueError("held-out cache has no documents")
    texts += ["literal <|im_start|> and <|endoftext|> special tokens"]
    expected = [len(encoding.ids) for encoding in hf.encode_batch(texts, add_special_tokens=False)]
    actual = [len(giga.encode(text)) for text in texts]
    if actual != expected:
        raise ValueError(f"GigaToken/Hugging Face token counts differ at vocabulary {vocab_size}")


def measure_qwen_prefix(heldout_dir: Path, vocab_size: int) -> dict:
    source = tokenizer_path()
    verify_sample(source, heldout_dir, vocab_size)
    return measure_prefix(source, heldout_dir, vocab_size)


def write_qwen_results(heldout_dir: Path, output_path: Path, step: int, points: list[dict]) -> dict:
    if output_path.exists():
        raise ValueError(f"output already exists: {output_path}")
    metadata = json.loads((heldout_dir / "heldout_meta.json").read_text(encoding="utf-8"))
    if (metadata["dataset"] != "HuggingFaceFW/fineweb"
            or metadata["config"] != "sample-10BT"
            or metadata["skip_bytes_requested"] != 10_000_000_000
            or metadata["cached_utf8_bytes"] != 1_000_000_000):
        raise ValueError("held-out corpus does not match the existing tokenizer comparisons")
    points = sorted(points, key=lambda point: point["vocab_size"])
    if [point["vocab_size"] for point in points] != prefix_sizes(step):
        raise ValueError("prefix results are incomplete")
    if points[-1]["token_count"] != FULL_TOKEN_COUNT:
        raise ValueError(
            f"full Qwen token count differs from previous evaluation: "
            f"{points[-1]['token_count']:,} != {FULL_TOKEN_COUNT:,}"
        )
    result = {
        "source_tokenizer": MODEL,
        "source_revision": REVISION,
        "vocab_size_convention": "BPE vocabulary entries; 26 added special tokens retained",
        "added_tokens": ADDED_TOKENS,
        "heldout_cache": metadata,
        "vocab_step": step,
        "evaluated_utf8_bytes": metadata["cached_utf8_bytes"],
        "evaluated_documents": metadata["cached_documents"],
        "points": points,
    }
    output_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result
