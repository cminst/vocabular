"""Match the instruction-tuned Qwen model using the existing SuperBPE rows."""

from __future__ import annotations

import json
from pathlib import Path
from unicodedata import normalize

from experiments.qwen_cpt_data import digest
from experiments.qwen_superbpe import BASE_MODEL_VOCAB_SIZE, QwenSuperTokenizer
from experiments.qwen_supermerge_rules import complete_pretokens
from experiments.qwen_token_distill import _load_backbone, smoke


INSTRUCT_MODEL = "Qwen/Qwen3.5-2B"
INSTRUCT_REVISION = "15852e8c16360a2fea060d615a32b45270f8a8fc"
INSTRUCT_WEIGHTS = "model.safetensors-00001-of-00001.safetensors"
INSTRUCT_SHA256 = "aa33250c4fc64891ddfaba3a314fd9542ea371843c387178b425fbcc5ed680b1"


def prepare_backbone(output: Path) -> Path:
    """Reuse the pinned local checkpoint or fetch that revision from the Hub."""
    path = output / "backbone" / INSTRUCT_REVISION
    required = {INSTRUCT_WEIGHTS, "model.safetensors.index.json", "config.json",
                "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"}
    if not all((path / name).is_file() for name in required):
        from huggingface_hub import snapshot_download

        snapshot_download(INSTRUCT_MODEL, revision=INSTRUCT_REVISION,
                          local_dir=path, allow_patterns=sorted(required))
    if digest(path / INSTRUCT_WEIGHTS) != INSTRUCT_SHA256:
        raise ValueError("local Instruct weights differ from the pinned Hugging Face revision")
    return path


class InstructPrompts:
    """Render the stock chat template before applying SuperBPE merges."""

    def __init__(self, root: Path, model_path: Path):
        from transformers import AutoTokenizer

        source_path = root / "tokenizer.json"
        source = json.loads(source_path.read_text())
        stock = json.loads((model_path / "tokenizer.json").read_text())
        reference_added = {token["id"]: token for token in source.pop("added_tokens")}
        stock_added = {token["id"]: token for token in stock.pop("added_tokens")}
        for spec in (source, stock):
            spec["model"].setdefault("ignore_merges", False)
        if source != stock or any(stock_added.get(i) != token for i, token in reference_added.items()):
            raise ValueError("Instruct changed the tokenizer used to prepare the distillation data")
        if any(i >= BASE_MODEL_VOCAB_SIZE or i < len(stock["model"]["vocab"]) for i in stock_added):
            raise ValueError("Instruct added-token IDs are outside the expected range")
        self.added_ids = stock_added.keys()
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.super_tokenizer = QwenSuperTokenizer(source_path, root / "model/tokenizer.model")

    def render(self, messages: list[dict], *, thinking: bool = False) -> str:
        rendered = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=thinking,
        )
        return normalize("NFC", rendered)

    def tokenize(self, messages: list[dict], *, thinking: bool = False):
        return self.tokenizer.backend_tokenizer.encode(self.render(messages, thinking=thinking), add_special_tokens=False)

    def merge(self, encoding) -> tuple[list[int], list[int]]:
        original = encoding.ids
        eligible = complete_pretokens(original, encoding.word_ids, self.super_tokenizer.regular_base)
        compressed, ends = self.super_tokenizer.merge_qwen(original, eligible)
        if [i for i in original if i in self.added_ids] != [i for i in compressed if i in self.added_ids]:
            raise ValueError("compressed chat prompt changed an Instruct control token")
        return compressed, ends

    def compress(self, encoding) -> list[int]:
        return self.merge(encoding)[0]

    def encode(self, messages: list[dict], *, thinking: bool = False) -> tuple[list[int], list[int]]:
        encoding = self.tokenize(messages, thinking=thinking)
        return encoding.ids, self.compress(encoding)


def check_training(root: Path, model_path: Path) -> dict:
    prompts = InstructPrompts(root, model_path)
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Find the history of artificial intelligence and summarize it."},
        {"role": "assistant", "content": "I will check.", "tool_calls": [
            {"type": "function", "function": {"name": "lookup", "arguments": {"subject": "AI"}}},
        ]},
        {"role": "tool", "content": "Advances in language modeling and data processing."},
    ]
    counts = {}
    for thinking in (False, True):
        original, compressed = prompts.encode(messages, thinking=thinking)
        expected = prompts.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, enable_thinking=thinking,
        )["input_ids"]
        if expected != original or len(compressed) >= len(original):
            raise ValueError("chat smoke test differs from stock tokenization or fails to compress")
        counts["thinking" if thinking else "non_thinking"] = [len(original), len(compressed)]
    model = _load_backbone(model_path, None)
    if (model.get_input_embeddings().weight.shape[0] != BASE_MODEL_VOCAB_SIZE
        or model.lm_head.weight.shape[0] != BASE_MODEL_VOCAB_SIZE):
        raise ValueError("Instruct model has an unexpected input or output vocabulary")
    result = smoke(root / "source/word.model", root / "model/tokenizer.model", model=model)
    if result["gradient_norm"] <= 0:
        raise ValueError("the added input row received no gradient")
    return {"chat_token_counts": counts, **result}
