"""Generate static phrase embeddings with one order-sensitive Transformer."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
import json

import torch
from torch import nn
from torch.nn import functional as F

from experiments.qwen_supermerge_rules import SupermergeRules


@dataclass(frozen=True)
class MergeConfig:
    input_width: int = 2048
    width: int = 1024
    heads: int = 8
    layers: int = 4
    ffn_width: int = 4096
    rope_theta: float = 10000.0
    output_rms: float = 0.01

    def __post_init__(self):
        if (min(self.input_width, self.width, self.heads, self.layers, self.ffn_width) < 1
                or self.width % self.heads or (self.width // self.heads) % 2
                or not math.isfinite(self.output_rms) or self.output_rms <= 0
                or self.rope_theta <= 1):
            raise ValueError("invalid merge-generator dimensions or initialization")


def rotate(x, cos, sin):
    left, right = x.chunk(2, dim=-1)
    return torch.cat((left * cos - right * sin, right * cos + left * sin), dim=-1)


class MergeBlock(nn.Module):
    """Pre-LayerNorm encoder block with bidirectional local rotary attention."""

    def __init__(self, config: MergeConfig):
        super().__init__()
        self.heads = config.heads
        self.head_width = config.width // config.heads
        self.attention_norm = nn.LayerNorm(config.width)
        self.qkv = nn.Linear(config.width, 3 * config.width)
        self.attention_out = nn.Linear(config.width, config.width)
        self.ffn_norm = nn.LayerNorm(config.width)
        self.ffn = nn.Sequential(nn.Linear(config.width, config.ffn_width), nn.GELU(),
                                 nn.Linear(config.ffn_width, config.width))

    def forward(self, x, valid, cos, sin):
        batch, length, width = x.shape
        qkv = self.qkv(self.attention_norm(x)).reshape(
            batch, length, 3, self.heads, self.head_width).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q, k = rotate(q, cos, sin), rotate(k, cos, sin)
        attention = F.scaled_dot_product_attention(
            q, k, v, attn_mask=valid[:, None, None, :], dropout_p=0.0,
            is_causal=False,
        ).transpose(1, 2).reshape(batch, length, width)
        x = x + self.attention_out(attention)
        return x + self.ffn(self.ffn_norm(x))


class MergeGenerator(nn.Module):
    """A deterministic span-only mapping; no prompt context or token-ID rows."""

    def __init__(self, config: MergeConfig):
        super().__init__()
        self.config = config
        self.input_projection = nn.Linear(config.input_width, config.width)
        self.summary = nn.Parameter(torch.empty(1, 1, config.width))
        nn.init.normal_(self.summary, std=0.02)
        self.blocks = nn.ModuleList(MergeBlock(config) for _ in range(config.layers))
        self.output_norm = nn.LayerNorm(config.width)
        self.output_projection = nn.Linear(config.width, config.input_width)
        nn.init.normal_(self.output_projection.weight,
                        std=config.output_rms / math.sqrt(config.width))
        nn.init.zeros_(self.output_projection.bias)
        head_width = config.width // config.heads
        inverse = config.rope_theta ** (-torch.arange(0, head_width, 2).float() / head_width)
        self.register_buffer("inverse_frequencies", inverse, persistent=False)

    def forward(self, embeddings: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        if (embeddings.ndim != 3 or embeddings.shape[-1] != self.config.input_width
                or lengths.shape != (embeddings.shape[0],)):
            raise ValueError("expected [batch, pieces, embedding] and one length per span")
        if torch.any(lengths < 1) or torch.any(lengths > embeddings.shape[1]):
            raise ValueError("invalid span length")
        pieces = self.input_projection(embeddings.float())
        x = torch.cat((self.summary.expand(len(pieces), -1, -1), pieces), dim=1)
        positions = torch.arange(x.shape[1], device=x.device)
        valid = positions[None, :] <= lengths[:, None]
        angle = positions.float()[:, None] * self.inverse_frequencies[None, :]
        cos, sin = angle.cos()[None, None], angle.sin()[None, None]
        for block in self.blocks:
            x = block(x, valid, cos, sin)
        return self.output_projection(self.output_norm(x[:, 0]))

    def specification(self):
        return dict(architecture=asdict(self.config),
                    parameters=sum(p.numel() for p in self.parameters()),
                    trainable="shared_generator_only", dropout=0,
                    position_encoding="span_local_rope_summary_at_zero",
                    attention="bidirectional_with_padding_mask")


class ExpansionCatalog:
    """Canonical original-token expansions for the fixed SuperBPE vocabulary."""

    def __init__(self, expansions, base_regular: int):
        if not expansions or any(not row or min(row) < 0 or max(row) >= base_regular
                                 for row in expansions):
            raise ValueError("expansions must contain nonempty original regular-token lists")
        self.base_regular = base_regular
        self.expansions = tuple(tuple(row) for row in expansions)
        self.ids = torch.zeros((len(expansions), max(map(len, expansions))), dtype=torch.long)
        self.lengths = torch.tensor(list(map(len, expansions)), dtype=torch.long)
        for index, pieces in enumerate(expansions):
            self.ids[index, :len(pieces)] = torch.tensor(pieces)

    @classmethod
    def from_tokenizer(cls, source: Path, model: Path):
        vocabulary = json.loads(source.read_text())["model"]["vocab"]
        base = len(vocabulary)
        rules = SupermergeRules(model, vocabulary)
        expanded = {}
        for (left, right), output in rules.merges.items():
            a = (left,) if left < base else expanded[left]
            b = (right,) if right < base else expanded[right]
            expanded[output] = a + b
        return cls([expanded[i] for i in range(base, rules.vocab_size)], base)

    def validate(self, sample):
        from experiments.qwen_token_distill import _shape

        left, span, _ = _shape(sample)
        index = sample["token_id"] - self.base_regular
        if not 0 <= index < len(self.expansions):
            raise ValueError("snippet refers to an unknown added token")
        if tuple(sample["teacher"][left:left + span]) != self.expansions[index]:
            raise ValueError("snippet does not match that token's exact original expansion")

    def generate(self, generator, original_embeddings, native_ids):
        indices = torch.as_tensor(native_ids, device="cpu", dtype=torch.long) - self.base_regular
        lengths = self.lengths.index_select(0, indices)
        width = int(lengths.max())
        pieces = self.ids.index_select(0, indices)[:, :width].to(original_embeddings.weight.device)
        with torch.no_grad():
            embeddings = original_embeddings(pieces)
        return generator(embeddings, lengths.to(embeddings.device))


def hidden_pair(generator, catalog, backbone, original_embeddings, samples):
    """Reuse the reference alignment/loss path with dynamically generated rows."""
    from experiments.qwen_token_distill import _hidden_pair

    native_ids = sorted({sample["token_id"] for sample in samples})
    rows = catalog.generate(generator, original_embeddings, native_ids)
    return _hidden_pair(backbone, original_embeddings, rows, samples,
                        {native: index for index, native in enumerate(native_ids)})


@torch.no_grad()
def generated_table(generator, catalog, original_embeddings, native_ids, batch_size=256):
    """Bake the learned function into ordinary BF16 added embedding rows."""
    was_training = generator.training
    generator.eval()
    try:
        rows = [catalog.generate(generator, original_embeddings, native_ids[i:i + batch_size])
                .to(device="cpu", dtype=torch.bfloat16)
                for i in range(0, len(native_ids), batch_size)]
        return torch.cat(rows)
    finally:
        generator.train(was_training)
