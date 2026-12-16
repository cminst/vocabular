"""Distill frequent Qwen SuperBPE input tokens against the frozen Qwen model."""

from __future__ import annotations

from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random
from time import perf_counter
from unicodedata import normalize

import numpy as np

from experiments.qwen_superbpe import BASE_MODEL, BASE_MODEL_VOCAB_SIZE, BASE_REVISION


BASE_REGULAR = 248_044
CONTEXT = 24
SEED = 42


def _model(path: Path):
    from boundlessbpe import FastTokenizer

    tokenizer = FastTokenizer()
    tokenizer.load(str(path))
    return tokenizer


def _lengths(tokenizer) -> np.ndarray:
    return np.fromiter(
        (len(tokenizer.decode_bytes([i])) for i in range(tokenizer.get_vocab_size(True))),
        dtype=np.int32,
    )


def _documents(path: Path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield normalize("NFC", json.loads(line)["text"])


def _verify_heldout(path: Path) -> None:
    metadata = json.loads((path.parent / "heldout_meta.json").read_text())
    expected = {
        "dataset": "HuggingFaceFW/fineweb",
        "config": "sample-10BT",
        "split": "train",
        "text_column": "text",
        "skip_bytes_requested": 10_000_000_000,
        "cached_utf8_bytes": 1_000_000_000,
    }
    if any(metadata.get(key) != value for key, value in expected.items()):
        raise ValueError("not the expected held-out FineWeb text")


def _occurrences(original, extended, old_lengths, new_lengths, text, selected):
    old = np.asarray(original.encode(text, "all"), dtype=np.int32)
    new = np.asarray(extended.encode(text, "all"), dtype=np.int32)
    if not len(old) or not len(new):
        return
    old_bounds = np.r_[0, np.cumsum(old_lengths[old], dtype=np.int64)]
    new_bounds = np.r_[0, np.cumsum(new_lengths[new], dtype=np.int64)]
    if old_bounds[-1] != new_bounds[-1] or old_bounds[-1] != len(text.encode("utf-8")):
        raise ValueError("Qwen tokenizers disagree on normalized document bytes")
    for pos in np.flatnonzero((new >= BASE_REGULAR) & (new < BASE_REGULAR + 100_000)):
        token_id = int(new[pos])
        if selected is not None and token_id not in selected:
            continue
        lo = int(np.searchsorted(old_bounds, new_bounds[pos]))
        hi = int(np.searchsorted(old_bounds, new_bounds[pos + 1]))
        if old_bounds[lo] != new_bounds[pos] or old_bounds[hi] != new_bounds[pos + 1]:
            raise ValueError(f"SuperBPE token {token_id} does not align to old-token boundaries")
        left = min(CONTEXT, lo)
        right = min(CONTEXT, len(old) - hi)
        yield {
            "token_id": token_id,
            "teacher": old[lo - left : hi + right].tolist(),
            "span": hi - lo,
            "left": left,
            "right": right,
        }


def prepare(
    text_path: Path,
    old_model_path: Path,
    new_model_path: Path,
    output_dir: Path,
    token_limit: int = 5_000,
    snippets_per_token: int = 25,
) -> dict:
    """Choose frequent added tokens and collect aligned training examples."""
    if not 0 < token_limit <= 100_000 or snippets_per_token < 1:
        raise ValueError("invalid token or snippet limit")
    training_meta = json.loads((text_path.parent / "train_meta.json").read_text())
    run_path = new_model_path.parent / "run.json"
    if not run_path.is_file():
        raise ValueError(f"missing SuperBPE run metadata: {run_path}")
    model_run = json.loads(run_path.read_text())
    if (model_run.get("model_type") != "qwen_gated_superbpe"
        or model_run.get("supermerge_count_actual") != 100_000
        or training_meta.get("format") != "jsonl-text-v1"
        or training_meta.get("normalization") != "NFC"):
        raise ValueError("expected a completed Qwen SuperBPE model and NFC corpus")
    for key in ("dataset", "config", "split", "text_column", "cached_utf8_bytes",
                "cached_documents", "text_sha256"):
        if model_run["training_cache"].get(key) != training_meta.get(key):
            raise ValueError(f"training corpus differs from the SuperBPE run: {key}")
    if sha256(old_model_path.read_bytes()).hexdigest() != model_run["word_model_sha256"]:
        raise ValueError("original Qwen model differs from the SuperBPE run")
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "data.json"
    samples_path = output_dir / "snippets.jsonl"
    new_hash = sha256(new_model_path.read_bytes()).hexdigest()
    if summary_path.is_file() and samples_path.is_file():
        summary = json.loads(summary_path.read_text())
        if (summary.get("model_sha256") != new_hash
            or summary.get("token_limit") != token_limit
            or summary.get("snippets_per_token") != snippets_per_token
            or summary.get("training_text_sha256", training_meta.get("text_sha256"))
               != training_meta.get("text_sha256")):
            raise ValueError("existing distillation data belongs to another setup")
        print(f"Using prepared distillation snippets: {samples_path}", flush=True)
        return summary

    started = perf_counter()
    old_tokenizer = _model(old_model_path)
    new_tokenizer = _model(new_model_path)
    if old_tokenizer.get_vocab_size(False) != BASE_REGULAR:
        raise ValueError("wrong original Qwen tokenizer")
    if new_tokenizer.get_vocab_size(False) != BASE_REGULAR + 100_000:
        raise ValueError("wrong extended Qwen tokenizer")
    counts_path = text_path.parent / "token_frequency.npz"
    counts_meta_path = text_path.parent / "token_frequency.json"
    if counts_path.is_file() and counts_meta_path.is_file():
        counts_meta = json.loads(counts_meta_path.read_text())
        if (counts_meta.get("corpus_sha256") != training_meta["text_sha256"]
            or counts_meta.get("model_sha256") != new_hash
            or counts_meta.get("documents") != training_meta["cached_documents"]):
            raise ValueError("cached frequency counts belong to a different corpus or model")
        with np.load(counts_path) as cached:
            counts = cached["total"]
        if counts.shape != (100_000,) or int(counts.sum()) != counts_meta["new_token_occurrences"]:
            raise ValueError("cached frequency counts are incomplete")
        print("Using audited new-token occurrence counts", flush=True)
    else:
        counts = np.zeros(100_000, dtype=np.int64)
        for doc_count, text in enumerate(_documents(text_path), 1):
            ids = np.asarray(new_tokenizer.encode(text, "all"), dtype=np.int32)
            added = ids[(ids >= BASE_REGULAR) & (ids < BASE_REGULAR + 100_000)] - BASE_REGULAR
            np.add.at(counts, added, 1)
            if doc_count % 100_000 == 0:
                print(f"Counted {doc_count:,} training documents", flush=True)
    selected = sorted(range(100_000), key=lambda i: (-int(counts[i]), i))[:token_limit]
    targets = {
        BASE_REGULAR + i: min(snippets_per_token, int(counts[i])) for i in selected
    }
    print(
        f"Selected {token_limit:,} new tokens covering "
        f"{int(counts[selected].sum()):,}/{int(counts.sum()):,} added-token occurrences",
        flush=True,
    )
    print(
        f"Collecting {sum(targets.values()):,} real contexts; "
        f"{sum(0 < n < snippets_per_token for n in targets.values()):,} tokens have fewer "
        f"than {snippets_per_token:,} uses and "
        f"{sum(n == 0 for n in targets.values()):,} have none",
        flush=True,
    )

    old_lengths = _lengths(old_tokenizer)
    new_lengths = _lengths(new_tokenizer)
    samples = defaultdict(list)
    remaining = {token_id for token_id, target in targets.items() if target}
    for doc_count, text in enumerate(_documents(text_path), 1):
        for sample in _occurrences(
            old_tokenizer, new_tokenizer, old_lengths, new_lengths, text, remaining,
        ):
            token_id = sample["token_id"]
            samples[token_id].append(sample)
            if len(samples[token_id]) == targets[token_id]:
                remaining.remove(token_id)
        if doc_count % 100_000 == 0:
            print(f"Collected snippets through {doc_count:,} documents; {len(remaining):,} tokens remain", flush=True)
        if not remaining:
            break
    if remaining:
        raise ValueError(
            f"Could not collect the audited number of contexts for {len(remaining):,} "
            f"tokens; examples: {sorted(remaining)[:10]}"
        )

    temporary = samples_path.with_suffix(".jsonl.part")
    with temporary.open("w", encoding="utf-8") as out:
        for index in selected:
            for sample in samples[BASE_REGULAR + index]:
                out.write(json.dumps(sample, separators=(",", ":")) + "\n")
    temporary.replace(samples_path)
    summary = {
        "model_sha256": new_hash,
        "training_text_path": str(text_path),
        "training_text_sha256": training_meta.get("text_sha256"),
        "token_limit": token_limit,
        "snippets_per_token": snippets_per_token,
        "selected_native_ids": [BASE_REGULAR + i for i in selected],
        "selected_occurrences": int(counts[selected].sum()),
        "all_added_occurrences": int(counts.sum()),
        "selected_occurrence_fraction": float(counts[selected].sum() / counts.sum()),
        "examples": sum(targets.values()),
        "full_example_tokens": sum(n == snippets_per_token for n in targets.values()),
        "partial_example_tokens": sum(0 < n < snippets_per_token for n in targets.values()),
        "zero_example_token_ids": sorted(token_id for token_id, n in targets.items() if n == 0),
        "context_window": "up_to_24_original_tokens_per_side",
        "short_left_examples": sum(
            sample["left"] < CONTEXT for group in samples.values() for sample in group
        ),
        "short_right_examples": sum(
            sample["right"] < CONTEXT for group in samples.values() for sample in group
        ),
        "documents_scanned": doc_count,
        "seconds": perf_counter() - started,
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved {summary['examples']:,} aligned snippets to {samples_path}", flush=True)
    return summary


def prepare_extension(
    text_path: Path,
    old_model_path: Path,
    new_model_path: Path,
    seed_data_dir: Path,
    output_dir: Path,
    snippets_per_token: int = 39,
) -> dict:
    """Collect fresh contexts for the same 5k tokens from later documents."""
    seed_path = seed_data_dir / "data.json"
    seed = json.loads(seed_path.read_text())
    selected_ids = seed["selected_native_ids"]
    if len(selected_ids) != 5_000 or snippets_per_token < 1:
        raise ValueError("expected the completed 5k-token seed selection")
    model_hash = sha256(new_model_path.read_bytes()).hexdigest()
    if model_hash != seed["model_sha256"] or str(text_path) != seed["training_text_path"]:
        raise ValueError("extension corpus or tokenizer differs from the seed run")
    source_meta = json.loads((text_path.parent / "train_meta.json").read_text())
    if source_meta.get("cached_utf8_bytes") != 2_000_000_000 or source_meta.get("normalization") != "NFC":
        raise ValueError("extension requires the cached 2GB NFC FineWeb corpus")
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "data.json"
    samples_path = output_dir / "snippets.jsonl"
    seed_hash = sha256(seed_path.read_bytes()).hexdigest()
    if summary_path.is_file() and samples_path.is_file():
        summary = json.loads(summary_path.read_text())
        if (summary.get("seed_data_sha256") != seed_hash
            or summary.get("model_sha256") != model_hash
            or summary.get("snippets_per_token") != snippets_per_token
            or summary.get("max_snippets_per_document") != 4):
            raise ValueError("existing extension data belongs to another setup")
        print(f"Using prepared fresh snippets: {samples_path}", flush=True)
        return summary

    started = perf_counter()
    old_tokenizer = _model(old_model_path)
    new_tokenizer = _model(new_model_path)
    old_lengths, new_lengths = _lengths(old_tokenizer), _lengths(new_tokenizer)
    remaining = set(selected_ids)
    samples = defaultdict(list)
    if "documents_scanned" in seed:
        skipped_docs = seed["documents_scanned"]
    else:
        skipped_docs = seed["source_documents_skipped"] + seed["fresh_documents_scanned"]
    scanned_docs = 0
    for document_number, text in enumerate(_documents(text_path), 1):
        if document_number <= skipped_docs:
            continue
        scanned_docs += 1
        seen_here = defaultdict(int)
        for sample in _occurrences(
            old_tokenizer, new_tokenizer, old_lengths, new_lengths, text, remaining
        ):
            token_id = sample["token_id"]
            if seen_here[token_id] == 4:
                continue
            seen_here[token_id] += 1
            samples[token_id].append(sample)
            if len(samples[token_id]) == snippets_per_token:
                remaining.remove(token_id)
        if scanned_docs % 25_000 == 0:
            print(
                f"Scanned {scanned_docs:,} fresh documents; "
                f"{len(remaining):,} tokens still need examples",
                flush=True,
            )
        if not remaining:
            break
    if remaining:
        raise ValueError(f"Only {len(selected_ids) - len(remaining):,}/5,000 tokens have enough fresh contexts")

    temporary = samples_path.with_suffix(".jsonl.part")
    with temporary.open("w", encoding="utf-8") as out:
        for token_id in selected_ids:
            for sample in samples[token_id]:
                out.write(json.dumps(sample, separators=(",", ":")) + "\n")
    temporary.replace(samples_path)
    summary = {
        "model_sha256": model_hash,
        "seed_data_sha256": seed_hash,
        "training_text_path": str(text_path),
        "selected_native_ids": selected_ids,
        "snippets_per_token": snippets_per_token,
        "max_snippets_per_document": 4,
        "examples": len(selected_ids) * snippets_per_token,
        "source_documents_skipped": skipped_docs,
        "fresh_documents_scanned": scanned_docs,
        "seconds": perf_counter() - started,
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved {summary['examples']:,} fresh snippets to {samples_path}", flush=True)
    return summary


def _examples(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def extended_input_weight(base_weight, model_dir: Path, rows_path: Path | None = None,
                          mean_rows_path: Path | None = None):
    """Assemble the exact +100k input table while leaving Qwen's output head alone."""
    import torch

    if base_weight.shape[0] != BASE_MODEL_VOCAB_SIZE:
        raise ValueError("expected Qwen's original input table")
    means = torch.load(mean_rows_path or model_dir / "mean_rows.pt", map_location="cpu", weights_only=True)
    trained = torch.load(rows_path or model_dir / "rows.pt", map_location="cpu", weights_only=True)
    if means.shape != (100_000, base_weight.shape[1]):
        raise ValueError("mean-initialized rows have the wrong shape")
    table = torch.cat([base_weight.detach(), means.to(base_weight.device, base_weight.dtype)])
    indices = torch.tensor(trained["input_ids"], device=base_weight.device)
    table[indices] = trained["distilled_rows"].to(base_weight.device, base_weight.dtype)
    return table


def _batches(examples: list[dict], batch_size: int) -> list[list[int]]:
    groups = defaultdict(list)
    for i, sample in enumerate(examples):
        groups[_shape(sample)].append(i)
    rng = random.Random(SEED)
    batches = []
    for group in groups.values():
        rng.shuffle(group)
        batches.extend(group[i : i + batch_size] for i in range(0, len(group), batch_size))
    rng.shuffle(batches)
    return batches


def _shape(sample: dict) -> tuple[int, int, int]:
    left = sample.get("left", CONTEXT)
    span = sample["span"]
    right = sample.get("right", CONTEXT)
    if (not 0 <= left <= CONTEXT or span < 1 or not 0 <= right <= CONTEXT
        or len(sample["teacher"]) != left + span + right):
        raise ValueError("distillation snippet has inconsistent context lengths")
    return left, span, right


def _load_backbone(model_id: str | Path = BASE_MODEL, revision: str | None = BASE_REVISION):
    import torch
    from transformers import Qwen3_5ForConditionalGeneration

    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        model_id, revision=revision, dtype=torch.bfloat16,
        attn_implementation="sdpa", low_cpu_mem_usage=True,
    ).to("cuda")
    model.eval()
    model.requires_grad_(False)
    return model


def smoke(old_model_path: Path, new_model_path: Path, *, model=None) -> dict:
    """Check one real new-token span through Qwen's frozen GPU backbone."""
    import torch
    import torch.nn.functional as F

    old = _model(old_model_path)
    new = _model(new_model_path)
    text = ("The history of artificial intelligence has been shaped by remarkable "
            "advances in language modeling and data processing. ") * 10
    occurrence = next(_occurrences(old, new, _lengths(old), _lengths(new), text, None))
    token_id = occurrence["token_id"]
    teacher = occurrence["teacher"]
    left, span, right = _shape(occurrence)
    if model is None:
        model = _load_backbone()
    backbone = model.model.language_model
    weight = backbone.embed_tokens
    initial = weight.weight[torch.tensor(teacher[left : left + span], device="cuda")]
    rows = torch.nn.Parameter(initial.float().mean(0, keepdim=True))
    target, student = _hidden_pair(
        backbone, weight, rows,
        [occurrence],
        {token_id: 0},
    )
    if target.shape[1] != right + 1 or student.shape != target.shape:
        raise ValueError("teacher and student hidden states do not align")
    loss = F.mse_loss(student, target)
    loss.backward()
    if not torch.isfinite(loss) or rows.grad is None or not torch.isfinite(rows.grad).all():
        raise ValueError("distillation smoke test produced nonfinite loss or gradient")
    for edge in (
        {**occurrence, "teacher": teacher[left:], "left": 0},
        {**occurrence, "teacher": teacher[:left + span], "right": 0},
        {**occurrence, "teacher": teacher[left:left + span], "left": 0, "right": 0},
    ):
        edge_target, edge_student = _hidden_pair(backbone, weight, rows, [edge], {token_id: 0})
        if edge_target.shape != edge_student.shape or not torch.isfinite(edge_student).all():
            raise ValueError("distillation edge-window smoke test failed")
    return {"native_token_id": token_id, "source_token_count": span,
            "initial_mse": float(loss.detach()), "gradient_norm": float(rows.grad.norm())}


def _starting_rows(examples: list[dict], selected_ids: list[int], weight, fallback=None):
    import torch

    rows = torch.zeros((len(selected_ids), weight.shape[1]), dtype=torch.float32, device=weight.device)
    counts = torch.zeros(len(selected_ids), dtype=torch.float32, device=weight.device)
    id_to_row = {token_id: i for i, token_id in enumerate(selected_ids)}
    by_span = defaultdict(list)
    for sample in examples:
        row = id_to_row[sample["token_id"]]
        left, span, _ = _shape(sample)
        source = sample["teacher"][left : left + span]
        by_span[sample["span"]].append((row, source))
    with torch.no_grad():
        for group in by_span.values():
            for i in range(0, len(group), 4096):
                batch = group[i : i + 4096]
                row_ids = torch.tensor([item[0] for item in batch], device=weight.device)
                source_ids = torch.tensor([item[1] for item in batch], device=weight.device)
                rows.index_add_(0, row_ids, weight[source_ids].float().mean(1))
                counts.index_add_(0, row_ids, torch.ones(len(batch), device=weight.device))
        missing = counts == 0
        if torch.any(missing):
            if fallback is None or fallback.shape != rows.shape:
                raise ValueError("selected token is missing its training examples")
            rows[missing] = fallback[missing].to(rows.device, rows.dtype)
            counts[missing] = 1
        rows /= counts[:, None]
    return rows


def _all_mean_rows(source_json: Path, new_model_path: Path, weight):
    """Average original Qwen embeddings over each SuperBPE merge's leaf tokens."""
    import torch

    vocabulary = json.loads(source_json.read_text())["model"]["vocab"]
    if len(vocabulary) != BASE_REGULAR:
        raise ValueError("unexpected original Qwen vocabulary")
    total = BASE_REGULAR + 100_000
    vectors = np.empty((total, weight.shape[1]), dtype=np.float32)
    vectors[:BASE_REGULAR] = weight[:BASE_REGULAR].detach().float().cpu().numpy()
    leaf_counts = np.ones(total, dtype=np.float32)
    with new_model_path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip() == "superwords":
                break
        else:
            raise ValueError("SuperBPE model has no superword section")
        next(stream)  # Native trainer configuration.
        if next(stream).strip() != "merges" or int(next(stream)) != 100_000:
            raise ValueError("SuperBPE model does not contain 100k merges")
        for rank in range(100_000):
            fields = next(stream).rstrip("\n").split(" ")
            if int(fields[0]) != rank:
                raise ValueError("SuperBPE merge ranks are not consecutive")
            left, right = fields[1:3]
            a, b = vocabulary[left], vocabulary[right]
            target = BASE_REGULAR + rank
            count = leaf_counts[a] + leaf_counts[b]
            vectors[target] = (vectors[a] * leaf_counts[a] + vectors[b] * leaf_counts[b]) / count
            leaf_counts[target] = count
            if left + right in vocabulary:
                raise ValueError("SuperBPE merge duplicates an existing token")
            vocabulary[left + right] = target
    return torch.from_numpy(vectors[BASE_REGULAR:].copy()).to(torch.bfloat16)


def _hidden_pair(backbone, weight, rows, sample_batch, id_to_row):
    import torch

    left, span, right = _shape(sample_batch[0])
    if any(_shape(sample) != (left, span, right) for sample in sample_batch):
        raise ValueError("distillation batch contains different context shapes")
    teacher = torch.tensor([s["teacher"] for s in sample_batch], device="cuda")
    row_ids = torch.tensor([id_to_row[s["token_id"]] for s in sample_batch], device="cuda")
    student_ids = torch.cat([teacher[:, :left], teacher[:, left + span :]], dim=1)
    with torch.no_grad():
        target = backbone(inputs_embeds=weight(teacher), use_cache=False).last_hidden_state
        target = target[:, left + span - 1 :, :].float()
    old = weight(student_ids)
    injected = torch.cat(
        [old[:, :left], rows[row_ids, None, :].to(old.dtype), old[:, left:]],
        dim=1,
    )
    student = backbone(inputs_embeds=injected, use_cache=False).last_hidden_state
    return target, student[:, left:, :].float()


def train(
    data_dir: Path,
    output_dir: Path,
    source_json: Path,
    new_model_path: Path,
    batch_size: int = 32,
    learning_rate: float = 1e-4,
    checkpoint_interval: int = 100,
    commit=None,
    *,
    model_id: str = BASE_MODEL,
    revision: str = BASE_REVISION,
    model_path: Path | None = None,
) -> dict:
    """Train only selected input rows; Qwen's weights and output head stay frozen."""
    import torch
    import torch.nn.functional as F

    if batch_size < 1 or learning_rate <= 0 or checkpoint_interval < 1:
        raise ValueError("invalid training setting")
    data_path = data_dir / "data.json"
    data_bytes = data_path.read_bytes()
    meta = json.loads(data_bytes)
    if sha256(new_model_path.read_bytes()).hexdigest() != meta["model_sha256"]:
        raise ValueError("distillation data belongs to a different SuperBPE model")
    teacher = {"model": model_id, "revision": revision}
    legacy_teacher = {"model": BASE_MODEL, "revision": BASE_REVISION}
    output_dir.mkdir(parents=True, exist_ok=True)
    complete_path = output_dir / "run.json"
    checkpoint_path = output_dir / "checkpoint.pt"
    mean_path = output_dir / "mean_rows.pt"
    teacher_path = output_dir / "teacher.json"
    if teacher_path.is_file():
        if json.loads(teacher_path.read_text()) != teacher:
            raise ValueError("output directory belongs to a different distillation teacher")
    else:
        if teacher != legacy_teacher and any(path.exists() for path in (complete_path, checkpoint_path, mean_path)):
            raise ValueError("existing distillation artifacts do not identify the requested teacher")
        temporary = teacher_path.with_suffix(".part")
        temporary.write_text(json.dumps(teacher, indent=2) + "\n")
        temporary.replace(teacher_path)
    if complete_path.is_file():
        result = json.loads(complete_path.read_text())
        if (result.get("data") != meta or result.get("batch_size") != batch_size
            or result.get("learning_rate") != learning_rate
            or result.get("teacher", legacy_teacher) != teacher):
            raise ValueError("completed distillation belongs to another setup")
        print(f"Using completed distillation: {output_dir}", flush=True)
        return result
    selected_ids = meta["selected_native_ids"]
    examples = _examples(data_dir / "snippets.jsonl")
    if len(examples) != meta["examples"] or len(selected_ids) != meta["token_limit"]:
        raise ValueError("distillation examples differ from data metadata")
    id_to_row = {token_id: i for i, token_id in enumerate(selected_ids)}
    if any(sample["token_id"] not in id_to_row for sample in examples):
        raise ValueError("snippet contains an unselected token")
    batches = _batches(examples, batch_size)
    torch.manual_seed(SEED)
    model = _load_backbone(model_path, None) if model_path is not None else _load_backbone(model_id, revision)
    backbone = model.model.language_model
    base_embeddings = backbone.embed_tokens
    if mean_path.is_file():
        all_mean_rows = torch.load(mean_path, map_location="cpu", weights_only=True)
        if all_mean_rows.shape != (100_000, base_embeddings.weight.shape[1]):
            raise ValueError("cached mean rows have the wrong shape")
    else:
        all_mean_rows = _all_mean_rows(source_json, new_model_path, base_embeddings.weight)
    selected_indices = [i - BASE_REGULAR for i in selected_ids]
    initial = _starting_rows(
        examples, selected_ids, base_embeddings.weight,
        all_mean_rows[selected_indices].to(base_embeddings.weight.device, torch.float32),
    )
    if not mean_path.is_file():
        all_mean_rows[selected_indices] = initial.cpu().to(torch.bfloat16)
        temporary = mean_path.with_suffix(".pt.part")
        torch.save(all_mean_rows, temporary)
        temporary.replace(mean_path)
        if commit is not None:
            commit()
        print(f"Saved mean initialization for all 100k new tokens: {mean_path}", flush=True)
    rows = torch.nn.Parameter(initial.clone())
    optimizer = torch.optim.AdamW([rows], lr=learning_rate, weight_decay=0)
    data_sha256 = sha256(data_bytes).hexdigest()
    start_step = 0
    if checkpoint_path.is_file():
        checkpoint = torch.load(checkpoint_path, map_location="cuda", weights_only=True)
        if checkpoint["data_sha256"] != data_sha256:
            raise ValueError("checkpoint belongs to different distillation data")
        if checkpoint.get("teacher", legacy_teacher) != teacher:
            raise ValueError("checkpoint belongs to a different distillation teacher")
        if checkpoint.get("batch_size", batch_size) != batch_size or checkpoint.get("learning_rate", learning_rate) != learning_rate:
            raise ValueError("checkpoint belongs to different training settings")
        rows.data.copy_(checkpoint["rows"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_step = checkpoint["step"]
        print(f"Resuming distillation after {start_step:,}/{len(batches):,} batches", flush=True)

    started = perf_counter()
    running = 0.0
    for step in range(start_step, len(batches)):
        sample_batch = [examples[i] for i in batches[step]]
        optimizer.zero_grad(set_to_none=True)
        target, student = _hidden_pair(
            backbone, base_embeddings, rows, sample_batch, id_to_row
        )
        loss = F.mse_loss(student, target)
        if not torch.isfinite(loss):
            raise ValueError(f"nonfinite distillation loss at batch {step}")
        loss.backward()
        optimizer.step()
        running += float(loss.detach())
        if (step + 1) % checkpoint_interval == 0 or step + 1 == len(batches):
            elapsed = perf_counter() - started
            print(
                f"Batch {step + 1:,}/{len(batches):,}: "
                f"MSE {running / (step + 1 - start_step):.5f}; {elapsed:.1f}s",
                flush=True,
            )
            state = {
                "data_sha256": data_sha256,
                "teacher": teacher,
                "step": step + 1,
                "batch_size": batch_size,
                "learning_rate": learning_rate,
                "rows": rows.detach(),
                "optimizer": optimizer.state_dict(),
            }
            temporary = checkpoint_path.with_suffix(".pt.part")
            torch.save(state, temporary)
            temporary.replace(checkpoint_path)
            if commit is not None:
                commit()

    artifact_path = output_dir / "rows.pt"
    temporary = artifact_path.with_suffix(".pt.part")
    torch.save(
        {"native_ids": selected_ids,
         "input_ids": [BASE_MODEL_VOCAB_SIZE + i - BASE_REGULAR for i in selected_ids],
         "initial_rows": initial.cpu(), "distilled_rows": rows.detach().cpu()},
        temporary,
    )
    temporary.replace(artifact_path)
    result = {
        "data": meta, "teacher": teacher, "batch_size": batch_size, "learning_rate": learning_rate,
        "steps": len(batches), "elapsed_seconds": perf_counter() - started,
        "artifact_path": str(artifact_path), "mean_rows_path": str(mean_path),
        "token_count": len(selected_ids),
        "trained_row_count": len(selected_ids) - len(meta.get("zero_example_token_ids", [])),
        "untrained_row_count": len(meta.get("zero_example_token_ids", [])),
    }
    temporary = complete_path.with_suffix(".part")
    temporary.write_text(json.dumps(result, indent=2) + "\n")
    temporary.replace(complete_path)
    if commit is not None:
        commit()
    print(f"Saved distilled input embeddings: {artifact_path}", flush=True)
    return result


def continue_training(
    data_dir: Path,
    seed_model_dir: Path,
    output_dir: Path,
    new_model_path: Path,
    target_step: int = 10_000,
    milestones: tuple[int, ...] = (5_000, 7_000, 10_000),
    batch_size: int = 32,
    checkpoint_interval: int = 100,
    commit=None,
) -> dict:
    """Resume the same selected rows and optimizer on new FineWeb contexts."""
    import torch
    import torch.nn.functional as F

    meta_path = data_dir / "data.json"
    meta = json.loads(meta_path.read_text())
    seed_run = json.loads((seed_model_dir / "run.json").read_text())
    seed_meta = seed_run["data"]
    selected_ids = meta["selected_native_ids"]
    if (selected_ids != seed_meta["selected_native_ids"]
        or meta["model_sha256"] != seed_meta["model_sha256"]
        or meta["seed_data_sha256"] != sha256(
            (seed_model_dir.parent / "data/data.json").read_bytes()
        ).hexdigest()
        or meta["model_sha256"] != sha256(new_model_path.read_bytes()).hexdigest()):
        raise ValueError("continuation data does not match the completed seed run")
    if batch_size != seed_run["batch_size"] or checkpoint_interval < 1:
        raise ValueError("continuation must use the seed batch size")
    seed_step = seed_run.get("target_step", seed_run.get("steps"))
    if seed_step >= target_step or tuple(sorted(set(milestones))) != milestones or milestones[-1] != target_step:
        raise ValueError("invalid continuation milestones")
    examples = _examples(data_dir / "snippets.jsonl")
    selected_set = set(selected_ids)
    if len(examples) != meta["examples"] or any(s["token_id"] not in selected_set for s in examples):
        raise ValueError("continuation snippets differ from metadata")
    batches = _batches(examples, batch_size)
    if len(batches) < target_step - seed_step:
        raise ValueError("not enough fresh batches to reach the target step")
    output_dir.mkdir(parents=True, exist_ok=True)
    run_path = output_dir / "run.json"
    if run_path.is_file():
        result = json.loads(run_path.read_text())
        if (result.get("data") != meta or result.get("target_step") != target_step
            or not all((output_dir / f"rows_step_{step}.pt").is_file() for step in milestones)):
            raise ValueError("completed continuation belongs to another setup")
        print(f"Using completed continuation: {run_path}", flush=True)
        return result

    torch.manual_seed(SEED)
    model = _load_backbone()
    backbone = model.model.language_model
    base_embeddings = backbone.embed_tokens
    seed_rows_path = (
        seed_model_dir / f"rows_step_{seed_step}.pt"
        if "target_step" in seed_run else seed_model_dir / "rows.pt"
    )
    seed_rows = torch.load(seed_rows_path, map_location="cpu", weights_only=True)
    if seed_rows["native_ids"] != selected_ids:
        raise ValueError("seed rows differ from selected token IDs")
    rows = torch.nn.Parameter(seed_rows["distilled_rows"].to("cuda", torch.float32))
    optimizer = torch.optim.AdamW([rows], lr=seed_run["learning_rate"], weight_decay=0)
    checkpoint_path = output_dir / "checkpoint.pt"
    source_path = checkpoint_path if checkpoint_path.is_file() else seed_model_dir / "checkpoint.pt"
    checkpoint = torch.load(source_path, map_location="cuda", weights_only=True)
    if checkpoint["step"] < seed_step or checkpoint["step"] > target_step:
        raise ValueError("continuation checkpoint has an invalid step")
    if source_path == seed_model_dir / "checkpoint.pt":
        if checkpoint["data_sha256"] != sha256(
            (seed_model_dir.parent / "data/data.json").read_bytes()
        ).hexdigest():
            raise ValueError("seed checkpoint differs from its data")
    elif checkpoint.get("data_sha256") != sha256(meta_path.read_bytes()).hexdigest():
        raise ValueError("continuation checkpoint differs from its data")
    rows.data.copy_(checkpoint["rows"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    start_step = checkpoint["step"]
    print(f"Continuing from batch {start_step:,} to {target_step:,}", flush=True)
    id_to_row = {token_id: i for i, token_id in enumerate(selected_ids)}
    started = perf_counter()
    window_loss = 0.0
    window_steps = 0
    for step in range(start_step, target_step):
        sample_batch = [examples[i] for i in batches[step - seed_step]]
        optimizer.zero_grad(set_to_none=True)
        target, student = _hidden_pair(backbone, base_embeddings, rows, sample_batch, id_to_row)
        loss = F.mse_loss(student, target)
        if not torch.isfinite(loss):
            raise ValueError(f"nonfinite distillation loss at batch {step + 1}")
        loss.backward()
        optimizer.step()
        window_loss += float(loss.detach())
        window_steps += 1
        global_step = step + 1
        if global_step % checkpoint_interval == 0 or global_step in milestones:
            print(
                f"Batch {global_step:,}/{target_step:,}: recent MSE "
                f"{window_loss / window_steps:.5f}; {perf_counter() - started:.1f}s",
                flush=True,
            )
            window_loss = 0.0
            window_steps = 0
            state = {
                "data_sha256": sha256(meta_path.read_bytes()).hexdigest(),
                "step": global_step,
                "batch_size": batch_size,
                "learning_rate": seed_run["learning_rate"],
                "rows": rows.detach(),
                "optimizer": optimizer.state_dict(),
            }
            if global_step in milestones:
                snapshot = {
                    "native_ids": selected_ids,
                    "input_ids": seed_rows["input_ids"],
                    "initial_rows": seed_rows["initial_rows"],
                    "distilled_rows": rows.detach().cpu(),
                }
                snapshot_path = output_dir / f"rows_step_{global_step}.pt"
                temporary = snapshot_path.with_suffix(".pt.part")
                torch.save(snapshot, temporary)
                temporary.replace(snapshot_path)
            temporary = checkpoint_path.with_suffix(".pt.part")
            torch.save(state, temporary)
            temporary.replace(checkpoint_path)
            if commit is not None:
                commit()

    result = {
        "data": meta,
        "seed_steps": seed_step,
        "target_step": target_step,
        "batch_size": batch_size,
        "learning_rate": seed_run["learning_rate"],
        "milestones": list(milestones),
        "continuation_seconds": perf_counter() - started,
        "fresh_batches_available": len(batches),
        "fresh_batches_used": target_step - seed_step,
    }
    run_path.write_text(json.dumps(result, indent=2) + "\n")
    if commit is not None:
        commit()
    return result


def evaluate(
    data_dir: Path,
    model_dir: Path,
    heldout_path: Path,
    old_model_path: Path,
    new_model_path: Path,
    token_limit: int = 5_000,
    output_tokens: int = 8,
) -> dict:
    """Score unchanged Qwen output tokens after held-out compressed prefixes."""
    import torch
    import torch.nn.functional as F

    _verify_heldout(heldout_path)
    meta = json.loads((data_dir / "data.json").read_text())
    run = json.loads((model_dir / "run.json").read_text())
    if run["data"] != meta:
        raise ValueError("distilled rows belong to different data")
    artifact_path = model_dir / "rows.pt"
    artifact_hash = sha256(artifact_path.read_bytes()).hexdigest()
    result_path = model_dir / "eval.json"
    if result_path.is_file():
        cached = json.loads(result_path.read_text())
        if cached.get("artifact_sha256") != artifact_hash:
            raise ValueError("cached evaluation belongs to another artifact")
        print(f"Using completed evaluation: {result_path}", flush=True)
        return cached

    old_tokenizer = _model(old_model_path)
    new_tokenizer = _model(new_model_path)
    old_lengths, new_lengths = _lengths(old_tokenizer), _lengths(new_tokenizer)
    target_ids = meta["selected_native_ids"][:token_limit]
    wanted = set(target_ids)
    samples = {}
    documents = 0
    for documents, text in enumerate(_documents(heldout_path), 1):
        for sample in _occurrences(
            old_tokenizer, new_tokenizer, old_lengths, new_lengths, text, wanted
        ):
            if sample["right"] < output_tokens:
                continue
            token_id = sample["token_id"]
            samples[token_id] = sample
            wanted.remove(token_id)
        if not wanted:
            break
    if len(samples) < 0.95 * token_limit:
        raise ValueError(f"held-out text has only {len(samples):,}/{token_limit:,} selected tokens")
    print(
        f"Found {len(samples):,}/{token_limit:,} held-out token contexts "
        f"in {documents:,} documents",
        flush=True,
    )

    rows_file = torch.load(artifact_path, map_location="cpu", weights_only=True)
    if rows_file["native_ids"] != meta["selected_native_ids"]:
        raise ValueError("embedding rows do not match selected token IDs")
    model = _load_backbone()
    backbone = model.model.language_model
    weight = backbone.embed_tokens
    head = model.lm_head
    id_to_row = {token_id: i for i, token_id in enumerate(meta["selected_native_ids"])}
    row_sets = {
        "mean_init": rows_file["initial_rows"].to("cuda"),
        "distilled": rows_file["distilled_rows"].to("cuda"),
    }
    groups = defaultdict(list)
    for sample in samples.values():
        groups[_shape(sample)].append(sample)
    totals = {name: 0.0 for name in ("original", *row_sets)}
    mse = {name: 0.0 for name in row_sets}
    byte_total = 0
    positions = 0
    hidden_positions = 0
    with torch.inference_mode():
        for group in groups.values():
            for i in range(0, len(group), 16):
                batch = group[i : i + 16]
                teacher = torch.tensor([s["teacher"] for s in batch], device="cuda")
                left, span, right = _shape(batch[0])
                labels = teacher[:, left + span : left + span + output_tokens]
                byte_total += int(old_lengths[labels.cpu().numpy()].sum())
                positions += labels.numel()
                hidden_positions += len(batch) * (right + 1)
                original = backbone(inputs_embeds=weight(teacher), use_cache=False).last_hidden_state
                original_aligned = original[:, left + span - 1 :, :].float()
                target_hidden = original_aligned[:, :output_tokens, :]
                totals["original"] += float(F.cross_entropy(
                    head(target_hidden.to(head.weight.dtype)).float().reshape(-1, head.weight.shape[0]),
                    labels.reshape(-1), reduction="sum",
                ))
                student_ids = torch.cat([teacher[:, :left], teacher[:, left + span :]], dim=1)
                old_embeds = weight(student_ids)
                row_ids = torch.tensor([id_to_row[s["token_id"]] for s in batch], device="cuda")
                for name, rows in row_sets.items():
                    student_embeds = torch.cat(
                        [old_embeds[:, :left], rows[row_ids, None, :].to(old_embeds.dtype),
                         old_embeds[:, left:]], dim=1,
                    )
                    hidden = backbone(inputs_embeds=student_embeds, use_cache=False).last_hidden_state
                    aligned = hidden[:, left:, :].float()
                    mse[name] += float(F.mse_loss(aligned, original_aligned, reduction="sum"))
                    totals[name] += float(F.cross_entropy(
                        head(aligned[:, :output_tokens, :].to(head.weight.dtype)).float().reshape(-1, head.weight.shape[0]),
                        labels.reshape(-1), reduction="sum",
                    ))
    from math import log

    result = {
        "artifact_sha256": artifact_hash,
        "heldout_path": str(heldout_path),
        "evaluated_new_tokens": len(samples),
        "requested_new_tokens": token_limit,
        "scored_original_tokens": positions,
        "scored_utf8_bytes": byte_total,
        "output_tokens_per_context": output_tokens,
        "bits_per_byte": {name: loss / (log(2) * byte_total) for name, loss in totals.items()},
        "hidden_mse": {name: value / (hidden_positions * weight.weight.shape[1])
                       for name, value in mse.items()},
    }
    result_path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)
    return result


def full_prefix_examples(heldout_path, old_model_path, new_model_path, sample_documents, scored_tokens):
    """Select byte-aligned prompts and shared Qwen targets for the held-out evaluation."""
    old_tokenizer = _model(old_model_path)
    new_tokenizer = _model(new_model_path)
    old_lengths, new_lengths = _lengths(old_tokenizer), _lengths(new_tokenizer)
    rng = random.Random(SEED)
    examples = []
    eligible = 0
    for text in _documents(heldout_path):
        old_ids = np.asarray(old_tokenizer.encode(text, "all"), dtype=np.int32)
        new_ids = np.asarray(new_tokenizer.encode(text, "all"), dtype=np.int32)
        if not 128 <= len(old_ids) <= 2_048 or len(new_ids) < 96:
            continue
        old_bounds = np.r_[0, np.cumsum(old_lengths[old_ids], dtype=np.int64)]
        new_bounds = np.r_[0, np.cumsum(new_lengths[new_ids], dtype=np.int64)]
        if old_bounds[-1] != new_bounds[-1] or old_bounds[-1] != len(text.encode("utf-8")):
            raise ValueError("held-out tokenizers disagree on document bytes")
        desired = int(0.7 * new_bounds[-1])
        new_cut = int(np.searchsorted(new_bounds, desired, side="right") - 1)
        old_cut = int(np.searchsorted(old_bounds, new_bounds[new_cut]))
        if (new_cut < 64 or old_cut < 64 or old_cut + scored_tokens > len(old_ids)
            or old_bounds[old_cut] != new_bounds[new_cut]):
            continue
        sample = (old_ids[:old_cut].tolist(), new_ids[:new_cut].tolist(),
                  old_ids[old_cut : old_cut + scored_tokens].tolist())
        eligible += 1
        if len(examples) < sample_documents:
            examples.append(sample)
        else:
            replacement = rng.randrange(eligible)
            if replacement < sample_documents:
                examples[replacement] = sample
        if eligible == 10_000:
            break
    if len(examples) != sample_documents:
        raise ValueError("not enough held-out documents for full-prefix evaluation")
    return examples, old_lengths


def evaluate_full(
    model_dir: Path,
    heldout_path: Path,
    source_json: Path,
    old_model_path: Path,
    new_model_path: Path,
    sample_documents: int = 256,
    scored_tokens: int = 32,
    rows_path: Path | None = None,
    mean_rows_path: Path | None = None,
    result_name: str = "full_eval.json",
    include_document_losses: bool = False,
) -> dict:
    """Score identical Qwen output tokens after full-length compressed prompts."""
    import torch
    import torch.nn.functional as F

    _verify_heldout(heldout_path)
    artifact_path = rows_path or model_dir / "rows.pt"
    artifact_hash = sha256(artifact_path.read_bytes()).hexdigest()
    result_path = model_dir / result_name
    if result_path.is_file():
        result = json.loads(result_path.read_text())
        if result.get("artifact_sha256") != artifact_hash:
            raise ValueError("full evaluation belongs to another embedding artifact")
        print(f"Using completed full-prefix evaluation: {result_path}", flush=True)
        return result

    examples, old_lengths = full_prefix_examples(
        heldout_path, old_model_path, new_model_path, sample_documents, scored_tokens,
    )

    from experiments.qwen_superbpe import QwenSuperTokenizer

    adapter = QwenSuperTokenizer(source_json, new_model_path)
    model = _load_backbone()
    backbone = model.model.language_model
    base_weight = backbone.embed_tokens.weight
    means = torch.load(mean_rows_path or model_dir / "mean_rows.pt", map_location="cpu", weights_only=True)
    if means.shape != (100_000, base_weight.shape[1]):
        raise ValueError("mean input rows have the wrong shape")
    mean_table = torch.cat([base_weight.detach(), means.to("cuda", base_weight.dtype)])
    distilled_table = extended_input_weight(
        base_weight, model_dir, rows_path=artifact_path, mean_rows_path=mean_rows_path
    )
    head = model.lm_head
    losses = {name: 0.0 for name in ("original", "mean_init", "distilled")}
    document_losses = []
    selected_input_ids = None
    if include_document_losses:
        trained = torch.load(artifact_path, map_location="cpu", weights_only=True)
        selected_input_ids = set(trained["input_ids"])
    prompt_counts = {"original": 0, "compressed": 0}
    scored_bytes = 0

    with torch.inference_mode():
        for number, (old_prefix, native_prefix, suffix) in enumerate(examples, 1):
            new_prefix = adapter.map_native_ids(native_prefix)
            prompt_counts["original"] += len(old_prefix)
            prompt_counts["compressed"] += len(new_prefix)
            document_bytes = int(old_lengths[np.asarray(suffix, dtype=np.int32)].sum())
            scored_bytes += document_bytes
            document = None
            if include_document_losses:
                document = {
                    "index": number,
                    "scored_utf8_bytes": document_bytes,
                    "new_prefix_tokens": sum(i >= BASE_MODEL_VOCAB_SIZE for i in new_prefix),
                    "selected_prefix_tokens": sum(i in selected_input_ids for i in new_prefix),
                    "loss_nats": {},
                }
            labels = torch.tensor(suffix, device="cuda")
            for name, prefix, table in (
                ("original", old_prefix, base_weight),
                ("mean_init", new_prefix, mean_table),
                ("distilled", new_prefix, distilled_table),
            ):
                inputs = torch.tensor(prefix + suffix[:-1], device="cuda")
                hidden = backbone(inputs_embeds=F.embedding(inputs[None, :], table), use_cache=False)
                positions = hidden.last_hidden_state[:, len(prefix) - 1 : len(prefix) - 1 + scored_tokens]
                logits = head(positions).float().reshape(scored_tokens, -1)
                document_loss = float(F.cross_entropy(logits, labels, reduction="sum"))
                losses[name] += document_loss
                if document is not None:
                    document["loss_nats"][name] = document_loss
            if document is not None:
                document_losses.append(document)
            if number % 64 == 0:
                print(f"Scored {number:,}/{sample_documents:,} held-out full prompts", flush=True)

    from math import log

    result = {
        "artifact_sha256": artifact_hash,
        "heldout_path": str(heldout_path),
        "documents": sample_documents,
        "scored_qwen_tokens": sample_documents * scored_tokens,
        "scored_utf8_bytes": scored_bytes,
        "prompt_tokens": prompt_counts,
        "prompt_reduction_pct": 100 * (1 - prompt_counts["compressed"] / prompt_counts["original"]),
        "bits_per_byte": {name: value / (log(2) * scored_bytes) for name, value in losses.items()},
    }
    if include_document_losses:
        result["document_losses"] = document_losses
    result_path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)
    return result
