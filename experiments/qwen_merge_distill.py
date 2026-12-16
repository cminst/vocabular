"""Token Distillation of a shared merge generator through frozen Qwen Instruct."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import math
from pathlib import Path
import shutil
import struct
import time

import torch
from torch.nn import functional as F

from experiments.qwen_instruct_distill import (
    INSTRUCT_MODEL, INSTRUCT_REVISION, INSTRUCT_WEIGHTS, INSTRUCT_SHA256, prepare_backbone,
)
from experiments.qwen_merge_generator import (
    ExpansionCatalog, MergeConfig, MergeGenerator, generated_table, hidden_pair,
)
from experiments.qwen_token_distill import BASE_REGULAR, SEED, _batches, _examples, _hidden_pair, _load_backbone


REFERENCE = Path("/data/vocabular/qwen_olmo_superbpe_10gb/distill-instruct-100k")
ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            result.update(chunk)
    return result.hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def save_torch(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".part")
    torch.save(value, temporary)
    temporary.replace(path)


def cpu_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: cpu_tree(item) for key, item in value.items()}
    if isinstance(value, list):
        return [cpu_tree(item) for item in value]
    if isinstance(value, tuple):
        return tuple(cpu_tree(item) for item in value)
    return value


def checkpoint(path, generator, optimizer, step, identity, counts, train_seconds):
    save_torch(path, dict(generator=cpu_tree(generator.state_dict()),
                         optimizer=cpu_tree(optimizer.state_dict()), step=step,
                         config_sha256=identity, counts=counts, train_seconds=train_seconds,
                         torch_rng=torch.get_rng_state(),
                         cuda_rng=([s.cpu() for s in torch.cuda.get_rng_state_all()]
                                   if torch.cuda.is_initialized() else [])))


def restore(path, generator, optimizer, identity):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["config_sha256"] != identity:
        raise ValueError("checkpoint configuration/source/data fingerprint changed")
    generator.load_state_dict(saved["generator"])
    optimizer.load_state_dict(saved["optimizer"])
    torch.set_rng_state(saved["torch_rng"])
    if saved.get("cuda_rng"):
        torch.cuda.set_rng_state_all(saved["cuda_rng"])
    return saved


def publish(output, *, stage, step=0, total=78293, counts=None, seconds=0., **extra):
    status = dict(stage=stage, completed=step, total=total,
                  at_utc=datetime.now(timezone.utc).isoformat(),
                  train_seconds=seconds, counts=counts or {}, **extra)
    if step and seconds and "eta_seconds" not in extra:
        status["eta_seconds"] = (total - step) * seconds / step
    write_json(output / "status.json", status)
    if not (output / "chart.json").exists():
        write_json(output / "chart.json", dict(
            title="Shared merge generator: Token Distillation", x_label="Optimizer update",
            protocol="Frozen Qwen Instruct; same snippets and final-layer MSE as the reference.",
            metrics=[dict(id="training-mse", label="Recent training MSE",
                          title="Final-layer MSE over the most recent logged update window",
                          precision=6, series=[dict(name="Shared generator", color="#D86B2D", points=[])])]))


def log_metric(output, record):
    with (output / "training.jsonl").open("a") as stream:
        stream.write(json.dumps(record) + "\n")
    chart = json.loads((output / "chart.json").read_text())
    points = chart["metrics"][0]["series"][0]["points"]
    points[:] = [p for p in points if p[0] < record["step"]]
    points.append([record["step"], record["recent_mse"]])
    chart["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
    write_json(output / "chart.json", chart)


def prepare(root: Path, output: Path):
    """Validate the unchanged examples and make the full ordered reference plan."""
    print("Checking the saved Instruct reference and original cached snippets", flush=True)
    output.mkdir(parents=True, exist_ok=True)
    if not (output / "brief.md").is_file():
        raise ValueError("a saved experiment brief is required before this run")
    publish(output, stage="preparing")
    reference = json.loads((REFERENCE / "model/run.json").read_text())
    data_dir = root / "distill-100k/data"
    meta = json.loads((data_dir / "data.json").read_text())
    if (reference["teacher"] != dict(model=INSTRUCT_MODEL, revision=INSTRUCT_REVISION)
            or reference["data"] != meta or reference["batch_size"] != 32
            or reference["learning_rate"] != 1e-4 or meta["token_limit"] != 100000):
        raise ValueError("the saved reference differs from the brief")
    if digest(root / "model/tokenizer.model") != meta["model_sha256"]:
        raise ValueError("SuperBPE tokenizer changed since snippet preparation")
    selected = meta["selected_native_ids"]
    if sorted(selected) != list(range(BASE_REGULAR, BASE_REGULAR + 100000)):
        raise ValueError("reference selection does not cover all 100k rows exactly once")
    catalog = ExpansionCatalog.from_tokenizer(root / "tokenizer.json", root / "model/tokenizer.model")
    print(f"Loading {meta['examples']:,} existing snippets; no corpus download or tokenization", flush=True)
    examples = _examples(data_dir / "snippets.jsonl")
    if len(examples) != meta["examples"]:
        raise ValueError("snippet count differs from reference")
    for sample in examples:
        catalog.validate(sample)
    batches = _batches(examples, 32)
    if len(batches) != reference["steps"] or len(batches) != 78293:
        raise ValueError("ordered training budget differs from reference")
    order = hashlib.sha256()
    for batch in batches:
        order.update(struct.pack("<I", len(batch)))
        order.update(struct.pack("<" + "I" * len(batch), *batch))
    mean_path = REFERENCE / "model/mean_rows.pt"
    means = torch.load(mean_path, map_location="cpu", weights_only=True)
    if means.shape != (100000, 2048):
        raise ValueError("reference embedding dimensions changed")
    rms = float(means.float().square().mean().sqrt())
    del means
    software = {}
    for name in ("torch", "transformers", "tokenizers", "fla-core"):
        try:
            software[name] = version(name)
        except PackageNotFoundError:
            software[name] = None
    paths = ["experiments/qwen_merge_generator.py", "experiments/qwen_merge_distill.py",
             "experiments/qwen_token_distill.py", "experiments/qwen_instruct_distill.py",
             "experiments/qwen_supermerge_rules.py", "scripts/train_qwen_merge_distill.py"]
    model_path = prepare_backbone(REFERENCE)
    backbone_hashes = {name: digest(model_path / name) for name in (
        "config.json", "model.safetensors.index.json", "tokenizer.json",
        "tokenizer_config.json", "chat_template.jinja")}
    backbone_hashes[INSTRUCT_WEIGHTS] = INSTRUCT_SHA256
    config = dict(
        reference=str(REFERENCE / "model/run.json"), reference_sha256=digest(REFERENCE / "model/run.json"),
        teacher=reference["teacher"], data_sha256=digest(data_dir / "data.json"),
        snippets_sha256=digest(data_dir / "snippets.jsonl"),
        tokenizer_sha256=digest(root / "tokenizer.json"), supermerges_sha256=meta["model_sha256"],
        mean_rows_sha256=digest(mean_path), ordered_batches_sha256=order.hexdigest(),
        architecture=MergeConfig(output_rms=rms).__dict__, optimizer=dict(
            name="AdamW", learning_rate=1e-4, betas=[.9, .999], epsilon=1e-8,
            weight_decay=0., scheduler=None, gradient_clipping=None),
        objective="mean_final_layer_MSE_phrase_endpoint_and_following_context",
        batch_size=32, steps=len(batches), examples=len(examples), seed=SEED,
        trainable="shared_generator_only", frozen="Qwen_backbone_original_embeddings_output_head",
        generator_precision="float32", backbone_precision="bfloat16", cpu_threads=8,
        checkpoint_interval=500, software=software,
        backbone_path=str(model_path), backbone_sha256=backbone_hashes,
        sources={path: digest(ROOT / path) for path in paths},
    )
    config_path = output / "config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError("existing run has a different configuration; use a new explicit brief/run")
    write_json(config_path, config)
    sources = output / "source"
    sources.mkdir(exist_ok=True)
    for path in paths:
        shutil.copyfile(ROOT / path, sources / Path(path).name)
    print(f"Validated {len(examples):,} snippets / {len(batches):,} unchanged batches; "
          f"max phrase {max(map(len, catalog.expansions))} pieces; reference RMS {rms:.8f}", flush=True)
    return config, meta, catalog, examples, batches


def preflight(generator, catalog, model, samples, output):
    """No optimizer update: reference alignment, finite gradients, and identity."""
    backbone, embedding = model.model.language_model, model.get_input_embeddings()
    target, student = hidden_pair(generator, catalog, backbone, embedding, samples)
    loss = F.mse_loss(student, target)
    if not torch.isfinite(loss):
        raise ValueError("nonfinite initial generator loss")
    loss.backward()
    gradients = [p.grad for p in generator.parameters()]
    if (any(g is None or not torch.isfinite(g).all() for g in gradients)
            or not any(torch.count_nonzero(g) for g in gradients)):
        raise ValueError("generator has absent, zero, or nonfinite gradients")
    if any(p.requires_grad or p.grad is not None for p in model.parameters()):
        raise ValueError("a frozen Qwen parameter received gradients")
    norm = math.sqrt(sum(float(g.double().square().sum()) for g in gradients))
    generator.zero_grad(set_to_none=True)
    # An unchanged one-token span must produce the same hidden states.
    identity_sample = dict(token_id=0, teacher=[11, 12, 13, 14], left=1, span=1, right=2)
    vector = embedding.weight[12:13].detach().float().clone().requires_grad_()
    a, b = _hidden_pair(backbone, embedding, vector, [identity_sample], {0: 0})
    identity_mse = float(F.mse_loss(a, b).detach())
    if identity_mse > 1e-8:
        raise ValueError(f"identical-input reference check failed: MSE={identity_mse}")
    # Baking must preserve the generator's output and the original ID ordering.
    native = sorted({s["token_id"] for s in samples})
    with torch.no_grad():
        direct = catalog.generate(generator, embedding, native).to("cpu", torch.bfloat16)
        baked = generated_table(generator, catalog, embedding, native, batch_size=len(native))
    torch.testing.assert_close(direct, baked, rtol=0, atol=0)
    result = dict(initial_mse=float(loss.detach()), generator_gradient_norm=norm,
                  identity_mse=identity_mse, frozen_Qwen_gradients_absent=True,
                  materialized_rows_exact=True, sample_count=len(samples))
    write_json(output / "preflight.json", result)
    print(f"Preflight passed: {json.dumps(result)}", flush=True)
    return result


def run(root: Path, output: Path, stage="all"):
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    config, meta, catalog, examples, batches = prepare(root, output)
    identity = digest(output / "config.json")
    if stage == "prepare":
        publish(output, stage="prepared", total=len(batches))
        return
    if (output / "model/run.json").exists():
        finished = json.loads((output / "model/run.json").read_text())
        if finished["config_sha256"] != identity or digest(output / "model/rows.pt") != finished["rows_sha256"]:
            raise ValueError("completed artifact configuration or row checksum changed")
        publish(output, stage="complete", step=finished["steps"], total=len(batches),
                counts=finished["counts"], seconds=finished["elapsed_seconds"])
        print(f"Already completed: {output / 'model/run.json'}", flush=True)
        return
    model_path = Path(config["backbone_path"])
    publish(output, stage="loading", total=len(batches))
    torch.manual_seed(SEED)
    generator = MergeGenerator(MergeConfig(**config["architecture"])).to("cuda")
    model = _load_backbone(model_path, None)
    backbone, embedding = model.model.language_model, model.get_input_embeddings()
    if embedding.weight.shape != (248320, 2048) or model.lm_head.weight.shape != embedding.weight.shape:
        raise ValueError("unexpected frozen Instruct embedding/head dimensions")
    write_json(output / "generator.json", generator.specification())
    optimizer = torch.optim.AdamW(generator.parameters(), lr=1e-4, weight_decay=0.)
    model_dir = output / "model"
    model_dir.mkdir(exist_ok=True)
    checkpoint_path = model_dir / "checkpoint.pt"
    start = 0
    counts = dict(snippets=0, original_snippet_tokens=0, matched_hidden_positions=0)
    seconds = 0.
    if checkpoint_path.exists():
        saved = restore(checkpoint_path, generator, optimizer, identity)
        start, counts, seconds = saved["step"], saved["counts"], saved["train_seconds"]
        if (not 0 <= start <= len(batches)
                or counts["snippets"] != sum(len(b) for b in batches[:start])):
            raise ValueError("checkpoint progress does not match the original ordered batches")
        print(f"Restored generator, Adam, RNG and exact data progress at {start:,}/{len(batches):,}", flush=True)
    elif stage != "check":
        save_torch(model_dir / "initial_generator.pt", dict(
            config=config["architecture"], generator=cpu_tree(generator.state_dict()), config_sha256=identity))
    preflight(generator, catalog, model, [examples[i] for i in batches[start if start < len(batches) else 0]], output)
    if stage == "check":
        publish(output, stage="checked", step=start, total=len(batches), counts=counts, seconds=seconds)
        return
    generator.train()
    window_numerator, window_elements, window_steps, window_seconds = 0., 0, 0, 0.
    publish(output, stage="running", step=start, total=len(batches), counts=counts, seconds=seconds)
    print(f"Training {sum(p.numel() for p in generator.parameters()):,} shared parameters; "
          "Qwen frozen; constant LR 1e-4; final-layer MSE only", flush=True)
    for index in range(start, len(batches)):
        torch.cuda.synchronize()
        began = time.perf_counter()
        samples = [examples[i] for i in batches[index]]
        optimizer.zero_grad(set_to_none=True)
        target, student = hidden_pair(generator, catalog, backbone, embedding, samples)
        loss = F.mse_loss(student, target)
        if not torch.isfinite(loss):
            raise ValueError(f"nonfinite training loss at update {index + 1}")
        loss.backward()
        optimizer.step()
        torch.cuda.synchronize()
        duration = time.perf_counter() - began
        seconds += duration
        counts["snippets"] += len(samples)
        counts["original_snippet_tokens"] += sum(len(s["teacher"]) for s in samples)
        counts["matched_hidden_positions"] += student.shape[0] * student.shape[1]
        window_numerator += float(loss.detach()) * student.numel()
        window_elements += student.numel()
        window_steps += 1
        window_seconds += duration
        step = index + 1
        if step == 1 or step % 100 == 0 or step == len(batches):
            recent = window_numerator / window_elements
            record = dict(step=step, recent_mse=recent, window_updates=window_steps,
                          seconds_per_update=window_seconds / window_steps,
                          train_seconds=seconds, **counts)
            log_metric(output, record)
            eta = (len(batches) - step) * record["seconds_per_update"]
            publish(output, stage="running", step=step, total=len(batches), counts=counts,
                    seconds=seconds, recent_mse=recent, eta_seconds=eta,
                    seconds_per_update=record["seconds_per_update"])
            print(f"Update {step:,}/{len(batches):,}: recent MSE {recent:.6f}; "
                  f"{record['seconds_per_update']:.3f}s/update; ETA {eta / 3600:.2f}h", flush=True)
            window_numerator, window_elements, window_steps, window_seconds = 0., 0, 0, 0.
        if step % 500 == 0 or step == len(batches):
            checkpoint(checkpoint_path, generator, optimizer, step, identity, counts, seconds)
            print(f"Saved latest resumable generator/Adam checkpoint at update {step:,}", flush=True)
    if counts["snippets"] != meta["examples"]:
        raise ValueError("completed pass did not score every reference snippet exactly once")
    publish(output, stage="exporting", step=len(batches), total=len(batches), counts=counts, seconds=seconds)
    save_torch(model_dir / "generator.pt", dict(
        config=config["architecture"], generator=cpu_tree(generator.state_dict()), config_sha256=identity))
    native_ids = meta["selected_native_ids"]
    rows = generated_table(generator, catalog, embedding, native_ids)
    if rows.shape != (100000, 2048) or not torch.isfinite(rows).all():
        raise ValueError("generated embedding table has invalid dimensions or values")
    save_torch(model_dir / "rows.pt", dict(
        native_ids=native_ids, input_ids=[248320 + i - BASE_REGULAR for i in native_ids],
        distilled_rows=rows, parameterization="shared_merge_generator", config_sha256=identity))
    mean_link = model_dir / "mean_rows.pt"
    if not mean_link.exists():
        mean_link.symlink_to(REFERENCE / "model/mean_rows.pt")
    backbone_link = output / "backbone"
    if not backbone_link.exists():
        backbone_link.symlink_to(REFERENCE / "backbone", target_is_directory=True)
    result = dict(data=meta, teacher=config["teacher"], batch_size=32, learning_rate=1e-4,
                  steps=len(batches), elapsed_seconds=seconds, counts=counts,
                  generator=generator.specification(), artifact_path=str(model_dir / "rows.pt"),
                  mean_rows_path=str(mean_link), token_count=100000,
                  directly_supervised_types=99997, generated_without_direct_snippets=3,
                  config_sha256=identity, rows_sha256=digest(model_dir / "rows.pt"))
    write_json(model_dir / "run.json", result)
    publish(output, stage="complete", step=len(batches), total=len(batches), counts=counts, seconds=seconds)
    with (output / "brief.md").open("a") as stream:
        stream.write(f"\nCompleted: {len(batches):,} updates, {counts['snippets']:,} snippets, "
                     f"{counts['matched_hidden_positions']:,} matched hidden positions, "
                     f"{seconds / 3600:.3f} measured training hours. Generated all 100,000 rows. "
                     f"Artifacts: {model_dir}. No scientific deviations recorded.\n")
    print(f"Completed Token Distillation and exported all 100k rows: {model_dir}", flush=True)
