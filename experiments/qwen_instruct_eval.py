"""Compare stock and SuperBPE Qwen Instruct on the same chat prompts."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
import json
from pathlib import Path
import re
from statistics import mean, median
import string
from zipfile import ZipFile

import torch
import torch.nn.functional as F
from transformers import LogitsProcessor, LogitsProcessorList

from experiments.qwen_cpt_data import digest, write_json
from experiments.qwen_instruct_benchmarks import (
    LONGBENCH_CODE_REVISION, LONGBENCH_LENGTH_BOUNDS, LONGBENCH_MAX_TOKENS,
    load_ifbench, load_longbench_v2, load_math_500, load_mmlu, longbench_v2_choice,
)
from experiments.qwen_instruct_distill import INSTRUCT_MODEL, INSTRUCT_REVISION, InstructPrompts, prepare_backbone
from experiments.qwen_superbpe import BASE_MODEL, BASE_MODEL_VOCAB_SIZE, BASE_REVISION
from experiments.qwen_token_distill import _load_backbone, extended_input_weight


IFEVAL_REVISION = "966cd89545d6b6acfd7638bc708b98261ca58e84"
LONGBENCH_REVISION = "5e628be450b7e67fb7ae6e201bd6d8f7056f7672"
GSM8K_REVISION = "740312add88f781978c0658806c59bc2815b9866"
GSM8K_TEST_SHA256 = "ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59"
DEFAULT_TASKS = ("ifeval", "qasper")
MAX_OUTPUT_TOKENS = {
    "ifeval": 1280, "qasper": 128, "hotpotqa": 32, "narrativeqa": 128, "gsm8k": 2048,
    "ifbench": 2048, "longbench-v2": 128, "math-500": 4096, "mmlu": 32,
}
PREFILL_TASKS = {"qasper", "longbench-v2"}
GREEDY_TASKS = {"longbench-v2", "mmlu"}
BATCH_SIZES = {"ifeval": 16, "gsm8k": 16, "ifbench": 16, "math-500": 16, "mmlu": 32}
SEED = 42
SAMPLING = dict(do_sample=True, temperature=1.0, top_p=1.0, top_k=20)
THINK_SAMPLING = dict(do_sample=True, temperature=1.0, top_p=0.95, top_k=20)
THINK_OUTPUT_TOKENS = {"longbench-v2": 8192, "ifeval": 4096, "gsm8k": 8192}
PRESENCE_PENALTY = 2.0


class PresencePenalty(LogitsProcessor):
    """Subtract Qwen's recommended penalty once per generated token ID."""

    def __init__(self, amount=PRESENCE_PENALTY):
        self.amount = amount

    def __call__(self, input_ids, scores):
        penalty = torch.zeros_like(scores)
        penalty.scatter_(1, input_ids, self.amount)
        return scores - penalty


def load_panels(data: Path, tasks: tuple[str, ...] = DEFAULT_TASKS) -> dict:
    panels = {}
    for task in tasks:
        if task == "ifeval":
            with (data / "ifeval.jsonl").open(encoding="utf-8") as stream:
                rows = [json.loads(line) for line in stream]
            if len(rows) != 541 or len({row["key"] for row in rows}) != len(rows):
                raise ValueError("unexpected IFEval test set")
            panels[task] = [(str(row["key"]), row["prompt"], row) for row in rows]
        elif task == "gsm8k":
            import pyarrow.parquet as pq

            test = data / "gsm8k.parquet"
            if digest(test) != GSM8K_TEST_SHA256:
                raise ValueError("GSM8K file differs from the pinned official test split")
            rows = pq.read_table(test, columns=["question", "answer"]).to_pylist()
            if len(rows) != 1319:
                raise ValueError("unexpected GSM8K test set")
            instruction = r"Please reason step by step, and put your final answer within \boxed{}."
            panels[task] = [(str(i), f"{row['question']}\n\n{instruction}", row) for i, row in enumerate(rows)]
        else:
            templates = json.loads((data / "longbench-prompts.json").read_text())
            with ZipFile(data / "longbench.zip") as archive, archive.open(f"data/{task}.jsonl") as stream:
                rows = [json.loads(line) for line in stream]
            if len(rows) != 200:
                raise ValueError(f"unexpected LongBench {task} test set")
            panels[task] = [(str(i), templates[task].format(**row), row) for i, row in enumerate(rows)]
    return panels


def ifeval_scores(doc: dict, response: str) -> dict:
    from lm_eval.tasks.ifeval.utils import process_results

    return process_results(doc, [response])


def answer_f1(answers: list[str], response: str) -> float:
    """LongBench's English token F1, maximized over reference answers."""
    punctuation = str.maketrans("", "", string.punctuation)

    def words(text):
        return re.sub(r"\b(a|an|the)\b", " ", text.lower().translate(punctuation)).split()

    scored = []
    predicted = words(response)
    for answer in answers:
        reference = words(answer)
        match = sum((Counter(predicted) & Counter(reference)).values())
        scored.append(2 * match / (len(predicted) + len(reference)) if match else 0.0)
    return max(scored)


def gsm8k_prediction(response: str):
    from math_verify import ExprExtractionConfig, LatexExtractionConfig, parse

    return parse(response, extraction_config=[LatexExtractionConfig(boxed_match_priority=0),
                                              ExprExtractionConfig()], fallback_mode="no_fallback")


def gsm8k_scores(doc: dict, response: str) -> dict:
    from math_verify import ExprExtractionConfig, parse, verify

    gold_text = doc["answer"].rsplit("#### ", 1)[1].strip()
    gold = parse(gold_text, extraction_config=[ExprExtractionConfig()], fallback_mode="no_fallback")
    if not gold:
        raise ValueError(f"could not parse the reference GSM8K answer {gold_text!r}")
    predicted = gsm8k_prediction(response)
    return {"accuracy": bool(predicted and verify(gold, predicted)), "answer_parsed": bool(predicted)}


def math_500_gold(answer: str):
    from math_verify import LatexExtractionConfig, parse

    return parse(f"$\\boxed{{{answer}}}$", extraction_config=[LatexExtractionConfig(boxed_match_priority=0)],
                 fallback_mode="no_fallback")


def math_500_scores(doc: dict, response: str) -> dict:
    from math_verify import ExprExtractionConfig, LatexExtractionConfig, parse, verify

    predicted = parse(response, extraction_config=[LatexExtractionConfig(boxed_match_priority=0),
                                                    ExprExtractionConfig()], fallback_mode="no_fallback")
    return {"accuracy": bool(predicted and verify(doc["gold"], predicted)), "answer_parsed": bool(predicted)}


def score_response(task: str, doc: dict, response: str) -> dict:
    if task == "ifeval":
        return ifeval_scores(doc, response)
    if task == "gsm8k":
        return gsm8k_scores(doc, response)
    if task == "math-500":
        return math_500_scores(doc, response)
    if task == "mmlu":
        match = re.search(r"([ABCD])", response)
        return {"accuracy": bool(match and match[1] == doc["answer"]), "answer_parsed": bool(match)}
    return {"answer_f1": answer_f1(doc["answers"], response)}


@torch.inference_mode()
def generate(model, tokenizer, table, encoded: Sequence[list[int]], max_tokens: int, seed: int, *,
             greedy: bool = False, stopping_criteria=None, thinking: bool = False,
             traces: list[dict] | None = None) -> list[tuple[str, bool]]:
    width = max(map(len, encoded))
    pad = tokenizer.pad_token_id
    if pad is None:
        pad = tokenizer.eos_token_id
    ids = torch.tensor([[pad] * (width - len(row)) + row for row in encoded], device=model.device)
    mask = torch.arange(width, device=model.device)[None, :] >= torch.tensor(
        [width - len(row) for row in encoded], device=model.device,
    )[:, None]
    if width + max_tokens > model.config.text_config.max_position_embeddings:
        raise ValueError("evaluation input exceeds the Instruct model context window")
    torch.manual_seed(seed)
    sampling = dict(do_sample=False, temperature=None, top_p=None, top_k=None) if greedy else (
        THINK_SAMPLING if thinking else SAMPLING
    )
    output = model.generate(
        inputs_embeds=F.embedding(ids, table), attention_mask=mask.long(), use_cache=True,
        max_new_tokens=max_tokens, pad_token_id=pad, eos_token_id=tokenizer.eos_token_id,
        logits_processor=None if greedy else LogitsProcessorList([PresencePenalty(1.5 if thinking else PRESENCE_PENALTY)]),
        stopping_criteria=stopping_criteria, **sampling,
    )
    reached_cap = (~(output == tokenizer.eos_token_id).any(dim=1) & (output.shape[-1] == max_tokens)).tolist()
    texts = tokenizer.batch_decode(output, skip_special_tokens=True)
    if traces is not None:
        eos = output == tokenizer.eos_token_id
        generated = torch.where(eos.any(dim=1), eos.int().argmax(dim=1) + 1, output.shape[-1]).tolist()
        for raw_text, count in zip(texts, generated, strict=True):
            reasoning, marker, final = raw_text.partition("</think>")
            traces.append(dict(reasoning=reasoning, closed_thinking=bool(marker),
                               final=final, generated_tokens=count))
    if thinking:
        texts = [text.partition("</think>")[2].strip() for text in texts]
    return list(zip(texts, reached_cap, strict=True))


@torch.inference_mode()
def paired_prefill(model, tables, inputs) -> dict:
    """Time unpadded KV-cache prefills in alternating order on one GPU."""
    ids = {arm: torch.tensor([row], device=model.device) for arm, row in inputs.items()}
    times = {arm: [] for arm in inputs}
    for iteration in range(4):
        order = list(inputs) if iteration % 2 == 0 else list(reversed(inputs))
        for arm in order:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            model(inputs_embeds=F.embedding(ids[arm], tables[arm]), use_cache=True, logits_to_keep=1)
            end.record()
            end.synchronize()
            if iteration:
                times[arm].append(start.elapsed_time(end))
    return {arm: median(samples) for arm, samples in times.items()}


def summarize(task: str, rows: list[dict], arms=("stock", "compressed")) -> dict:
    results = {}
    measured_prefill = task in PREFILL_TASKS and "prefill_ms" in rows[0]["stock"]
    for arm in arms:
        items = [row[arm] for row in rows]
        scores = {"input_tokens": sum(item["input_tokens"] for item in items)}
        for key in items[0]["scores"]:
            values = [item["scores"][key] for item in items]
            scores[key] = mean(v for row in values for v in row) if isinstance(values[0], list) else mean(values)
        if all("reached_generation_cap" in item for item in items):
            scores["generation_cap_rate"] = mean(item["reached_generation_cap"] for item in items)
        if measured_prefill:
            scores["median_prefill_ms"] = median(item["prefill_ms"] for item in items)
            scores["total_prefill_ms"] = sum(item["prefill_ms"] for item in items)
        results[arm] = scores
    stock, compressed = results["stock"], results[arms[-1]]
    if any(results[arm]["input_tokens"] != compressed["input_tokens"] for arm in arms[1:]):
        raise ValueError("compressed arms received different token budgets")
    results["input_tokens_saved_fraction"] = 1 - compressed["input_tokens"] / stock["input_tokens"]
    if measured_prefill:
        results["prefill_speedup"] = stock["total_prefill_ms"] / compressed["total_prefill_ms"]
    return results


def transfer_table(root: Path, model_dir: Path, original, supermerge_sha256: str):
    """Load the Base Token Distillation embeddings using their original IDs."""
    base = root / "distill-100k/model"
    rows_path = base / "rows.pt"
    report = json.loads((base / "run.json").read_text())
    expected_teacher = {"model": BASE_MODEL, "revision": BASE_REVISION}
    if (report["data"]["model_sha256"] != supermerge_sha256
        or report.get("teacher", expected_teacher) != expected_teacher):
        raise ValueError("Base embeddings belong to a different checkpoint or SuperBPE vocabulary")
    payload = torch.load(rows_path, mmap=True, map_location="cpu", weights_only=True)
    ids = payload["input_ids"]
    expected = range(BASE_MODEL_VOCAB_SIZE, BASE_MODEL_VOCAB_SIZE + 100_000)
    if sorted(ids) != list(expected) or payload["distilled_rows"].shape != (len(expected), original.shape[1]):
        raise ValueError("Base embeddings do not cover the exact 100k input token IDs")
    if not torch.isfinite(payload["distilled_rows"]).all():
        raise ValueError("Base embeddings contain nonfinite values")
    return extended_input_weight(original, model_dir, rows_path=rows_path), digest(rows_path)


def evaluate(root: Path, output: Path, *, limit: int | None = None,
             smoke: bool = False, transfer: bool = False, compare_all: bool = False,
             tasks: tuple[str, ...] = DEFAULT_TASKS, on_progress=None,
             rows_path: Path | None = None, evaluation_path: Path | None = None,
             measure_prefill: bool = True, user_only: bool = False, thinking: bool = False,
             include_starting: bool = False) -> None:
    model_dir = output / "model"
    data = output / "evaluation/data"
    evaluation = evaluation_path or output / "evaluation"
    if rows_path is not None and (evaluation_path is None or smoke or transfer or compare_all):
        raise ValueError("alternate rows require a distinct output and stock-vs-compressed evaluation")
    if limit is not None and limit < 1:
        raise ValueError("smoke evaluation limit must be positive")
    if transfer and compare_all:
        raise ValueError("choose either the transfer comparison or all four variants")
    trained = model_dir / "run.json"
    if compare_all or not (smoke or transfer):
        if not trained.is_file():
            raise ValueError("Instruct distillation did not complete")
        report = json.loads(trained.read_text())
        if report["teacher"] != {"model": INSTRUCT_MODEL, "revision": INSTRUCT_REVISION}:
            raise ValueError("the saved embeddings have a different teacher")
    if not tasks or len(set(tasks)) != len(tasks) or not set(tasks) <= MAX_OUTPUT_TOKENS.keys():
        raise ValueError("choose one or more distinct supported tasks")
    if thinking and any(task not in THINK_OUTPUT_TOKENS for task in tasks):
        raise ValueError("thinking mode is configured for LongBench v2, IFEval and GSM8K")
    if include_starting and rows_path is None:
        raise ValueError("starting-row comparison requires an adapted checkpoint")
    prefill_tasks = set(tasks) & PREFILL_TASKS if measure_prefill else set()
    added_tasks = {"ifbench", "longbench-v2", "math-500", "mmlu"}
    panels = load_panels(data, tuple(task for task in tasks if task not in added_tasks))
    extra_manifest = {}
    if "ifbench" in tasks:
        panels["ifbench"], score_ifbench, extra_manifest["ifbench"] = load_ifbench(data)
    if "math-500" in tasks:
        from importlib.metadata import version

        panels["math-500"], extra_manifest["math-500"] = load_math_500(data)
        extra_manifest["math-500"]["math_verify_version"] = version("math-verify")
        for key, _, doc in panels["math-500"]:
            doc["gold"] = math_500_gold(doc["answer"])
            if not doc["gold"]:
                raise ValueError(f"could not parse the MATH-500 reference answer for {key}")
    if "mmlu" in tasks:
        panels["mmlu"], extra_manifest["mmlu"] = load_mmlu(root)
    model_path = prepare_backbone(output)
    prompts = InstructPrompts(root, model_path)
    if user_only:
        from experiments.qwen_dolci_roles import encode_user_prompt

    def encode_messages(messages):
        if user_only:
            original, compressed, _ = encode_user_prompt(prompts, messages, thinking)
            return original, compressed
        return prompts.encode(messages, thinking=thinking)

    max_outputs = {task: (THINK_OUTPUT_TOKENS if thinking else MAX_OUTPUT_TOKENS)[task] for task in tasks}
    encoded_longbench = {}
    if "longbench-v2" in tasks:
        config = json.loads((model_path / "config.json").read_text())
        max_context = min(LONGBENCH_MAX_TOKENS, config["text_config"]["max_position_embeddings"] -
                          max_outputs["longbench-v2"])
        print(f"Selecting complete LongBench v2 prompts through {max_context:,} stock tokens", flush=True)
        panels["longbench-v2"], encoded_longbench, extra_manifest["longbench-v2"] = load_longbench_v2(
            data, prompts, limit, max_context, thinking=thinking,
            encode_pair=encode_messages if user_only else None,
        )
        print(f"Selected {len(encoded_longbench):,} LongBench v2 prompts", flush=True)
    model = _load_backbone(model_path, None)
    original = model.get_input_embeddings().weight
    supermerge_sha256 = digest(root / "model/tokenizer.model")
    tables = {"stock": original}
    use_mean_only = smoke and not (transfer or compare_all)
    if use_mean_only or transfer or compare_all:
        means = torch.load(model_dir / "mean_rows.pt", map_location="cpu", weights_only=True)
        mean_table = torch.cat((original, means.to(original)))
        tables["compressed" if use_mean_only else "mean"] = mean_table
    if transfer or compare_all:
        tables["base_transfer"], base_rows_sha256 = transfer_table(root, model_dir, original, supermerge_sha256)
        evaluation = evaluation / ("all-variants" if compare_all else "transfer")
    if include_starting:
        tables["starting_compressed"] = extended_input_weight(original, model_dir)
    if compare_all or not (smoke or transfer):
        tables["compressed"] = extended_input_weight(original, model_dir, rows_path=rows_path)
    if tasks != DEFAULT_TASKS:
        evaluation = evaluation / "-".join(tasks)
    if smoke:
        evaluation = evaluation / "smoke"
    evaluation.mkdir(parents=True, exist_ok=True)
    manifest = dict(
        model=INSTRUCT_MODEL, revision=INSTRUCT_REVISION, thinking=thinking, seed=SEED, smoke_mean_rows=use_mean_only,
        embedding_sha256=digest(rows_path or model_dir / ("mean_rows.pt" if use_mean_only or transfer else "rows.pt")),
        supermerge_sha256=supermerge_sha256,
        ifeval_revision=IFEVAL_REVISION, longbench_revision=LONGBENCH_REVISION,
        longbench_code_revision=LONGBENCH_CODE_REVISION,
        sampling={**(THINK_SAMPLING if thinking else SAMPLING),
                  "presence_penalty": 1.5 if thinking else PRESENCE_PENALTY},
        max_new_tokens=max_outputs, limit=limit,
        gpu=torch.cuda.get_device_name(), torch_version=str(torch.__version__),
        prefill="Median of three warm runs per prompt and arm, batch size 1" if prefill_tasks else None,
    )
    if "gsm8k" in tasks:
        from importlib.metadata import version

        manifest["gsm8k"] = dict(revision=GSM8K_REVISION, dataset_sha256=GSM8K_TEST_SHA256,
                                 math_verify_version=version("math-verify"), shots=0, samples_per_problem=1)
    if transfer or compare_all:
        manifest["base_rows_sha256"] = base_rows_sha256
    if compare_all:
        manifest["mean_rows_sha256"] = digest(model_dir / "mean_rows.pt")
    if include_starting:
        manifest["starting_rows_sha256"] = digest(model_dir / "rows.pt")
    if user_only:
        manifest["compression"] = "user_message_content"
    if not thinking:
        for task in GREEDY_TASKS & extra_manifest.keys():
            extra_manifest[task]["sampling"] = {"do_sample": False}
    manifest.update(extra_manifest)
    manifest_path = evaluation / "config.json"
    if manifest_path.is_file() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError("evaluation directory belongs to a different setup")
    write_json(manifest_path, manifest)
    for task in tasks:
        panel = panels[task]
        result = evaluation / f"{task}.json"
        if result.is_file():
            continue
        selected = panel[:limit]
        batch_size = BATCH_SIZES.get(task, 1)
        progress = evaluation / f"{task}.progress.json"
        rows = json.loads(progress.read_text()) if progress.is_file() else []
        if ([row["id"] for row in rows] != [key for key, _, _ in selected[:len(rows)]]
            or (len(rows) % batch_size and len(rows) != len(selected))):
            raise ValueError(f"saved {task} progress does not match the evaluation panel")
        if task in ("ifeval", "ifbench"):
            import langdetect

            langdetect.DetectorFactory.seed = SEED
        for start in range(len(rows), len(selected), batch_size):
            batch = selected[start:start + batch_size]
            if task == "longbench-v2":
                pairs = [encoded_longbench[key] for key, _, _ in batch]
            else:
                pairs = [encode_messages([{"role": "user", "content": text}]) for _, text, _ in batch]
            original_ids, compressed_ids = zip(*pairs, strict=True)
            encoded = {arm: original_ids if arm == "stock" else compressed_ids for arm in tables}
            outputs = {
                arm: generate(model, prompts.tokenizer, table, encoded[arm],
                              manifest["max_new_tokens"][task], SEED + start,
                              greedy=task in GREEDY_TASKS and not thinking, thinking=thinking)
                for arm, table in tables.items()
            }
            for position, (key, text, doc) in enumerate(batch):
                row = dict(id=key, prompt_bytes=len(text.encode("utf-8")))
                inputs = {arm: items[position] for arm, items in encoded.items()}
                speed = paired_prefill(model, tables, inputs) if task in prefill_tasks else {}
                if task == "longbench-v2":
                    row.update(doc)
                for arm, ids in inputs.items():
                    response, reached_cap = outputs[arm][position]
                    if task == "ifbench":
                        scores = score_ifbench(doc, response)
                    elif task == "longbench-v2":
                        choice = longbench_v2_choice(response)
                        scores = {"accuracy": choice == doc["answer"], "answer_parsed": choice is not None}
                    else:
                        scores = score_response(task, doc, response)
                    row[arm] = dict(input_tokens=len(ids), response=response,
                                    scores=scores, reached_generation_cap=reached_cap)
                    if speed:
                        row[arm]["prefill_ms"] = speed[arm]
                rows.append(row)
            write_json(progress, rows)
            if len(rows) % (64 if batch_size > 1 else 25) == 0 or len(rows) == len(selected):
                print(f"{task}: {len(rows):,}/{len(selected):,} paired prompts", flush=True)
                if on_progress is not None:
                    on_progress(len(rows), len(selected))
        scores = summarize(task, rows, tuple(tables))
        payload = dict(task=task, examples=len(rows), scores=scores, samples=rows)
        if task == "longbench-v2":
            payload["by_stock_input_length"] = []
            lower = 0
            for upper in LONGBENCH_LENGTH_BOUNDS:
                group = [row for row in rows if lower < row["stock"]["input_tokens"] <= upper]
                if group:
                    payload["by_stock_input_length"].append(dict(
                        min_exclusive=lower, max_inclusive=upper, examples=len(group),
                        scores=summarize(task, group, tuple(tables)),
                    ))
                lower = upper
        write_json(result, payload)
        progress.unlink(missing_ok=True)
        print(f"{task}: {scores}", flush=True)
