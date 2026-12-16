"""Pinned LongBench v2 and IFBench inputs and scoring for Qwen Instruct."""

from importlib.metadata import distribution
import json
from pathlib import Path
import random
import re
import runpy
import subprocess

from experiments.qwen_cpt_data import digest


LONGBENCH_V2_REVISION = "2b48e494f2c7a2f0af81aae178e05c7e1dde0fe9"
LONGBENCH_V2_EXAMPLES = 503
LONGBENCH_CODE_REVISION = "2e00731f8d0bff23dc4325161044d0ed8af94c1e"
LONGBENCH_MAX_TOKENS = 65_536
LONGBENCH_LENGTH_BOUNDS = (16_384, 32_768, LONGBENCH_MAX_TOKENS)
IFBENCH_REVISION = "488918665d53f867fa908a293769ec6e71e74aec"
MATH_500_REVISION = "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be"
MMLU_REFERENCE = Path("distill-100k/base_benchmarks/original/mmlu_redux_generative/results.json")
MATH_PROMPT = r"Please reason step by step, and put your final answer within \boxed{}."


def cached_file(path: Path, url: str, sha256: str) -> Path:
    if path.is_file():
        if digest(path) != sha256:
            raise ValueError(f"cached benchmark input differs from the pinned revision: {path}")
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".download")
    subprocess.run(
        ["curl", "--fail", "--silent", "--show-error", "--location", "--retry", "2",
         "--connect-timeout", "15", "--max-time", "300", "--output", str(temporary), url],
        check=True,
    )
    if digest(temporary) != sha256:
        raise ValueError(f"downloaded benchmark input differs from the pinned revision: {url}")
    temporary.replace(path)
    return path


def longbench_v2_prompts(data: Path, keys: set[str] | None = None):
    dataset = cached_file(
        data / "longbench-v2.json",
        f"https://huggingface.co/datasets/zai-org/LongBench-v2/resolve/{LONGBENCH_V2_REVISION}/data.json",
        "15d61c22d92c96900b3c4948b6aeea218d3214b676a65df48e7b8555604c7fe2",
    )
    template = cached_file(
        data / "longbench-v2-prompt.txt",
        f"https://raw.githubusercontent.com/THUDM/LongBench/{LONGBENCH_CODE_REVISION}/prompts/0shot.txt",
        "68a162252bc9ff71d5d7abca3d69bb31aac3c35f832d657a2866f2018b8a6950",
    ).read_text(encoding="utf-8")
    docs = json.loads(dataset.read_bytes())
    if len(docs) != LONGBENCH_V2_EXAMPLES or len({doc["_id"] for doc in docs}) != LONGBENCH_V2_EXAMPLES:
        raise ValueError("unexpected LongBench v2 evaluation set")
    fields = {"Q": "question", **{f"C_{choice}": f"choice_{choice}" for choice in "ABCD"}}
    placeholders = re.compile(r"\$(Q|C_[A-D])\$")
    before, _, after = template.partition("$DOC$")
    for doc in docs:
        key = doc["_id"]
        if keys is not None and key not in keys:
            continue
        prefix = placeholders.sub(lambda match: doc[fields[match[1]]], before)
        suffix = placeholders.sub(lambda match: doc[fields[match[1]]], after)
        context = doc["context"]
        metadata = {field: doc[field] for field in ("answer", "domain", "difficulty", "length")}
        yield key, prefix + context + suffix, metadata, (len(prefix), len(prefix) + len(context))


def load_longbench_v2(data: Path, prompts, limit: int | None, max_context: int, *,
                      thinking: bool = False, encode_pair=None) -> tuple:
    panel, encoded, excluded = [], {}, 0
    for key, text, metadata, _ in longbench_v2_prompts(data):
        messages = [{"role": "user", "content": text}]
        encoding = prompts.tokenize(messages, thinking=thinking)
        if len(encoding) > max_context:
            excluded += 1
            continue
        encoded[key] = encode_pair(messages) if encode_pair else (encoding.ids, prompts.compress(encoding))
        panel.append((key, text, metadata))
        if len(panel) == limit:
            break
    if not panel:
        raise ValueError("no full LongBench v2 prompts fit the input token budget")
    return panel, encoded, dict(
        revision=LONGBENCH_V2_REVISION, code_revision=LONGBENCH_CODE_REVISION, source_examples=LONGBENCH_V2_EXAMPLES,
        max_stock_input_tokens=max_context, excluded_over_context=excluded, eligible_ids=list(encoded),
        length_bounds=list(LONGBENCH_LENGTH_BOUNDS), prompt="official zero-shot direct answer",
    )


def longbench_v2_choice(response: str) -> str | None:
    response = response.replace("*", "")
    match = re.search(r"The correct answer is \(([A-D])\)", response)
    if match is None:
        match = re.search(r"The correct answer is ([A-D])", response)
    return match[1] if match else None


def load_math_500(data: Path) -> tuple:
    checksum = "35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132"
    path = cached_file(
        data / "math-500.jsonl",
        f"https://huggingface.co/datasets/HuggingFaceH4/MATH-500/resolve/{MATH_500_REVISION}/test.jsonl",
        checksum,
    )
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    if len(rows) != 500 or len({row["unique_id"] for row in rows}) != 500:
        raise ValueError("unexpected MATH-500 test set")
    panel = [(row["unique_id"], f"{row['problem']}\n\n{MATH_PROMPT}", row) for row in rows]
    return panel, dict(revision=MATH_500_REVISION, dataset_sha256=checksum, shots=0, samples_per_problem=1)


def load_mmlu(root: Path) -> tuple:
    reference = root / MMLU_REFERENCE
    report = json.loads(reference.read_text())
    panel = []
    for subject, samples in sorted(report["samples"].items()):
        for sample in samples:
            question = sample["arguments"][0][0]
            answer = sample["target"]
            if answer not in ("A", "B", "C", "D") or not question.endswith("correct letter:"):
                raise ValueError(f"unexpected MMLU prompt or target in {subject}")
            panel.append((f"{subject}/{sample['doc_id']}", question, {"answer": answer, "subject": subject}))
    if len(panel) != 5330 or len({key for key, _, _ in panel}) != 5330:
        raise ValueError("unexpected filtered MMLU-Redux panel")
    return panel, dict(reference_sha256=digest(reference), shots=0, answer_regex="([ABCD])")


def load_ifbench(data: Path) -> tuple:
    from ifbench import data_path

    package = distribution("ifbench")
    provenance = json.loads(package.read_text("direct_url.json") or "{}")
    if provenance.get("vcs_info", {}).get("commit_id") != IFBENCH_REVISION:
        raise ValueError(f"install IFBench from Git revision {IFBENCH_REVISION}")
    questions = Path(data_path())
    expected = "a2bf7b8e7ed11d39c65b4ec781da8b99663ed0121f97033d70fcecb61f8a9d85"
    if digest(questions) != expected:
        raise ValueError("IFBench test file differs from the pinned revision")
    verifier = cached_file(
        data / "ifbench-evaluation.py",
        f"https://raw.githubusercontent.com/allenai/IFBench/{IFBENCH_REVISION}/evaluation_lib.py",
        "3c37d11cf10718ec90ca14c5873a8ae7d1b666417a39ded498f835699961b533",
    )
    official = runpy.run_path(str(verifier))
    docs = [json.loads(line) for line in questions.read_text(encoding="utf-8").splitlines()]
    if len(docs) != 300 or len({doc["key"] for doc in docs}) != 300:
        raise ValueError("unexpected IFBench test set")

    def score(doc, response):
        item = official["InputExample"](
            key=doc["key"], instruction_id_list=doc["instruction_id_list"],
            prompt=doc["prompt"], kwargs=doc["kwargs"].copy(),
        )
        scores = {}
        # The official verifiers can draw defaults from Python's RNG. Use the
        # same seed for a prompt in every arm, including across resumed runs.
        for mode in ("strict", "loose"):
            random.seed(f"{doc['key']}:{mode}")
            result = official[f"test_instruction_following_{mode}"](item, {item.prompt: response})
            scores[f"prompt_level_{mode}_acc"] = result.follow_all_instructions
            scores[f"inst_level_{mode}_acc"] = result.follow_instruction_list
        return scores

    panel = [(str(doc["key"]), doc["prompt"], doc) for doc in docs]
    return panel, score, dict(revision=IFBENCH_REVISION, version=package.version, dataset_sha256=expected)
