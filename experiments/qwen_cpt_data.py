"""Prepare matched original-Qwen and SuperBPE-prefix training windows."""

from concurrent.futures import ProcessPoolExecutor
from hashlib import file_digest
import json
import multiprocessing
from pathlib import Path
import random

import numpy as np

from experiments.qwen_boundary_audit import byte_decoder
from experiments.qwen_superbpe import QwenSuperTokenizer
from experiments.qwen_supermerge_rules import ENCODING, complete_pretokens


WINDOW = 4096
SEED = 42
SHARDS = 64
IGNORE = -100


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def write_json(path: Path, data: dict) -> None:
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(path)


class WindowBuilder:
    def __init__(self, root: Path):
        source = root / "tokenizer.json"
        spec = json.loads(source.read_text())
        self.extended = QwenSuperTokenizer(source, root / "model/tokenizer.model")
        self.original = self.extended.original
        decoder = byte_decoder()
        self.token_bytes = {
            index: bytes(decoder[c] for c in piece)
            for piece, index in spec["model"]["vocab"].items()
        }
        self.token_bytes.update(
            (token["id"], token["content"].encode()) for token in spec["added_tokens"]
        )
        self.eot = self.original.token_to_id("<|endoftext|>")

    def mixed(self, ids: np.ndarray, eligible: list[bool], ends: np.ndarray, raw: bytes, fraction: float):
        """Merge complete original pretokens in the prefix and label the surviving boundaries."""
        raw_bytes = np.frombuffer(raw, dtype=np.uint8)
        candidates = np.flatnonzero(raw_bytes[ends[:-1]] & 0xc0 != 0x80)
        cut = int(candidates[np.argmin(abs(ends[candidates] - fraction * len(raw)))]) + 1
        prefix_ids, prefix_ends = self.extended.merge_qwen(ids[:cut], eligible[:cut])
        if prefix_ends[-1] != cut or self.extended.decode_bytes(prefix_ids) != raw[:ends[cut - 1]]:
            raise ValueError("SuperBPE prefix does not reconstruct the original bytes")
        prefix_labels = ids[prefix_ends]
        suffix_ids = ids[cut:]
        inputs = np.concatenate((prefix_ids, suffix_ids[:-1]))
        labels = np.concatenate((prefix_labels, suffix_ids[1:]))
        if len(inputs) != len(labels) or len(inputs) >= WINDOW:
            raise ValueError("mixed window has inconsistent input or target positions")
        return inputs, labels

    def windows(self, corpus: Path, start: int, stop: int, count: int, seed: int):
        """Pack original Qwen tokens with EOT separators and preserve UTF-8 cuts."""
        def documents(stream):
            while stream.tell() < stop and (line := stream.readline()):
                yield json.loads(line)["text"]

        with corpus.open("rb") as stream:
            if start:
                stream.seek(start - 1)
                if stream.read(1) != b"\n":
                    stream.readline()
            yield from self.pack(documents(stream), count, seed)

    def pack(self, documents, count: int, seed: int):
        """Build exactly count matched windows from a stream of normalized documents."""
        rng = random.Random(seed)
        tokens = []
        eligible = []
        raw = bytearray()
        emitted = 0
        for doc in documents:
            encoding = self.original.encode(doc, add_special_tokens=False)
            ids = encoding.ids
            content = b"".join(self.token_bytes[token] for token in ids)
            if content != doc.encode():
                raise ValueError("Qwen tokens do not reconstruct document bytes")
            tokens.extend(ids)
            tokens.append(self.eot)
            eligible.extend(complete_pretokens(ids, encoding.word_ids, self.extended.regular_base))
            eligible.append(False)
            raw.extend(content)
            raw.extend(self.token_bytes[self.eot])
            while len(tokens) >= WINDOW:
                ids = np.asarray(tokens[:WINDOW], dtype=np.int32)
                ends = np.cumsum([len(self.token_bytes[token]) for token in ids])
                end = int(ends[-1])
                take = WINDOW
                if end == len(raw) or raw[end] & 0xc0 != 0x80:
                    mixed, labels = self.mixed(ids, eligible[:WINDOW], ends, bytes(raw[:end]), rng.uniform(0.1, 0.9))
                    yield ids, mixed, labels
                    emitted += 1
                    if emitted == count:
                        return
                else:
                    # Start the next candidate at a complete character.
                    while end < len(raw) and raw[end] & 0xc0 == 0x80:
                        end += len(self.token_bytes[tokens[take]])
                        take += 1
                del tokens[:take]
                del eligible[:take]
                del raw[:end]
        raise ValueError(f"ran out of documents after {emitted:,} of {count:,} windows")


_builder = None


def _init_worker(root: Path) -> None:
    global _builder
    _builder = WindowBuilder(root)


def _prepare_shard(job: tuple) -> dict:
    index, corpus, path, start, stop, count = job
    record = path.with_suffix(".json")
    expected = dict(index=index, start=start, stop=stop, windows=count, path=path.name)
    if record.is_file() and path.is_file():
        saved = json.loads(record.read_text())
        if any(saved.get(key) != value for key, value in expected.items()):
            raise ValueError(f"prepared shard does not match configuration: {path}")
        return saved
    windows = _builder.windows(corpus, start, stop, count, SEED + index)
    result = dict(expected, **save_windows(path, count, windows))
    write_json(record, result)
    return result


def save_windows(path: Path, count: int, windows) -> dict:
    temporary = path.with_suffix(".partial")
    data = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.int32, shape=(count, 3, WINDOW))
    retained = mixed_positions = written = 0
    for row, (ids, mixed, labels) in enumerate(windows):
        data[row, 0] = ids
        data[row, 1:] = IGNORE
        data[row, 1, :len(mixed)] = mixed
        data[row, 2, :len(labels)] = labels
        retained += int(np.count_nonzero(labels != IGNORE))
        mixed_positions += len(mixed)
        written += 1
    if written != count:
        raise ValueError(f"expected {count:,} windows, wrote {written:,}")
    data.flush()
    del data
    temporary.replace(path)
    return dict(retained_targets=retained, mixed_input_positions=mixed_positions)


def prepare(root: Path, output: Path, source_tokens: int, workers: int) -> dict:
    corpus = root / "train.jsonl"
    windows = source_tokens // WINDOW
    if windows < SHARDS:
        raise ValueError(f"need at least {SHARDS * WINDOW:,} source tokens")
    output.mkdir(parents=True, exist_ok=True)
    metadata = json.loads((root / "train_meta.json").read_text())
    expected_hash = metadata["text_sha256"]
    config = dict(
        format=1, corpus=metadata["dataset"], corpus_sha256=expected_hash,
        tokenizer_sha256=digest(root / "tokenizer.json"),
        superbpe_sha256=digest(root / "model/tokenizer.model"),
        window=WINDOW, windows=windows, seed=SEED, shards=SHARDS, cut_range=[0.1, 0.9],
        prefix_encoding=ENCODING,
    )
    config_path = output / "config.json"
    manifest = output / "data.json"
    if config_path.is_file():
        saved = json.loads(config_path.read_text())
        legacy = {key: value for key, value in config.items() if key != "prefix_encoding"}
        if saved == legacy and manifest.is_file():
            return json.loads(manifest.read_text())
        if saved != config:
            raise ValueError(f"requested input differs from prepared data at {output}")
        if manifest.is_file():
            return json.loads(manifest.read_text())
    else:
        if digest(corpus) != expected_hash:
            raise ValueError("OLMoMix corpus does not match the cached corpus manifest")
        write_json(config_path, config)

    rng = random.Random(SEED)
    width = corpus.stat().st_size // SHARDS
    jobs = []
    for index in range(SHARDS):
        count = windows // SHARDS + int(index < windows % SHARDS)
        start = index * width + rng.randrange(width // 2)
        jobs.append((index, corpus, output / f"shard-{index:02d}.npy", start, (index + 1) * width, count))
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                             initializer=_init_worker, initargs=(root,)) as pool:
        shards = []
        for shard in pool.map(_prepare_shard, jobs):
            shards.append(shard)
            print(f"Prepared shard {len(shards)}/{SHARDS}", flush=True)
    baseline = windows * (WINDOW - 1)
    retained = sum(shard["retained_targets"] for shard in shards)
    result = dict(config, files=shards, source_tokens=windows * WINDOW,
                  baseline_targets=baseline, retained_targets=retained,
                  supervision_retention=retained / baseline)
    write_json(manifest, result)
    print(f"Prepared {result['source_tokens']:,} source tokens. Retention {retained / baseline:.2%}.", flush=True)
    return result
