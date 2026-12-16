"""Comparable original-Qwen-token likelihoods with compressed input contexts."""

from dataclasses import dataclass
import gc
import hashlib
import json
import math
from pathlib import Path
import time


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


@dataclass
class Prediction:
    inputs: list[int]
    positions: list[int]
    labels: list[int]
    original_positions: list[int]


def text_predictions(original, merged, ends):
    """Paper Appendix H.1 accounting, including targets inside merged spans.

    A main pass predicts the first ID of each following element. Each merged
    element also gets one causal pass over its uncompressed constituents,
    preceded by the compressed earlier elements. This single pass scores all
    its internal targets, equivalent to the paper's per-target prefix passes.
    """
    if len(original) < 2 or len(merged) != len(ends):
        raise ValueError('invalid original/compressed sequence lengths')
    starts = [0, *ends[:-1]]
    if ends[-1] != len(original) or any(b <= a for a, b in zip(starts, ends)):
        raise ValueError('invalid compressed element boundaries')
    jobs = []
    if len(merged) > 1:
        targets = starts[1:]
        jobs.append(Prediction(merged[:-1], list(range(len(merged) - 1)),
                               [original[i] for i in targets], targets))
    for element, (start, end) in enumerate(zip(starts, ends)):
        if end - start > 1:
            targets = list(range(start + 1, end))
            jobs.append(Prediction(merged[:element] + original[start:end - 1],
                                   list(range(element, element + len(targets))),
                                   original[start + 1:end], targets))
    assigned = [i for job in jobs for i in job.original_positions]
    if sorted(assigned) != list(range(1, len(original))):
        raise ValueError('missing or repeated original next-token targets')
    return jobs


def response_prediction(prefix, answer):
    if not prefix or not answer:
        raise ValueError('empty prompt or assistant targets')
    return Prediction(prefix + answer[:-1],
                      list(range(len(prefix) - 1, len(prefix) - 1 + len(answer))),
                      answer, list(range(len(answer))))


def metrics(rows):
    count = sum(row['targets'] for row in rows)
    nats = math.fsum(row['nats'] for row in rows)
    if count < 1 or not math.isfinite(nats):
        raise ValueError('invalid likelihood totals')
    result = dict(examples=len(rows), targets=count, nats=nats,
                  nats_per_token=nats / count, perplexity=math.exp(nats / count))
    if all('target_bytes' in row for row in rows):
        size = sum(row['target_bytes'] for row in rows)
        result.update(target_bytes=size, bits_per_byte=nats / (math.log(2) * size))
    return result


def prepare_data(output, root, dolci, wiki, fineweb, *, windows, length):
    """Cache small immutable evaluation records; reuse the existing large corpora."""
    import numpy as np
    from datasets import Dataset
    from tokenizers import Tokenizer
    from experiments.qwen_boundary_audit import byte_decoder
    from experiments.qwen_superbpe import QwenSuperTokenizer
    from experiments.qwen_supermerge_rules import complete_pretokens

    if windows < 1 or length < 2:
        raise ValueError('positive window count and length >=2 required')
    output, root, dolci = map(Path, (output, root, dolci))
    source = root / 'tokenizer.json'
    supermodel = root / 'model/tokenizer.model'
    plan = read(dolci / 'plan.json')
    fineweb = Path(fineweb)
    meta = read(fineweb.parent / 'heldout_meta.json')
    if (meta.get('dataset') != 'HuggingFaceFW/fineweb'
            or meta.get('skip_bytes_requested') != 10_000_000_000
            or meta.get('cached_utf8_bytes') != 1_000_000_000):
        raise ValueError('expected the canonical held-out FineWeb cache')
    inputs = [source, supermodel, Path(wiki), fineweb, fineweb.parent / 'heldout_meta.json',
              dolci / 'plan.json', dolci / 'index.npy']
    identity = dict(format=1, windows=windows, source_window_tokens=length,
                    sources={str(p.resolve()): sha(p) for p in inputs},
                    dolci_files=plan['files'], general_format='raw_text_no_chat_template',
                    dolci_format='unchanged_cached_chat_template_user_only_compression',
                    general_accounting='paper_appendix_H1_all_original_targets_excluding_first',
                    dolci_accounting='all_current_assistant_targets_including_first_and_end_of_turn')
    manifest = output / 'data.json'
    if manifest.exists():
        prior = read(manifest)
        if prior['identity'] != identity or sha(output / 'examples.jsonl') != prior['examples_sha256']:
            raise ValueError('existing evaluation cache differs')
        return prior
    tok = Tokenizer.from_file(str(source))
    adapter = QwenSuperTokenizer(source, supermodel)
    decoder = byte_decoder()
    spec = read(source)
    sizes = {i: len(bytes(decoder[c] for c in token)) for token, i in spec['model']['vocab'].items()}
    records = []

    def add_windows(text, corpus, key, needed):
        encoded = tok.encode(text, add_special_tokens=False)
        flags = complete_pretokens(encoded.ids, encoded.word_ids, adapter.regular_base)
        for start in range(0, len(encoded.ids) - length + 1, length):
            ids = encoded.ids[start:start + length]
            merged, ends = adapter.merge_qwen(ids, flags[start:start + length])
            if any(i not in sizes for i in ids):
                raise ValueError('general text contains special/control tokens')
            text_predictions(ids, merged, ends)
            records.append(dict(panel=corpus, key=f'{key}:{start}', original=ids,
                                compressed=merged, ends=ends,
                                target_bytes=sum(sizes[i] for i in ids[1:])))
            needed -= 1
            if not needed:
                break
        return needed

    text = '\n\n'.join(Dataset.from_file(str(wiki))['text'])
    if add_windows(text, 'wikitext103', 'test-stream', windows):
        raise ValueError('not enough WikiText test tokens')
    needed = windows
    with fineweb.open() as stream:
        for number, line in enumerate(stream):
            # One full window per document; do not overweight long web documents.
            encoded = tok.encode(json.loads(line)['text'], add_special_tokens=False)
            if len(encoded.ids) < length:
                continue
            flags = complete_pretokens(encoded.ids, encoded.word_ids, adapter.regular_base)
            ids = encoded.ids[:length]
            merged, ends = adapter.merge_qwen(ids, flags[:length])
            text_predictions(ids, merged, ends)
            records.append(dict(panel='fineweb', key=str(number), original=ids,
                                compressed=merged, ends=ends,
                                target_bytes=sum(sizes[i] for i in ids[1:])))
            needed -= 1
            if not needed:
                break
    if needed:
        raise ValueError('not enough eligible held-out web documents')
    index = np.load(dolci / 'index.npy', mmap_mode='r')
    tokens = np.memmap(dolci / 'tokens.u32', mode='r', dtype='<u4')
    for mode, keys in plan['heldout'].items():
        for key in keys:
            entry = index[key]
            offset, stock, mixed, answer = (int(entry[n]) for n in ('offset', 'stock', 'mixed', 'answer'))
            ids = tokens[offset:offset + stock + mixed + answer]
            records.append(dict(panel=f'dolci-{mode}', key=str(key),
                                original=ids[:stock].tolist(),
                                compressed=ids[stock:stock + mixed].tolist(),
                                answer=ids[stock + mixed:].tolist()))
    # Check the large packed token file once, rather than copying it.
    if any(sha(dolci / name) != expected for name, expected in plan['files'].items()):
        raise ValueError('packed Dolci cache changed')
    output.mkdir(parents=True, exist_ok=True)
    path = output / 'examples.jsonl'
    temporary = path.with_suffix('.part')
    with temporary.open('w') as stream:
        for record in records:
            stream.write(json.dumps(record) + '\n')
    temporary.replace(path)
    summary = {panel: dict(examples=sum(r['panel'] == panel for r in records),
                           targets=sum(len(r.get('answer', r['original'][1:]))
                                       for r in records if r['panel'] == panel))
               for panel in sorted({r['panel'] for r in records})}
    result = dict(identity=identity, examples_sha256=sha(path), panels=summary)
    write(manifest, result)
    return result


def load_model(entry):
    """Restore one arm from stock each time; no carry-over from another arm."""
    import torch
    from safetensors import safe_open
    from experiments.qwen_superbpe import BASE_MODEL_VOCAB_SIZE
    from experiments.qwen_token_distill import _load_backbone

    model = _load_backbone(Path(entry['backbone']), None)
    body = model.model.language_model
    old = body.embed_tokens.weight
    if old.shape[0] != BASE_MODEL_VOCAB_SIZE or model.lm_head.weight.shape != old.shape:
        raise ValueError('unexpected original embedding/head shape')
    kind = entry['format']
    if kind == 'stock':
        return model, old
    path = Path(entry['checkpoint'])
    rows = None
    if kind == 'native':
        with safe_open(path, framework='pt', device='cpu') as source:
            keys = set(source.keys())
            expected = {'student.' + k for k in body.state_dict()} | {'rows'}
            if keys != expected:
                raise ValueError('native checkpoint has unexpected tensor keys')
            body.load_state_dict({k: source.get_tensor('student.' + k) for k in body.state_dict()}, strict=True)
            rows = source.get_tensor('rows').to(device=old.device, dtype=old.dtype)
    else:
        state = torch.load(path, mmap=True, map_location='cpu', weights_only=True)
        if kind == 'cpt':
            weights = state['model']['backbone']
            embedding = weights['embed_tokens.weight']
            body.embed_tokens = torch.nn.Embedding.from_pretrained(embedding.to(old.device, old.dtype), freeze=True)
            body.load_state_dict(weights, strict=True)
            model.lm_head.load_state_dict(state['model']['head'], strict=True)
            return model, body.embed_tokens.weight
        if kind == 'body-rows':
            restored = body.load_state_dict(state['body'], strict=False)
            if restored.missing_keys != ['embed_tokens.weight'] or restored.unexpected_keys:
                raise ValueError('checkpoint did not restore exactly the trained body')
            rows = state['rows'].to(device=old.device, dtype=old.dtype)
        elif kind == 'mean':
            rows = state.to(device=old.device, dtype=old.dtype)
        elif kind == 'rows':
            ids = torch.tensor(state['input_ids'], dtype=torch.long)
            if sorted(ids.tolist()) != list(range(BASE_MODEL_VOCAB_SIZE, BASE_MODEL_VOCAB_SIZE + 100_000)):
                raise ValueError('checkpoint must contain all 100k trained input rows')
            rows = torch.empty((100_000, old.shape[1]), device=old.device, dtype=old.dtype)
            rows[(ids - BASE_MODEL_VOCAB_SIZE).to(old.device)] = state['distilled_rows'].to(old.device, old.dtype)
        else:
            raise ValueError(f'unknown checkpoint format: {kind}')
    if rows.shape != (100_000, old.shape[1]):
        raise ValueError('incorrect added embedding dimensions')
    model.eval().requires_grad_(False)
    return model, torch.cat((body.embed_tokens.weight, rows))


def score_jobs(model, table, jobs, token_budget, head_chunk):
    """Batch independent causal prefix passes; never form full sequence logits."""
    import torch
    import torch.nn.functional as F

    total = 0.0
    ordered = sorted(jobs, key=lambda j: len(j.inputs))
    batch = []

    def flush():
        if not batch:
            return 0.0
        width = max(len(j.inputs) for j in batch)
        inputs = torch.zeros((len(batch), width), device=table.device, dtype=torch.long)
        mask = torch.zeros_like(inputs)
        for i, job in enumerate(batch):
            inputs[i, :len(job.inputs)] = torch.tensor(job.inputs, device=table.device)
            mask[i, :len(job.inputs)] = 1
        hidden = model.model.language_model(inputs_embeds=F.embedding(inputs, table),
                                            attention_mask=mask, use_cache=False).last_hidden_state
        value = 0.0
        for i, job in enumerate(batch):
            positions = torch.tensor(job.positions, device=table.device)
            targets = torch.tensor(job.labels, device=table.device)
            for start in range(0, len(targets), head_chunk):
                selected = hidden[i].index_select(0, positions[start:start + head_chunk])
                logits = model.lm_head(selected).float()
                nll = F.cross_entropy(logits, targets[start:start + head_chunk], reduction='none')
                value += float(nll.double().sum())
        return value

    with torch.inference_mode():
        for job in ordered:
            if len(job.inputs) > 65_536:
                raise ValueError('evaluation exceeds the fixed context cap; no truncation')
            if batch and (len(batch) + 1) * len(job.inputs) > token_budget:
                total += flush()
                batch = []
            batch.append(job)
        total += flush()
    if not math.isfinite(total):
        raise ValueError('nonfinite likelihood')
    return total


def evaluate(output, manifest, *, only=None):
    import torch
    from importlib.metadata import version

    output = Path(output)
    setup = read(manifest)
    for name, expected in setup['evaluation']['source_sha256'].items():
        if sha(name) != expected:
            raise ValueError('evaluation source changed after the manifest was saved')
    data = read(output / 'data.json')
    if sha(output / 'examples.jsonl') != data['examples_sha256']:
        raise ValueError('evaluation records changed')
    if sha(output / 'brief.md') != setup['brief_sha256']:
        raise ValueError('evaluation brief changed')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(42)
    examples = [json.loads(line) for line in (output / 'examples.jsonl').read_text().splitlines()]
    entries = setup['models']
    if only:
        entries = [entry for entry in entries if entry['id'] in only]
        if set(only) != {entry['id'] for entry in entries}:
            raise ValueError('unknown model selector')
    started = time.monotonic()
    for entry in entries:
        folder = output / 'models' / entry['id']
        identity = dict(model=entry, data_sha256=sha(output / 'data.json'),
                        settings=setup['evaluation'],
                        versions={p: version(p) for p in ('torch', 'transformers', 'tokenizers')})
        if (folder / 'config.json').exists() and read(folder / 'config.json') != identity:
            raise ValueError('existing model evaluation has different inputs/settings')
        if entry.get('checkpoint') and sha(entry['checkpoint']) != entry['sha256']:
            raise ValueError('checkpoint differs from the manifest')
        for name, expected in entry['backbone_sha256'].items():
            if sha(Path(entry['backbone']) / name) != expected:
                raise ValueError('pinned original backbone files changed')
        write(folder / 'config.json', identity)
        if (folder / 'results.json').exists():
            continue
        model, table = load_model(entry)
        write(output / 'status.json', dict(stage='running', model=entry['id'], completed=0,
                                           total=len(examples), elapsed_seconds=time.monotonic() - started))
        rows = []
        for number, example in enumerate(examples):
            path = folder / 'documents' / f'{number:05d}.json'
            if path.exists():
                row = read(path)
                if row['key'] != example['key'] or row['panel'] != example['panel']:
                    raise ValueError('saved document does not match fixed evaluation order')
            else:
                compressed = entry['compression']
                prefix = example['compressed'] if compressed else example['original']
                if 'answer' in example:
                    jobs = [response_prediction(prefix, example['answer'])]
                else:
                    ends = example['ends'] if compressed else list(range(1, len(prefix) + 1))
                    jobs = text_predictions(example['original'], prefix, ends)
                nats = score_jobs(model, table, jobs, setup['evaluation']['batch_token_budget'],
                                  setup['evaluation']['head_chunk'])
                row = dict(key=example['key'], panel=example['panel'], nats=nats,
                           targets=sum(len(j.labels) for j in jobs), passes=len(jobs),
                           original_prompt_tokens=len(example['original']), input_tokens=len(prefix))
                if 'target_bytes' in example:
                    row['target_bytes'] = example['target_bytes']
                write(path, row)
            rows.append(row)
            if (number + 1) % 16 == 0 or number + 1 == len(examples):
                write(output / 'status.json', dict(stage='running', model=entry['id'], completed=number + 1,
                                                   total=len(examples), elapsed_seconds=time.monotonic() - started))
                print(f"{entry['id']}: {number + 1}/{len(examples)} documents", flush=True)
        result = {panel: metrics([r for r in rows if r['panel'] == panel]) for panel in data['panels']}
        if any(result[p]['targets'] != data['panels'][p]['targets'] for p in result):
            raise ValueError('model scored a different original target count')
        write(folder / 'results.json', result)
        print(json.dumps(dict(model=entry['id'], results=result)), flush=True)
        del model, table
        gc.collect()
        torch.cuda.empty_cache()
        export(output, setup)
    write(output / 'status.json', dict(stage='complete', models=[e['id'] for e in entries],
                                       elapsed_seconds=time.monotonic() - started))


def export(output, setup):
    rows = []
    for entry in setup['models']:
        path = output / 'models' / entry['id'] / 'results.json'
        if path.exists():
            rows.append(dict(model=entry['id'], family=entry['family'], results=read(path)))
    write(output / 'results.json', dict(protocol=setup['evaluation'], models=rows))
    panels = ['wikitext103', 'fineweb', 'dolci-instruct', 'dolci-think']
    lines = ['| Model | Family | ' + ' | '.join(p + ' PPL ↓' for p in panels) + ' |',
             '|---|---|' + '---:|' * len(panels)]
    for row in rows:
        cells = [f"{row['results'][p]['perplexity']:.5f}" for p in panels]
        lines.append(f"| {row['model']} | {row['family']} | " + ' | '.join(cells) + ' |')
    (output / 'results.md').write_text('\n'.join(lines) + '\n')
