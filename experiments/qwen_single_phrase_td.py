"""Continue final2048-wide Token Distillation on one fixed failing phrase."""

from datetime import datetime, timezone
import importlib.util
import json
import math
from pathlib import Path
import shutil
import time

import torch
from torch.nn import functional as F

from experiments.qwen_merge_distill import cpu_tree, digest, preflight, restore, save_torch, write_json
from experiments.qwen_merge_generator import ExpansionCatalog, MergeConfig, MergeGenerator, hidden_pair
from experiments.qwen_merge_lr import optimizer_steps
from experiments.qwen_projection_lr import optimizer_for
from experiments.qwen_token_distill import _load_backbone, extended_input_weight


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = Path('/data/vocabular/qwen-single-phrase-td')
REFERENCE = Path('/data/vocabular/qwen-merge-distill-2048')
COPY_REFERENCE = Path('/data/vocabular/qwen-phrase-kd-baselines')


def status(output, stage, step=0, **extra):
    write_json(output / 'status.json', dict(stage=stage, completed=step, total=1000,
        global_step=78293+step, at_utc=datetime.now(timezone.utc).isoformat(),
        workers=[dict(profile='Eagle3', task=f'Single phrase TD: {step:,}/1,000 updates')], **extra))


def continuation_counts(step):
    return dict(additional_updates=step, snippet_presentations=20*step,
                original_snippet_token_occurrences=1000*step, matched_hidden_positions=500*step)


def copy_sample(sample, native_id):
    """Recover exact phrase boundaries from the already-verified copy prompt."""
    physical = sample['input_id']
    if sample['mixed'].count(physical) != 1:
        raise ValueError('copy prompt must contain exactly one selected added ID')
    left = sample['mixed'].index(physical)
    span = len(sample['stock'])-len(sample['mixed'])+1
    return dict(token_id=native_id, teacher=sample['stock'], left=left, span=span,
                right=len(sample['stock'])-left-span)


def prepare(output):
    if not (output / 'brief.before.md').exists():
        raise ValueError('approved immutable brief required')
    if importlib.util.find_spec('fla') is not None:
        raise ValueError('FLA is visible but absent in original TD; no backend change')
    proposal = json.loads((output / 'proposal.json').read_text())
    reference = json.loads((REFERENCE / 'config.json').read_text())
    report = json.loads((REFERENCE / 'model/run.json').read_text())
    if (digest(REFERENCE / 'config.json') != proposal['reference_config_sha256']
            or report['config_sha256'] != proposal['reference_config_sha256']):
        raise ValueError('reference configuration/result changed')
    for name, expected in proposal['source_fingerprints'].items():
        if digest(Path(name)) != expected:
            raise ValueError('proposed reference changed: ' + name)
    for name, expected in reference['sources'].items():
        if digest(Path(name)) != expected:
            raise ValueError('reference source changed: ' + name)
    original = reference['reference']
    backbone = Path(original['backbone_path'])
    for name, expected in original['backbone_sha256'].items():
        if digest(backbone / name) != expected:
            raise ValueError('original frozen model changed: ' + name)
    source = ROOT / 'results/qwen_olmo_superbpe_10gb'
    if (digest(source / 'tokenizer.json') != original['tokenizer_sha256']
            or digest(source / 'model/tokenizer.model') != original['supermerges_sha256']
            or digest(source / 'distill-100k/data/snippets.jsonl') != original['snippets_sha256']):
        raise ValueError('tokenizer or original TD data changed')
    catalog = ExpansionCatalog.from_tokenizer(source / 'tokenizer.json', source / 'model/tokenizer.model')
    selected = proposal['train_snippets']+proposal['monitor_snippets']
    indices = [s['record_index'] for s in selected]
    if len(selected) != 25 or len(set(indices)) != 25:
        raise ValueError('natural-context partition is not25 distinct snippets')
    actual = {}
    with (source / 'distill-100k/data/snippets.jsonl').open() as handle:
        for index, line in enumerate(handle):
            if index in indices:
                actual[index] = dict(record_index=index, **json.loads(line))
            if index >= max(indices):
                break
    if any(actual.get(s['record_index']) != s for s in selected):
        raise ValueError('selected natural contexts differ from original records')
    for sample in selected:
        catalog.validate(sample)
        if (sample['token_id'] != proposal['native_id']
                or (sample['left'], sample['span'], sample['right']) != (24, 2, 24)):
            raise ValueError('single-phrase train/monitor shapes changed')
    copies = json.loads((COPY_REFERENCE / 'plan.json').read_text())['reference']['samples']
    by_id = {sample['input_id']: sample for sample in copies}
    chosen = by_id[proposal['phrase']['input_id']]
    copy_context = copy_sample(chosen, proposal['native_id'])
    catalog.validate(copy_context)
    from importlib.metadata import PackageNotFoundError, version
    software = {}
    for package, expected in original['software'].items():
        try:
            actual_version = version(package)
        except PackageNotFoundError:
            actual_version = None
        if actual_version != expected:
            raise ValueError('TD package version changed: ' + package)
        software[package] = actual_version
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(backbone, local_files_only=True)
    answer = tokenizer.encode(proposal['phrase']['phrase'].strip(), add_special_tokens=False)+[tokenizer.eos_token_id]
    if tokenizer.decode(answer[:-1], clean_up_tokenization_spaces=False) != proposal['phrase']['phrase'].strip():
        raise ValueError('canonical copy target does not decode to the exact trimmed phrase')
    paths = [Path(__file__), ROOT / 'scripts/train_qwen_single_phrase.py',
             ROOT / 'experiments/qwen_instruct_eval.py', ROOT / 'experiments/qwen_perplexity.py',
             *map(Path, reference['sources'])]
    settings = dict(proposal_sha256=digest(output / 'proposal.json'), brief_sha256=digest(output / 'brief.before.md'),
        reference_config_sha256=proposal['reference_config_sha256'],
        initial_checkpoint_sha256=digest(Path(proposal['start_checkpoint'])),
        body_lr=3e-5, projection_lr=3e-7, architecture=reference['architecture'],
        start_global_step=78293, additional_updates=1000, train_batch=20, monitor_batch=5,
        objective=proposal['objective'], trainable=proposal['trainable'], frozen=proposal['frozen'],
        evaluation_updates=proposal['evaluation_updates'], checkpoint_every=250,
        prior_counts=report['counts'], prior_train_seconds=report['train_seconds'],
        copy_target_ids=answer, copy_target_text=proposal['phrase']['phrase'].strip(),
        copy_protocol='greedy non-thinking batch1 cap64 seed42; same TD backbone/backend, no staged FLA',
        software=software, sources={str(p): digest(p) for p in paths})
    path = output / 'config.json'
    if path.exists() and json.loads(path.read_text()) != settings:
        raise ValueError('single-phrase continuation configuration differs')
    write_json(path, settings)
    snapshots = output / 'source'
    snapshots.mkdir(exist_ok=True)
    for path in paths:
        shutil.copyfile(path, snapshots / path.name)
    return dict(proposal=proposal, settings=settings, identity=digest(output / 'config.json'),
        reference=reference, original=original, catalog=catalog, tokenizer=tokenizer,
        copy=chosen, copy_context=copy_context,
        controls=[by_id[r['input_id']] for r in proposal['control_phrases']])


@torch.no_grad()
def measure(generator, model, table, common, step):
    """No evaluation gradients; restore all training RNG after greedy probes."""
    from experiments.qwen_instruct_eval import generate
    from experiments.qwen_perplexity import response_prediction, score_jobs
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        proposal = common['proposal']
        embedding = model.get_input_embeddings()
        values = {}
        for name, samples in [('train_mse', proposal['train_snippets']),
                              ('monitor_mse', proposal['monitor_snippets']),
                              ('copy_hidden_mse', [common['copy_context']])]:
            teacher, student = hidden_pair(generator, common['catalog'], model.model.language_model,
                                           embedding, samples)
            values[name] = float(F.mse_loss(student, teacher))
        vector = common['catalog'].generate(generator, embedding, [proposal['native_id']])
        table[proposal['phrase']['input_id']] = vector[0].to(table.dtype)
        job = response_prediction(common['copy']['mixed'], common['settings']['copy_target_ids'])
        nll = score_jobs(model, table, [job], 16384, 128)
        [(response, capped)] = generate(model, common['tokenizer'], table,
            [common['copy']['mixed']], 64, 42, greedy=True, thinking=False)
        values.update(step=step, global_step=78293+step, copy_sequence_nll=nll,
            copy_mean_token_nll=nll/len(common['settings']['copy_target_ids']),
            copy_probability=math.exp(-nll), response=response, capped=capped,
            correct=response.strip() == proposal['phrase']['phrase'].strip(),
            strict_correct=response == proposal['phrase']['phrase'], embedding_norm=float(vector.norm()))
        if not all(math.isfinite(values[k]) for k in ['train_mse', 'monitor_mse', 'copy_hidden_mse', 'copy_sequence_nll', 'embedding_norm']):
            raise ValueError('nonfinite monitoring metric')
        return values


@torch.no_grad()
def control_scores(generator, model, table, common):
    from experiments.qwen_instruct_eval import generate
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        physical = [s['input_id'] for s in common['controls']]
        native = [i-248320+248044 for i in physical]
        vectors = common['catalog'].generate(generator, model.get_input_embeddings(), native)
        table[torch.tensor(physical, device=table.device)] = vectors.to(table.dtype)
        scores = []
        for sample in common['controls']:
            [(response, capped)] = generate(model, common['tokenizer'], table, [sample['mixed']],
                                           64, 42, greedy=True, thinking=False)
            scores.append(dict(input_id=sample['input_id'], phrase=sample['phrase'], response=response,
                               capped=capped, correct=response.strip() == sample['phrase'].strip()))
        return scores


def append(output, records, record):
    record = dict(record, at_utc=datetime.now(timezone.utc).isoformat())
    records.append(record)
    with (output / 'metrics.jsonl').open('a') as stream:
        stream.write(json.dumps(record, allow_nan=False)+'\n')


def run(output=OUTPUT):
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'results.json').exists():
        raise ValueError('completed single-phrase run exists; will not retrain')
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    wall = time.perf_counter()
    status(output, 'validating approved inputs')
    common = prepare(output)
    proposal, settings = common['proposal'], common['settings']
    model = _load_backbone(common['original']['backbone_path'], None)
    generator = MergeGenerator(MergeConfig(**settings['architecture'])).to('cuda')
    optimizer = optimizer_for(generator, 3e-7)
    path = output / 'checkpoint.pt'
    own = path.exists()
    saved = restore(path if own else Path(proposal['start_checkpoint']), generator, optimizer,
                    common['identity'] if own else proposal['reference_config_sha256'])
    step = saved['step']-78293
    if not 0 <= step <= 1000 or optimizer_steps(optimizer) != [78293+step, 78293+step]:
        raise ValueError('restored generator/Adam steps differ')
    if [group['lr'] for group in optimizer.param_groups] != [3e-5, 3e-7]:
        raise ValueError('restored learning rates differ')
    if own and saved['counts'] != continuation_counts(step):
        raise ValueError('continuation data counters differ')
    seconds = saved['train_seconds']-settings['prior_train_seconds'] if own else 0.
    records = saved['records'] if own else []
    vectors = list(saved['vectors'].unbind(0)) if own else []
    if own and len(vectors) != step+1:
        raise ValueError('restored vector trajectory does not match checkpoint progress')
    if own:
        if (output / 'metrics.jsonl').exists():
            shutil.copyfile(output / 'metrics.jsonl', output / 'metrics.before-resume.jsonl')
        (output / 'metrics.jsonl').write_text(''.join(json.dumps(r, allow_nan=False)+'\n' for r in records))
    elif (output / 'metrics.jsonl').exists():
        raise ValueError('existing metrics without native continuation checkpoint; no automatic restart')
    write_json(output / 'restore.json', dict(passed=True, source_global_step=saved['step'],
        adam_steps=optimizer_steps(optimizer), rates=[g['lr'] for g in optimizer.param_groups],
        checkpoint=str(path if own else proposal['start_checkpoint']), restored_complete_Adam_and_RNG=True))
    del saved
    link = output / 'starting_checkpoint.pt'
    if not link.exists():
        link.symlink_to(proposal['start_checkpoint'])
    table = extended_input_weight(model.get_input_embeddings().weight, REFERENCE / 'model')
    if not own:
        status(output, 'checking step-zero copy failure')
        initial = measure(generator, model, table, common, 0)
        write_json(output / 'step-zero.json', initial)
        if initial['correct'] or initial['response'].strip() != proposal['phrase']['response'].strip():
            raise ValueError('step-zero selected failure differs; no optimizer updates permitted')
        from experiments.qwen_instruct_eval import generate
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            [(stock_response, _)] = generate(model, common['tokenizer'], model.get_input_embeddings().weight,
                [common['copy']['stock']], 64, 42, greedy=True, thinking=False)
        if stock_response.strip() != proposal['phrase']['phrase'].strip():
            raise ValueError('original Qwen no longer copies selected phrase correctly')
        write_json(output / 'controls-step0.json', control_scores(generator, model, table, common))
        preflight(generator, common['catalog'], model, proposal['train_snippets'], output)
        append(output, records, dict(kind='evaluation', **initial))
        with torch.no_grad():
            vectors.append(common['catalog'].generate(generator, model.get_input_embeddings(),
                            [proposal['native_id']])[0].detach().cpu().clone())
    generator.train()
    def save():
        save_torch(path, dict(generator=cpu_tree(generator.state_dict()), optimizer=cpu_tree(optimizer.state_dict()),
            step=78293+step, config_sha256=common['identity'], counts=continuation_counts(step),
            train_seconds=settings['prior_train_seconds']+seconds,
            torch_rng=torch.get_rng_state(), cuda_rng=[s.cpu() for s in torch.cuda.get_rng_state_all()],
            records=records, vectors=torch.stack(vectors)))
    status(output, 'running', step, train_seconds=seconds)
    print(f'Continue native Adam at global{78293+step}; one phrase,20 full-batch contexts; selected response {records[-1].get("response")!r}', flush=True)
    for update in range(step+1, 1001):
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        began = time.perf_counter()
        teacher, student = hidden_pair(generator, common['catalog'], model.model.language_model,
                                       model.get_input_embeddings(), proposal['train_snippets'])
        loss = F.mse_loss(student, teacher)
        if not torch.isfinite(loss):
            raise ValueError('nonfinite training loss')
        loss.backward()
        optimizer.step()
        torch.cuda.synchronize()
        seconds += time.perf_counter()-began
        step = update
        append(output, records, dict(kind='training', step=step, global_step=78293+step,
            pre_update_train_mse=float(loss.detach()), train_seconds=seconds))
        with torch.no_grad():
            vectors.append(common['catalog'].generate(generator, model.get_input_embeddings(),
                            [proposal['native_id']])[0].detach().cpu().clone())
        if step in settings['evaluation_updates']:
            values = measure(generator, model, table, common, step)
            append(output, records, dict(kind='evaluation', train_seconds=seconds, **values))
            print(f'Step{step}: trainMSE{values["train_mse"]:.6f}; monitor{values["monitor_mse"]:.6f}; copy{values["response"]!r}; correct{values["correct"]}', flush=True)
            status(output, 'running', step, train_seconds=seconds, latest=values,
                   elapsed_seconds=time.perf_counter()-wall, eta_seconds=(1000-step)*seconds/step)
        if step % 250 == 0:
            save()
            print(f'Saved native continuation checkpoint at{step} (global{78293+step})', flush=True)
    if optimizer_steps(optimizer) != [79293, 79293] or len(vectors) != 1001:
        raise ValueError('final Adam or vector trajectory length differs')
    if any(p.requires_grad or p.grad is not None for p in model.parameters()):
        raise ValueError('frozen Qwen acquired gradients')
    write_json(output / 'controls-step1000.json', control_scores(generator, model, table, common))
    for filename, expected in settings['sources'].items():
        if digest(Path(filename)) != expected:
            raise ValueError('source changed during training: ' + filename)
    save_torch(output / 'vectors.pt', dict(steps=list(range(1001)), vectors=torch.stack(vectors),
               config_sha256=common['identity']))
    evaluations = [r for r in records if r['kind'] == 'evaluation']
    first = next((r['step'] for r in evaluations if r['correct']), None)
    result = dict(completed_updates=1000, global_step=79293, counts=continuation_counts(1000),
        train_seconds=seconds, elapsed_seconds=time.perf_counter()-wall,
        initial=evaluations[0], final=evaluations[-1], first_observed_recovery_step=first,
        evaluation_steps=[r['step'] for r in evaluations],
        recovery_note='Greedy deterministic observations on declared grid, not an exact unseen crossing time or independent repetitions.',
        all_Qwen_parameters_frozen=True, Adam_steps=optimizer_steps(optimizer))
    write_json(output / 'results.json', result)
    status(output, 'complete', 1000, train_seconds=seconds, elapsed_seconds=time.perf_counter()-wall,
           first_observed_recovery_step=first)
    with (output / 'brief.md').open('a') as stream:
        stream.write(f'\nCOMPLETED:1,000 continuation updates /global79,293;20,000 repeated snippets/500,000 hidden positions. '
            f'First observed recovery step{first}; final response{evaluations[-1]["response"]!r}. '
            f'Final metrics/results.json; full raw trajectory/metrics.jsonl; vectors.pt; rolling checkpoint.pt. '
            'No scientific deviations recorded.\n')
