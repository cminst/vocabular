"""Fixed versus fresh random contexts for two failed phrase TD continuations.

Historical experiment sources remain immutable. Reuse their hidden-state
alignment, raw MSE, native restore, copy probes and gradient checks; this
module supplies the approved synthetic data and four-case orchestration.
"""

from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
import importlib.util
import json
from pathlib import Path
import shutil
import time

import numpy as np
import torch
from torch.nn import functional as F

from experiments.qwen_merge_distill import cpu_tree, digest, preflight, restore, save_torch, write_json
from experiments.qwen_merge_generator import ExpansionCatalog, MergeConfig, MergeGenerator, hidden_pair
from experiments.qwen_merge_lr import optimizer_steps
from experiments.qwen_phrase_panel_td import checked_json, completed_result
from experiments.qwen_projection_lr import optimizer_for
from experiments.qwen_single_phrase_td import append, control_scores, copy_sample, measure
from experiments.qwen_token_distill import _load_backbone, extended_input_weight


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = Path('/data/vocabular/qwen-random-context-td')
REFERENCE = Path('/data/vocabular/qwen-phrase-panel-td')
FULL = Path('/data/vocabular/qwen-merge-distill-2048')
START, UPDATES, BASE = 78293, 1000, 248044
ARMS = ('fixed-random', 'fresh-random')


def context_arrays():
    train = np.random.Generator(np.random.PCG64(42)).integers(0, BASE, (20000, 48), dtype=np.uint32)
    monitor = np.random.Generator(np.random.PCG64(43)).integers(0, BASE, (5, 48), dtype=np.uint32)
    keys = {row.tobytes() for row in train}
    if len(keys) != 20000 or any(row.tobytes() in keys for row in monitor):
        raise ValueError('random contexts are duplicated or overlap monitor data')
    return train, monitor


def batch_indices(arm, update):
    if arm not in ARMS or not 1 <= update <= UPDATES:
        raise ValueError('unknown arm or update outside approved budget')
    begin = 0 if arm == 'fixed-random' else 20*(update-1)
    return range(begin, begin+20)


def samples(phrase, data, indices):
    canonical = phrase['train_snippets'][0]['teacher'][24:24+phrase['original_pieces']]
    return [dict(token_id=phrase['native_id'], teacher=data[i, :24].tolist()+canonical+data[i, 24:].tolist(),
                 left=24, span=len(canonical), right=24, random_context_index=int(i)) for i in indices]


def counts(phrase, arm, step):
    return dict(additional_updates=step, snippet_presentations=20*step,
                original_snippet_token_occurrences=20*step*(48+phrase['original_pieces']),
                matched_hidden_positions=500*step,
                unique_training_contexts=(20 if arm == 'fixed-random' else 20*step) if step else 0)


def state(output, index, case, step, stage, **extra):
    now = datetime.now(timezone.utc)
    started = json.loads((output / 'started.json').read_text())['at_utc']
    workers = [] if stage == 'complete' else [dict(profile='Eagle3', task=f'{case["phrase"]["phrase"]!r} · {case["arm"]}: {step}/1,000 · case {index+1}/4')]
    result = dict(stage=stage, completed=index*UPDATES+step, total=4000,
                  completed_branches=extra.pop('completed_branches', index+(stage == 'case complete')),
                  active_case=case['key'], at_utc=now.isoformat(),
                  elapsed_seconds=(now-datetime.fromisoformat(started)).total_seconds(), workers=workers, **extra)
    durations = [json.loads(p.read_text())['elapsed_seconds'] for p in (output / 'cases').glob('*/results.json')]
    if durations and stage not in {'complete', 'failed'}:
        result['eta_seconds'] = sum(durations)/len(durations)*(4000-result['completed'])/1000
    write_json(output / 'status.json', result)
    write_json(case['directory'] / 'status.json', dict(result, completed=step, total=1000, global_step=START+step))


def prepare(output):
    if not (output / 'brief.before.md').exists() or not json.loads((output / 'approval.json').read_text())['approved']:
        raise ValueError('approved immutable brief required')
    if importlib.util.find_spec('fla') is not None:
        raise ValueError('FLA is visible but absent from the reference TD environment')
    proposal = json.loads((output / 'proposal.json').read_text())
    reference = json.loads((REFERENCE / 'config.json').read_text())
    full = json.loads((FULL / 'config.json').read_text())
    single = reference['reference']
    original = full['reference']
    if digest(REFERENCE / 'config.json') != proposal['reference_config_sha256'] or digest(ROOT / 'experiments/qwen_phrase_panel_td.py') != proposal['reference_code_sha256']:
        raise ValueError('approved reference changed')
    if digest(FULL / 'config.json') != single['reference_config_sha256'] or digest(Path(proposal['initial_checkpoint'])) != proposal['initial_checkpoint_sha256']:
        raise ValueError('original full-TD checkpoint or configuration changed')
    for path, expected in reference['sources'].items():
        if digest(Path(path)) != expected:
            raise ValueError('reference source changed: '+path)
    for name, expected in single['software'].items():
        try:
            actual = version(name)
        except PackageNotFoundError:
            actual = None
        if actual != expected:
            raise ValueError('TD software changed: '+name)
    for name, expected in original['backbone_sha256'].items():
        if digest(Path(original['backbone_path']) / name) != expected:
            raise ValueError('original Qwen changed: '+name)
    source = ROOT / 'results/qwen_olmo_superbpe_10gb'
    for path, expected in [(source / 'tokenizer.json', original['tokenizer_sha256']),
                           (source / 'model/tokenizer.model', original['supermerges_sha256']),
                           (source / 'distill-100k/data/snippets.jsonl', original['snippets_sha256'])]:
        if digest(path) != expected:
            raise ValueError('tokenizer or natural reference corpus changed')
    catalog = ExpansionCatalog.from_tokenizer(source / 'tokenizer.json', source / 'model/tokenizer.model')
    vocabulary = json.loads((source / 'tokenizer.json').read_text())['model']['vocab']
    if catalog.base_regular != BASE or set(vocabulary.values()) != set(range(BASE)):
        raise ValueError('random token range differs from original regular vocabulary')
    train, monitor = context_arrays()
    for name, array in [('train_contexts.npy', train), ('monitor_contexts.npy', monitor)]:
        path = output / name
        if path.exists():
            if not np.array_equal(np.load(path, allow_pickle=False), array):
                raise ValueError('saved random context stream changed')
        else:
            with path.with_suffix('.part').open('wb') as handle:
                np.save(handle, array, allow_pickle=False)
            path.with_suffix('.part').replace(path)
    data = dict(generator='NumPy PCG64', numpy_version=np.__version__, dtype='uint32',
                training_seed=42, monitor_seed=43, token_range=[0, BASE-1],
                train_shape=list(train.shape), monitor_shape=list(monitor.shape),
                train_sha256=digest(output / 'train_contexts.npy'), monitor_sha256=digest(output / 'monitor_contexts.npy'),
                distinct_training_contexts=20000, monitor_disjoint=True, shared_first_batch=True)
    checked_json(output / 'data.json', data)
    phrases = proposal['phrases']
    if [p['input_id'] for p in phrases] != [248350, 298927]:
        raise ValueError('approved phrase selection changed')
    baseline_hashes = {}
    frozen_panel = json.loads((REFERENCE / 'proposal.json').read_text())
    if digest(REFERENCE / 'proposal.json') != reference['proposal_sha256']:
        raise ValueError('frozen natural phrase plan changed')
    for phrase in phrases:
        directory = REFERENCE / 'phrases' / str(phrase['input_id'])
        baseline = completed_result(directory, digest(directory / 'config.json'))
        if baseline['final']['correct'] or baseline['first_observed_recovery_step'] is not None:
            raise ValueError('approved failure was not a failure')
        saved = json.loads((directory / 'proposal.json').read_text())['phrase']
        planned = next(p for p in frozen_panel['phrases'] if p['input_id'] == phrase['input_id'])
        if saved != phrase or planned != phrase:
            raise ValueError('selected phrase differs from frozen natural baseline')
        baseline_hashes[str(phrase['input_id'])] = {name: digest(directory / name) for name in ['results.json', 'metrics.jsonl', 'config.json']}
        for sample in phrase['train_snippets']+phrase['monitor_snippets']:
            catalog.validate(sample)
        for sample in samples(phrase, train, range(20))+samples(phrase, monitor, range(5)):
            catalog.validate(sample)
    paths = [Path(__file__), ROOT / 'scripts/train_qwen_random_context.py', *map(Path, reference['sources'])]
    settings = dict(proposal_sha256=digest(output / 'proposal.json'), brief_sha256=digest(output / 'brief.before.md'),
                    reference_config_sha256=proposal['reference_config_sha256'], initial_checkpoint_sha256=proposal['initial_checkpoint_sha256'],
                    reference=single, architecture=single['architecture'], data=data, baselines=baseline_hashes,
                    counts=proposal['counts'], body_lr=3e-5, projection_lr=3e-7,
                    sources={str(p): digest(p) for p in paths})
    checked_json(output / 'config.json', settings)
    snapshots = output / 'source'
    snapshots.mkdir(exist_ok=True)
    for path in set(paths):
        shutil.copyfile(path, snapshots / (digest(path)[:12]+'-'+path.name))
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(original['backbone_path'], local_files_only=True)
    copies = {p['input_id']: p for p in json.loads((Path('/data/vocabular/qwen-phrase-kd-baselines') / 'plan.json').read_text())['reference']['samples']}
    cases = []
    for phrase in phrases:
        for arm in ARMS:
            key = str(phrase['input_id'])+'-'+arm
            directory = output / 'cases' / key
            directory.mkdir(parents=True, exist_ok=True)
            answer = tokenizer.encode(phrase['phrase'].strip(), add_special_tokens=False)+[tokenizer.eos_token_id]
            if tokenizer.decode(answer[:-1], clean_up_tokenization_spaces=False) != phrase['phrase'].strip():
                raise ValueError('canonical copy answer does not round-trip')
            branch_config = dict(case_key=key, panel_config_sha256=digest(output / 'config.json'),
                                 phrase=phrase, arm=arm, copy_target_ids=answer,
                                 evaluation_updates=proposal['monitoring']['evaluation_updates'])
            checked_json(directory / 'config.json', branch_config)
            if not (directory / 'status.json').exists():
                write_json(directory / 'status.json', dict(stage='waiting for preceding cases', completed=0, total=1000))
            common = dict(proposal=dict(phrase=phrase, native_id=phrase['native_id'],
                                       train_snippets=phrase['train_snippets'], monitor_snippets=phrase['monitor_snippets']),
                          settings=branch_config, catalog=catalog, tokenizer=tokenizer, copy=phrase,
                          copy_context=copy_sample(phrase, phrase['native_id']),
                          controls=[copies[p['input_id']] for p in proposal['monitoring']['controls']])
            cases.append(dict(key=key, directory=directory, phrase=phrase, arm=arm, common=common,
                              identity=digest(directory / 'config.json'), random_pool=samples(phrase, train, range(20)),
                              random_monitor=samples(phrase, monitor, range(5))))
    return proposal, settings, original, train, cases


@torch.no_grad()
def evaluate(generator, model, table, case, step):
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        values = measure(generator, model, table, case['common'], step)
        values['natural_mse'] = values.pop('train_mse')
        values['natural_monitor_mse'] = values.pop('monitor_mse')
        for name, panel in [('random_pool_mse', case['random_pool']), ('random_monitor_mse', case['random_monitor'])]:
            target, student = hidden_pair(generator, case['common']['catalog'], model.model.language_model, model.get_input_embeddings(), panel)
            loss = F.mse_loss(student, target)
            if not torch.isfinite(loss):
                raise ValueError('nonfinite fixed random-panel loss')
            values[name] = float(loss)
        return values


def restore_case(output, case, generator, optimizer, proposal, settings):
    path = output / 'active_checkpoint.pt'
    own = False
    if path.exists():
        header = torch.load(path, map_location='cpu', weights_only=True)
        own = header['case_key'] == case['key']
        if not own:
            previous = output / 'cases' / header['case_key']
            if not (previous / 'results.json').exists() or header['step'] != START+UPDATES or header['config_sha256'] != digest(previous / 'config.json'):
                raise ValueError('active native checkpoint belongs to an incomplete different case')
        del header
    saved = restore(path if own else Path(proposal['initial_checkpoint']), generator, optimizer,
                    case['identity'] if own else settings['reference']['reference_config_sha256'])
    step = saved['step']-START
    if not 0 <= step <= UPDATES or optimizer_steps(optimizer) != [START+step]*2 or [g['lr'] for g in optimizer.param_groups] != [3e-5, 3e-7]:
        raise ValueError('native Adam counter or learning-rate mismatch')
    if own and (saved['counts'] != counts(case['phrase'], case['arm'], step) or len(saved['vectors']) != step+1):
        raise ValueError('native counts or vector trajectory mismatch')
    return saved, own, step


def train_case(output, index, case, model, base_table, data, proposal, settings):
    directory, phrase, common = case['directory'], case['phrase'], case['common']
    wall = time.perf_counter()
    state(output, index, case, 0, 'restoring original generator and Adam')
    generator = MergeGenerator(MergeConfig(**settings['architecture'])).to('cuda')
    optimizer = optimizer_for(generator, 3e-7)
    saved, own, step = restore_case(output, case, generator, optimizer, proposal, settings)
    records, vectors = (saved['records'], list(saved['vectors'].unbind(0))) if own else ([], [])
    seconds = saved['continuation_train_seconds'] if own else 0.
    write_json(directory / 'restore.json', dict(passed=True, source_global_step=saved['step'], Adam_steps=optimizer_steps(optimizer),
        rates=[g['lr'] for g in optimizer.param_groups], independent_original_reset=not own,
        complete_Adam_and_RNG_restored=True, initial_checkpoint_sha256=settings['initial_checkpoint_sha256']))
    del saved
    table = base_table.clone()
    if own:
        if not (directory / 'preflight.json').exists() or not (directory / 'step-zero-check.json').exists():
            raise ValueError('resume lacks original preflight receipts')
        if (directory / 'metrics.jsonl').exists():
            shutil.copyfile(directory / 'metrics.jsonl', directory / 'metrics.before-resume.jsonl')
        (directory / 'metrics.jsonl').write_text(''.join(json.dumps(r, allow_nan=False)+'\n' for r in records))
    else:
        if (directory / 'metrics.jsonl').exists():
            raise ValueError('unsaved partial run exists; stop for review instead of retraining')
        state(output, index, case, 0, 'checking step-zero failure and frozen-model gradients')
        initial = evaluate(generator, model, table, case, 0)
        write_json(directory / 'step-zero.json', initial)
        if initial['correct'] or initial['response'].strip() != phrase['starting_response'].strip():
            raise ValueError('initial generator failure differs; no optimizer updates')
        from experiments.qwen_instruct_eval import generate
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            [(stock, capped)] = generate(model, common['tokenizer'], model.get_input_embeddings().weight, [phrase['stock']], 64, 42, greedy=True, thinking=False)
        if capped or stock.strip() != phrase['phrase'].strip():
            raise ValueError('original Qwen no longer copies phrase correctly')
        write_json(directory / 'step-zero-check.json', dict(passed=True, stock_response=stock, generator_response=initial['response']))
        write_json(directory / 'controls-step0.json', control_scores(generator, model, table, common))
        preflight(generator, common['catalog'], model, case['random_pool'], directory)
        append(directory, records, dict(kind='evaluation', **initial))
        with torch.no_grad():
            vectors.append(common['catalog'].generate(generator, model.get_input_embeddings(), [phrase['native_id']])[0].detach().cpu().clone())
    generator.train()

    def save():
        save_torch(output / 'active_checkpoint.pt', dict(generator=cpu_tree(generator.state_dict()), optimizer=cpu_tree(optimizer.state_dict()),
            step=START+step, config_sha256=case['identity'], case_key=case['key'], counts=counts(phrase, case['arm'], step),
            continuation_train_seconds=seconds, torch_rng=torch.get_rng_state(), cuda_rng=[r.cpu() for r in torch.cuda.get_rng_state_all()],
            records=records, vectors=torch.stack(vectors)))

    print(f'Case {index+1}/4 {case["key"]}: restored global {START+step}; Adam {optimizer_steps(optimizer)}', flush=True)
    state(output, index, case, step, 'running')
    for update in range(step+1, UPDATES+1):
        batch = samples(phrase, data, batch_indices(case['arm'], update))
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        began = time.perf_counter()
        target, student = hidden_pair(generator, common['catalog'], model.model.language_model, model.get_input_embeddings(), batch)
        loss = F.mse_loss(student, target)
        if not torch.isfinite(loss):
            raise ValueError('nonfinite training loss')
        loss.backward()
        optimizer.step()
        torch.cuda.synchronize()
        seconds += time.perf_counter()-began
        step = update
        append(directory, records, dict(kind='training', step=step, global_step=START+step, pre_update_train_mse=float(loss.detach()),
            train_seconds=seconds, context_indices=list(batch_indices(case['arm'], step))))
        with torch.no_grad():
            vectors.append(common['catalog'].generate(generator, model.get_input_embeddings(), [phrase['native_id']])[0].detach().cpu().clone())
        if step in common['settings']['evaluation_updates']:
            values = evaluate(generator, model, table, case, step)
            append(directory, records, dict(kind='evaluation', train_seconds=seconds, **values))
            state(output, index, case, step, 'running', latest=values)
            print(f'{case["key"]} step {step}: random monitor {values["random_monitor_mse"]:.6f}; natural {values["natural_mse"]:.6f}; copy {values["response"]!r}; exact {values["correct"]}', flush=True)
        if step % 250 == 0:
            save()
            print(f'{case["key"]}: saved active checkpoint at {step}', flush=True)
    if optimizer_steps(optimizer) != [START+UPDATES]*2 or len(vectors) != 1001:
        raise ValueError('final native counters or trajectory length differs')
    if any(p.requires_grad or p.grad is not None for p in model.parameters()):
        raise ValueError('frozen Qwen acquired gradients')
    write_json(directory / 'controls-step1000.json', control_scores(generator, model, table, common))
    save_torch(directory / 'generator.pt', dict(generator=cpu_tree(generator.state_dict()), step=START+UPDATES,
               config_sha256=case['identity'], architecture=settings['architecture']))
    save_torch(directory / 'vectors.pt', dict(steps=list(range(1001)), vectors=torch.stack(vectors), config_sha256=case['identity']))
    evaluations = [r for r in records if r['kind'] == 'evaluation']
    if [r['step'] for r in evaluations] != common['settings']['evaluation_updates']:
        raise ValueError('evaluation grid changed')
    for path, expected in settings['sources'].items():
        if digest(Path(path)) != expected:
            raise ValueError('source changed during training: '+path)
    result = dict(case_key=case['key'], input_id=phrase['input_id'], phrase=phrase['phrase'], arm=case['arm'],
        completed_updates=1000, global_step=START+UPDATES, counts=counts(phrase, case['arm'], 1000),
        initial=evaluations[0], final=evaluations[-1], first_observed_recovery_step=next((r['step'] for r in evaluations if r['correct']), None),
        evaluation_steps=[r['step'] for r in evaluations], train_seconds=seconds, elapsed_seconds=time.perf_counter()-wall,
        all_Qwen_parameters_frozen=True, Adam_steps=optimizer_steps(optimizer), config_sha256=case['identity'],
        generator_sha256=digest(directory / 'generator.pt'), vectors_sha256=digest(directory / 'vectors.pt'))
    write_json(directory / 'results.json', result)
    state(output, index, case, 1000, 'case complete')
    write_json(directory / 'status.json', dict(stage='complete', completed=1000, total=1000, at_utc=datetime.now(timezone.utc).isoformat(), workers=[]))
    with (output / 'brief.md').open('a') as stream:
        stream.write(f'\nCOMPLETED {case["key"]}:1,000updates; first recovery {result["first_observed_recovery_step"]}; final {result["final"]["response"]!r}. Artifacts {directory}. No scientific deviations.\n')
    return result


def run(output=OUTPUT):
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    if not (output / 'started.json').exists():
        write_json(output / 'started.json', dict(at_utc=datetime.now(timezone.utc).isoformat()))
    write_json(output / 'status.json', dict(stage='validating approved data and references', completed=0, total=4000,
               at_utc=datetime.now(timezone.utc).isoformat(), workers=[dict(profile='Eagle3', task='Verify sources and paired random-context data')]))
    proposal, settings, original, data, cases = prepare(output)
    if (output / 'results.json').exists():
        if json.loads((output / 'results.json').read_text())['config_sha256'] != digest(output / 'config.json'):
            raise ValueError('completed configuration changed')
        for case in cases:
            completed_result(case['directory'], case['identity'])
        state(output, 3, cases[-1], 1000, 'complete', completed_branches=4)
        return
    print('Approved paired data verified:20 fixed versus20,000 fresh; original generator-only TD', flush=True)
    model = _load_backbone(original['backbone_path'], None)
    base_table = extended_input_weight(model.get_input_embeddings().weight, FULL / 'model')
    results = []
    for index, case in enumerate(cases):
        if (case['directory'] / 'results.json').exists():
            result = completed_result(case['directory'], case['identity'])
            print('Verified completed case; skip without retraining: '+case['key'], flush=True)
        else:
            result = train_case(output, index, case, model, base_table, data, proposal, settings)
        results.append(result)
    write_json(output / 'results.json', dict(config_sha256=digest(output / 'config.json'), completed_branches=4,
        total_updates=4000, counts=proposal['counts'], cases=results,
        final_recovered=sum(r['final']['correct'] for r in results)))
    state(output, 3, cases[-1], 1000, 'complete', completed_branches=4)
    with (output / 'brief.md').open('a') as stream:
        stream.write('\nALL FOUR CASES COMPLETE. Exact counts/results in results.json. No scientific deviations recorded.\n')
