"""Independent natural-context TD continuations for the fixed 14-phrase panel.

Uses the completed single-phrase experiment's unchanged loss, copy probes,
gradient checks and native restore. Its source stays immutable for provenance.
This module adds panel validation, independent resets and bounded retention.
"""

from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
import importlib.util
import json
from pathlib import Path
import shutil
import time

import torch
from torch.nn import functional as F

from experiments.qwen_merge_distill import cpu_tree, digest, preflight, restore, save_torch, write_json
from experiments.qwen_merge_generator import ExpansionCatalog, MergeConfig, MergeGenerator, hidden_pair
from experiments.qwen_merge_lr import optimizer_steps
from experiments.qwen_projection_lr import optimizer_for
from experiments.qwen_single_phrase_td import append, control_scores, copy_sample, measure
from experiments.qwen_token_distill import _load_backbone, extended_input_weight


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = Path('/data/vocabular/qwen-phrase-panel-td')
SINGLE = Path('/data/vocabular/qwen-single-phrase-td')
FULL = Path('/data/vocabular/qwen-merge-distill-2048')
COPIES = Path('/data/vocabular/qwen-phrase-kd-baselines')
START = 78293
UPDATES = 1000


def counts(phrase, step):
    return dict(additional_updates=step, snippet_presentations=20*step,
                original_snippet_token_occurrences=step*sum(len(s['teacher']) for s in phrase['train_snippets']),
                matched_hidden_positions=500*step)


def branch_path(output, phrase):
    return output / 'phrases' / str(phrase['input_id'])


def checked_json(path, value):
    if path.exists() and json.loads(path.read_text()) != value:
        raise ValueError('saved configuration changed: ' + str(path))
    write_json(path, value)


def publish(output, index, phrase, step, stage, **extra):
    now = datetime.now(timezone.utc)
    began = json.loads((output / 'started.json').read_text())['at_utc']
    completed = index*UPDATES+step
    workers = [] if stage == 'complete' else [dict(profile='Eagle3', task=f'{phrase["phrase"]!r}: {step:,}/1,000 · branch {index+1}/14')]
    state = dict(stage=stage, completed=completed, total=14000,
                 completed_branches=extra.pop('completed_branches', index+(stage == 'branch complete')), active_input_id=phrase['input_id'],
                 at_utc=now.isoformat(), elapsed_seconds=(now-datetime.fromisoformat(began)).total_seconds(),
                 workers=workers, **extra)
    durations = [json.loads(p.read_text())['elapsed_seconds'] for p in (output / 'phrases').glob('*/results.json')]
    if durations and stage not in {'complete', 'failed'}:
        state['eta_seconds'] = sum(durations)/len(durations)*(14000-completed)/1000
    write_json(output / 'status.json', state)
    write_json(branch_path(output, phrase) / 'status.json', dict(state, completed=step, total=1000,
               global_step=START+step, workers=[] if stage == 'branch complete' else workers))


def validate_partition(phrase):
    train, monitor = phrase['train_snippets'], phrase['monitor_snippets']
    rows = train+monitor
    if len(train) != 20 or len(monitor) != 5 or len({r['record_index'] for r in rows}) != 25:
        raise ValueError('not a disjoint 20/5 natural-context partition')
    if any((r['token_id'], r['left'], r['span'], r['right']) !=
           (phrase['native_id'], 24, phrase['original_pieces'], 24) for r in rows):
        raise ValueError('approved phrase or natural-context shape changed')


def prepare(output):
    if not (output / 'brief.before.md').exists() or not (output / 'approval.json').exists():
        raise ValueError('approved immutable brief and approval receipt required')
    if importlib.util.find_spec('fla') is not None:
        raise ValueError('FLA is visible but absent from the reference TD environment')
    proposal = json.loads((output / 'proposal.json').read_text())
    single = json.loads((SINGLE / 'config.json').read_text())
    full = json.loads((FULL / 'config.json').read_text())
    original = full['reference']
    if digest(SINGLE / 'results.json') != proposal['reference_result_sha256'] or digest(SINGLE / 'config.json') != proposal['reference_config_sha256']:
        raise ValueError('single-phrase reference changed')
    if digest(FULL / 'config.json') != single['reference_config_sha256']:
        raise ValueError('original full TD configuration changed')
    fingerprints = dict(single['sources'], **proposal['reference_source_fingerprints'])
    for path, expected in fingerprints.items():
        if digest(Path(path)) != expected:
            raise ValueError('reference source changed: ' + path)
    for name, expected in single['software'].items():
        try:
            actual = version(name)
        except PackageNotFoundError:
            actual = None
        if actual != expected:
            raise ValueError('TD software changed: ' + name)
    if digest(Path(proposal['initial_checkpoint'])) != single['initial_checkpoint_sha256']:
        raise ValueError('original native starting checkpoint changed')
    for name, expected in original['backbone_sha256'].items():
        if digest(Path(original['backbone_path']) / name) != expected:
            raise ValueError('original Qwen changed: ' + name)
    source = ROOT / 'results/qwen_olmo_superbpe_10gb'
    for path, expected in [(source / 'tokenizer.json', original['tokenizer_sha256']),
                           (source / 'model/tokenizer.model', original['supermerges_sha256']),
                           (source / 'distill-100k/data/snippets.jsonl', original['snippets_sha256'])]:
        if digest(path) != expected:
            raise ValueError('original tokenizer or TD corpus changed: ' + str(path))
    catalog = ExpansionCatalog.from_tokenizer(source / 'tokenizer.json', source / 'model/tokenizer.model')
    phrases = proposal['phrases']
    if len(phrases) != 14 or len({p['input_id'] for p in phrases}) != 14:
        raise ValueError('panel must have 14 distinct fixed phrases')
    control_ids = {p['input_id'] for p in proposal['control_phrases']}
    if any(p['input_id'] in control_ids or p['input_id'] == 248321 for p in phrases):
        raise ValueError('panel overlaps original phrase or fixed controls')
    wanted = {}
    for phrase in phrases:
        validate_partition(phrase)
        for sample in phrase['train_snippets']+phrase['monitor_snippets']:
            catalog.validate(sample)
            wanted[sample['record_index']] = sample
    if len(wanted) != 350:
        raise ValueError('panel snippets overlap between tokens')
    seen = set()
    last_record = max(wanted)
    with (source / 'distill-100k/data/snippets.jsonl').open() as handle:
        for index, line in enumerate(handle):
            if index in wanted:
                if dict(record_index=index, **json.loads(line)) != wanted[index]:
                    raise ValueError('approved natural snippet changed')
                seen.add(index)
            if index >= last_record:
                break
    if seen != wanted.keys():
        raise ValueError('not all approved source records found')
    if sum(counts(p, UPDATES)['original_snippet_token_occurrences'] for p in phrases) != proposal['counts']['original_snippet_token_occurrences']:
        raise ValueError('approved token budget changed')
    copy_plan = json.loads((COPIES / 'plan.json').read_text())['reference']
    copies = {s['input_id']: s for s in copy_plan['samples']}
    for phrase in phrases:
        if any(copies[phrase['input_id']][key] != phrase[key] for key in ['phrase', 'original_pieces', 'bin', 'kd_occurrences']):
            raise ValueError('fixed phrase metadata changed')
        catalog.validate(copy_sample(copies[phrase['input_id']], phrase['native_id']))
    paths = [Path(__file__), ROOT / 'scripts/train_qwen_phrase_panel.py', *map(Path, fingerprints)]
    settings = dict(proposal_sha256=digest(output / 'proposal.json'), brief_sha256=digest(output / 'brief.before.md'),
                    starting_checkpoint_sha256=single['initial_checkpoint_sha256'],
                    reference=single, sources={str(p): digest(p) for p in paths},
                    independent_resets=True, additional_updates=UPDATES, phrases=[p['input_id'] for p in phrases],
                    architecture=single['architecture'], counts=proposal['counts'], checkpoint_every=250)
    checked_json(output / 'config.json', settings)
    snapshots = output / 'source'
    snapshots.mkdir(exist_ok=True)
    for path in set(paths):
        shutil.copyfile(path, snapshots / (digest(path)[:12]+'-'+path.name))
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(original['backbone_path'], local_files_only=True)
    commons = []
    for phrase in phrases:
        directory = branch_path(output, phrase)
        directory.mkdir(parents=True, exist_ok=True)
        branch_proposal = dict(phrase=phrase, native_id=phrase['native_id'],
                              train_snippets=phrase['train_snippets'], monitor_snippets=phrase['monitor_snippets'])
        checked_json(directory / 'proposal.json', branch_proposal)
        answer = tokenizer.encode(phrase['phrase'].strip(), add_special_tokens=False)+[tokenizer.eos_token_id]
        if tokenizer.decode(answer[:-1], clean_up_tokenization_spaces=False) != phrase['phrase'].strip():
            raise ValueError('canonical copy target does not round-trip')
        branch_config = dict(panel_config_sha256=digest(output / 'config.json'), input_id=phrase['input_id'],
                             proposal_sha256=digest(directory / 'proposal.json'), copy_target_ids=answer,
                             evaluation_updates=single['evaluation_updates'])
        checked_json(directory / 'config.json', branch_config)
        if not (directory / 'status.json').exists():
            write_json(directory / 'status.json', dict(stage='not started', completed=0, total=1000))
        commons.append(dict(proposal=branch_proposal, settings=branch_config, identity=digest(directory / 'config.json'),
                            tokenizer=tokenizer, catalog=catalog, copy=copies[phrase['input_id']],
                            copy_context=copy_sample(copies[phrase['input_id']], phrase['native_id']),
                            controls=[copies[p['input_id']] for p in proposal['control_phrases']]))
    return proposal, settings, original, commons


def restore_branch(generator, optimizer, output, common, initial, initial_identity):
    active = output / 'active_checkpoint.pt'
    own = False
    if active.exists():
        header = torch.load(active, map_location='cpu', weights_only=True)
        own = header['branch_input_id'] == common['proposal']['phrase']['input_id']
        if not own:
            directory = output / 'phrases' / str(header['branch_input_id'])
            if not (directory / 'results.json').exists() or header['step'] != START+UPDATES or header['config_sha256'] != digest(directory / 'config.json'):
                raise ValueError('active checkpoint belongs to an incomplete or changed different branch')
        del header
    saved = restore(active if own else initial, generator, optimizer, common['identity'] if own else initial_identity)
    step = saved['step']-START
    phrase = common['proposal']['phrase']
    if (not 0 <= step <= UPDATES or optimizer_steps(optimizer) != [START+step]*2
            or [g['lr'] for g in optimizer.param_groups] != [3e-5, 3e-7]):
        raise ValueError('native Adam counters or learning rates differ')
    if own and (saved['counts'] != counts(phrase, step) or len(saved['vectors']) != step+1):
        raise ValueError('native continuation counts or vectors differ')
    return saved, own, step


def completed_result(directory, identity):
    result = json.loads((directory / 'results.json').read_text())
    if (result['config_sha256'] != identity or result['completed_updates'] != UPDATES
            or result['global_step'] != START+UPDATES or result['Adam_steps'] != [START+UPDATES]*2
            or result['generator_sha256'] != digest(directory / 'generator.pt')
            or result['vectors_sha256'] != digest(directory / 'vectors.pt')):
        raise ValueError('completed branch artifacts changed')
    return result


def train_branch(output, index, common, model, base_table, proposal, settings):
    phrase = common['proposal']['phrase']
    directory = branch_path(output, phrase)
    wall = time.perf_counter()
    publish(output, index, phrase, 0, 'restoring original generator and Adam')
    generator = MergeGenerator(MergeConfig(**settings['architecture'])).to('cuda')
    optimizer = optimizer_for(generator, 3e-7)
    saved, own, step = restore_branch(generator, optimizer, output, common, Path(proposal['initial_checkpoint']), settings['reference']['reference_config_sha256'])
    seconds = saved['continuation_train_seconds'] if own else 0.
    records = saved['records'] if own else []
    vectors = list(saved['vectors'].unbind(0)) if own else []
    write_json(directory / 'restore.json', dict(passed=True, source_global_step=saved['step'],
        Adam_steps=optimizer_steps(optimizer), rates=[g['lr'] for g in optimizer.param_groups],
        initial_checkpoint_sha256=settings['starting_checkpoint_sha256'],
        source='active native continuation' if own else proposal['initial_checkpoint'],
        independent_original_reset=not own, complete_Adam_and_RNG_restored=True))
    del saved
    # Reset every input row as well as generator/Adam, avoiding cross-phrase carryover.
    table = base_table.clone()
    if own:
        if not (directory / 'preflight.json').exists() or not (directory / 'step-zero-check.json').exists():
            raise ValueError('native continuation lacks its original preflight receipts')
        if (directory / 'metrics.jsonl').exists():
            shutil.copyfile(directory / 'metrics.jsonl', directory / 'metrics.before-resume.jsonl')
        (directory / 'metrics.jsonl').write_text(''.join(json.dumps(r, allow_nan=False)+'\n' for r in records))
    else:
        if (directory / 'metrics.jsonl').exists():
            raise ValueError('incomplete branch has metrics but no resumable native checkpoint; stop for review')
        publish(output, index, phrase, 0, 'checking step-zero copy failure')
        initial = measure(generator, model, table, common, 0)
        write_json(directory / 'step-zero.json', initial)
        if initial['correct'] or initial['response'].strip() != phrase['starting_response'].strip():
            raise ValueError(f'step-zero failure differs for {phrase["input_id"]}; no optimizer updates')
        from experiments.qwen_instruct_eval import generate
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            [(response, capped)] = generate(model, common['tokenizer'], model.get_input_embeddings().weight,
                [common['copy']['stock']], 64, 42, greedy=True, thinking=False)
        if capped or response.strip() != phrase['phrase'].strip():
            raise ValueError('original Qwen no longer copies selected phrase correctly')
        write_json(directory / 'step-zero-check.json', dict(passed=True, stock_response=response,
                   generator_response=initial['response'], expected_generator_response=phrase['starting_response']))
        write_json(directory / 'controls-step0.json', control_scores(generator, model, table, common))
        preflight(generator, common['catalog'], model, phrase['train_snippets'], directory)
        append(directory, records, dict(kind='evaluation', **initial))
        with torch.no_grad():
            vectors.append(common['catalog'].generate(generator, model.get_input_embeddings(), [phrase['native_id']])[0].detach().cpu().clone())
    generator.train()

    def save():
        save_torch(output / 'active_checkpoint.pt', dict(generator=cpu_tree(generator.state_dict()),
            optimizer=cpu_tree(optimizer.state_dict()), step=START+step,
            config_sha256=common['identity'], branch_input_id=phrase['input_id'], counts=counts(phrase, step),
            continuation_train_seconds=seconds, torch_rng=torch.get_rng_state(),
            cuda_rng=[r.cpu() for r in torch.cuda.get_rng_state_all()], records=records, vectors=torch.stack(vectors)))

    print(f'Branch {index+1}/14 {phrase["input_id"]} {phrase["phrase"]!r}: restored global {START+step}; Adam {optimizer_steps(optimizer)}', flush=True)
    publish(output, index, phrase, step, 'running')
    for update in range(step+1, UPDATES+1):
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        began = time.perf_counter()
        teacher, student = hidden_pair(generator, common['catalog'], model.model.language_model,
                                       model.get_input_embeddings(), phrase['train_snippets'])
        loss = F.mse_loss(student, teacher)
        if not torch.isfinite(loss):
            raise ValueError('nonfinite training loss')
        loss.backward()
        optimizer.step()
        torch.cuda.synchronize()
        seconds += time.perf_counter()-began
        step = update
        append(directory, records, dict(kind='training', step=step, global_step=START+step,
                                       pre_update_train_mse=float(loss.detach()), train_seconds=seconds))
        with torch.no_grad():
            vectors.append(common['catalog'].generate(generator, model.get_input_embeddings(), [phrase['native_id']])[0].detach().cpu().clone())
        if step in common['settings']['evaluation_updates']:
            values = measure(generator, model, table, common, step)
            append(directory, records, dict(kind='evaluation', train_seconds=seconds, **values))
            publish(output, index, phrase, step, 'running', latest=values, branch_train_seconds=seconds)
            print(f'{phrase["input_id"]} step {step}: MSE {values["train_mse"]:.6f}; copy {values["response"]!r}; exact {values["correct"]}', flush=True)
        if step % 250 == 0:
            save()
            print(f'{phrase["input_id"]}: saved active checkpoint at {step}', flush=True)
    if optimizer_steps(optimizer) != [START+UPDATES]*2 or len(vectors) != UPDATES+1:
        raise ValueError('final Adam counters or vector length differ')
    if any(p.requires_grad or p.grad is not None for p in model.parameters()):
        raise ValueError('frozen Qwen acquired gradients')
    write_json(directory / 'controls-step1000.json', control_scores(generator, model, table, common))
    save_torch(directory / 'generator.pt', dict(generator=cpu_tree(generator.state_dict()),
               step=START+UPDATES, config_sha256=common['identity'], architecture=settings['architecture']))
    save_torch(directory / 'vectors.pt', dict(steps=list(range(UPDATES+1)), vectors=torch.stack(vectors), config_sha256=common['identity']))
    evaluations = [r for r in records if r['kind'] == 'evaluation']
    if [r['step'] for r in evaluations] != common['settings']['evaluation_updates']:
        raise ValueError('evaluation grid differs from approved protocol')
    for path, expected in settings['sources'].items():
        if digest(Path(path)) != expected:
            raise ValueError('source changed during training: ' + path)
    result = dict(input_id=phrase['input_id'], phrase=phrase['phrase'], bin=phrase['bin'],
        completed_updates=UPDATES, global_step=START+UPDATES, counts=counts(phrase, UPDATES),
        initial=evaluations[0], final=evaluations[-1],
        first_observed_recovery_step=next((r['step'] for r in evaluations if r['correct']), None),
        evaluation_steps=[r['step'] for r in evaluations], train_seconds=seconds,
        elapsed_seconds=time.perf_counter()-wall, all_Qwen_parameters_frozen=True,
        Adam_steps=optimizer_steps(optimizer), config_sha256=common['identity'],
        generator_sha256=digest(directory / 'generator.pt'), vectors_sha256=digest(directory / 'vectors.pt'))
    write_json(directory / 'results.json', result)
    publish(output, index, phrase, UPDATES, 'branch complete')
    write_json(directory / 'status.json', dict(stage='complete', completed=UPDATES, total=UPDATES,
               global_step=START+UPDATES, at_utc=datetime.now(timezone.utc).isoformat(),
               elapsed_seconds=result['elapsed_seconds'], workers=[]))
    with (output / 'brief.md').open('a') as stream:
        stream.write(f'\nCompleted branch {index+1}/14, ID{phrase["input_id"]} {phrase["phrase"]!r}: '
                     f'1,000 updates, first observed recovery {result["first_observed_recovery_step"]}, '
                     f'final response {result["final"]["response"]!r}. Artifacts: {directory}. No scientific deviations.\n')
    print(f'COMPLETED branch {index+1}/14: {phrase["phrase"]!r}; final {result["final"]["response"]!r}', flush=True)
    return result


def run(output=OUTPUT):
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    if not (output / 'started.json').exists():
        write_json(output / 'started.json', dict(at_utc=datetime.now(timezone.utc).isoformat()))
    write_json(output / 'status.json', dict(stage='validating approved panel', completed=0, total=14000,
               at_utc=datetime.now(timezone.utc).isoformat(), workers=[dict(profile='Eagle3', task='Verify reference identities and 350 existing snippets')]))
    proposal, settings, original, commons = prepare(output)
    if (output / 'results.json').exists():
        if json.loads((output / 'results.json').read_text())['config_sha256'] != digest(output / 'config.json'):
            raise ValueError('completed panel configuration differs')
        for common in commons:
            completed_result(branch_path(output, common['proposal']['phrase']), common['identity'])
        publish(output, 13, proposal['phrases'][-1], UPDATES, 'complete', completed_branches=14)
        print('Panel already completed; no retraining', flush=True)
        return
    print('Panel verified: 14 independent original-checkpoint resets; Qwen frozen; no copy loss', flush=True)
    model = _load_backbone(original['backbone_path'], None)
    base_table = extended_input_weight(model.get_input_embeddings().weight, FULL / 'model')
    results = []
    for index, common in enumerate(commons):
        directory = branch_path(output, common['proposal']['phrase'])
        if (directory / 'results.json').exists():
            result = completed_result(directory, common['identity'])
            print(f'Already completed {result["input_id"]}; skipping without retraining', flush=True)
        else:
            result = train_branch(output, index, common, model, base_table, proposal, settings)
        results.append(result)
    write_json(output / 'results.json', dict(config_sha256=digest(output / 'config.json'),
        completed_branches=14, total_updates=14000, counts=proposal['counts'],
        recovered_at_end=sum(r['final']['correct'] for r in results),
        ever_recovered=sum(r['first_observed_recovery_step'] is not None for r in results), branches=results))
    publish(output, 13, proposal['phrases'][-1], UPDATES, 'complete', completed_branches=14)
    with (output / 'brief.md').open('a') as stream:
        stream.write('\nPANEL COMPLETE: all14 independent branches /14,000 updates. Exact counts and per-branch results in results.json. No scientific deviations recorded.\n')
