"""Portable, exact-checkpoint continuation of the four Token Distillation arms."""

import copy
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import signal
import struct
import time

import torch
from torch.nn import functional as F

from experiments.qwen_merge_distill import cpu_tree, digest, save_torch, write_json
from experiments.qwen_merge_generator import ExpansionCatalog, MergeConfig, MergeGenerator, generated_table, hidden_pair
from experiments.qwen_merge_lr import measure_rows
from experiments.qwen_token_distill import _batches, _examples, _hidden_pair, _load_backbone


ARM_NAMES = ('independent', 'generator-1e-4', 'generator-3e-5', 'generator-1e-5')
STOP_REQUESTED = []


def check_scores(expected, actual):
    """Predeclared cross-device checks; exact state checks are separate."""
    deltas = {}
    for key, tolerance in [('mse_all', .01), ('kl_endpoint', .01), ('norm_mean', .001)]:
        relative = abs(actual[key] - expected[key]) / max(abs(expected[key]), 1e-12)
        deltas[key] = relative
        if relative > tolerance:
            raise ValueError(f'cross-device {key} mismatch: {actual[key]} vs {expected[key]}, relative {relative} > {tolerance}')
    if actual['examples'] != 1024 or actual['matched_positions'] != 25322:
        raise ValueError('fixed-panel target accounting changed')
    return deltas


def load_optimizer(parameters, saved, learning_rate, expected_step):
    """Independent Adam ownership, including its CPU step scalars."""
    optimizer = torch.optim.AdamW(parameters, lr=learning_rate, weight_decay=0.)
    optimizer.load_state_dict(copy.deepcopy(saved))
    for group in optimizer.param_groups:
        if (group['lr'] != learning_rate or tuple(group['betas']) != (.9, .999)
                or group['eps'] != 1e-8 or group['weight_decay'] != 0):
            raise ValueError('restored optimizer hyperparameters changed')
    for group, source_group in zip(optimizer.param_groups, saved['param_groups'], strict=True):
        for parameter, source_id in zip(group['params'], source_group['params'], strict=True):
            state, source = optimizer.state[parameter], saved['state'][source_id]
            if int(state['step']) != expected_step:
                raise ValueError('restored Adam step differs from model/data step')
            for key, tensor in source.items():
                if isinstance(tensor, torch.Tensor) and not torch.equal(state[key].cpu(), tensor.cpu()):
                    raise ValueError(f'Adam state restore changed {key}')
    return optimizer


def event(folder, record):
    record = dict(record, at_utc=datetime.now(timezone.utc).isoformat(), hardware='Tillicum H200')
    with (folder/'metrics.jsonl').open('a') as stream:
        stream.write(json.dumps(record, allow_nan=False)+'\n')


def identity_check(model):
    sample = dict(token_id=0, teacher=[11, 12, 13, 14], left=1, span=1, right=2)
    vector = model.get_input_embeddings().weight[12:13].detach().float().clone().requires_grad_()
    a, b = _hidden_pair(model.model.language_model, model.get_input_embeddings(), vector, [sample], {0: 0})
    error = float(F.mse_loss(a, b).detach())
    if error > 1e-8:
        raise ValueError(f'identical-input MSE failed: {error}')
    return error


def prepare(root):
    torch.set_num_threads(8)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    if torch.cuda.device_count() != 1 or 'H200' not in torch.cuda.get_device_name(0):
        raise ValueError('expected exactly one allocated H200')
    if importlib.util.find_spec('fla') is not None:
        raise ValueError('FLA is available here but absent in the reference; do not silently switch kernels')
    manifest = json.loads((root/'manifest.json').read_text())
    for relative, expected in manifest['files'].items():
        if digest(root/relative) != expected:
            raise ValueError('input fingerprint changed: '+relative)
    code = Path(__file__).resolve().parents[1]
    for relative, expected in manifest['code_sha256'].items():
        if digest(code/relative) != expected:
            raise ValueError('code fingerprint changed: '+relative)
    for name, expected in manifest['backbone_sha256'].items():
        if digest(Path(manifest['backbone'])/name) != expected:
            raise ValueError('frozen backbone fingerprint changed: '+name)
    examples = _examples(root/'inputs/snippets.jsonl')
    batches = _batches(examples, 32)
    order = hashlib.sha256()
    for batch in batches:
        order.update(struct.pack('<I', len(batch)))
        order.update(struct.pack('<'+'I'*len(batch), *batch))
    if order.hexdigest() != manifest['ordered_batches_sha256']:
        raise ValueError('original batch order changed')
    meta = json.loads((root/'inputs/data.json').read_text())
    selection = json.loads((root/'inputs/selection.json').read_text())
    panel = [examples[i] for i in selection['record_indices']]
    panel_batches = _batches(panel, 32)
    catalog = ExpansionCatalog.from_tokenizer(root/'inputs/tokenizer.json', root/'inputs/tokenizer.model')
    for sample in panel:
        catalog.validate(sample)
    model = _load_backbone(manifest['backbone'], None)
    if any(p.requires_grad for p in model.parameters()):
        raise ValueError('Qwen must be completely frozen')
    identity = identity_check(model)
    return dict(manifest=manifest, examples=examples, batches=batches,
                native=meta['selected_native_ids'], panel=panel, panel_batches=panel_batches,
                catalog=catalog, model=model, identity_mse=identity,
                config_sha256=digest(root/'manifest.json'))


def train_arm(root, common, name, stop_at, probe=False):
    manifest, model = common['manifest'], common['model']
    arm = manifest['arms'][name]
    folder = root/'output'/name
    folder.mkdir(parents=True, exist_ok=True)
    own = folder/'checkpoint.pt'
    source = own if own.exists() else root/arm['checkpoint']
    saved = torch.load(source, map_location='cpu', weights_only=True)
    start = saved['step']
    if own.exists() and saved['manifest_sha256'] != common['config_sha256']:
        raise ValueError('continuation manifest changed')
    if not own.exists() and (start != 2000 or saved['config_sha256'] != arm['source_config_sha256']):
        raise ValueError('wrong original 2k checkpoint')
    if arm['kind'] == 'generator':
        trainable = MergeGenerator(MergeConfig(**manifest['architecture'])).to('cuda')
        trainable.load_state_dict(saved['generator'])
        for key, value in trainable.state_dict().items():
            if not torch.equal(value.cpu(), saved['generator'][key]):
                raise ValueError('generator restore changed weights')
        parameters = list(trainable.parameters())
        trainable.train()
    else:
        trainable = torch.nn.Parameter(saved['rows'].to('cuda').clone())
        if not torch.equal(trainable.detach().cpu(), saved['rows']):
            raise ValueError('independent-row restore changed weights')
        parameters = [trainable]
    optimizer = load_optimizer(parameters, saved['optimizer'], arm['learning_rate'], start)
    torch.set_rng_state(saved['torch_rng'])
    torch.cuda.set_rng_state_all(saved['cuda_rng'])
    counts = dict(saved['counts'])
    training_seconds = saved.get('additional_train_seconds', 0.)
    del saved
    mapping = {token:i for i,token in enumerate(common['native'])}
    started = time.perf_counter()

    def status(stage, step, **extra):
        per_step = training_seconds/(step-2000) if step>2000 else None
        write_json(folder/'status.json', dict(stage=stage, completed=step, total=20000,
            elapsed_seconds=time.perf_counter()-started, additional_train_seconds=training_seconds,
            eta_seconds=(20000-step)*per_step if per_step else None,
            at_utc=datetime.now(timezone.utc).isoformat(), counts=counts,
            arm=name, learning_rate=arm['learning_rate'], probe=probe, **extra))

    def save(step):
        t=time.perf_counter()
        value=dict(manifest_sha256=common['config_sha256'],step=step,
            optimizer=cpu_tree(optimizer.state_dict()),counts=counts,
            additional_train_seconds=training_seconds,torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state_all())
        value['generator' if arm['kind']=='generator' else 'rows'] = (
            cpu_tree(trainable.state_dict()) if arm['kind']=='generator' else trainable.detach().cpu())
        save_torch(own,value)
        return time.perf_counter()-t

    def score(step):
        status('scoring',step)
        t=time.perf_counter()
        table = (generated_table(trainable, common['catalog'], model.get_input_embeddings(), common['native'])
                 if arm['kind']=='generator' else trainable.detach().to(device='cpu',dtype=torch.bfloat16))
        result=measure_rows(table, model, common['native'], common['panel'], common['panel_batches'])
        seconds=time.perf_counter()-t
        if step==2000:
            result['reference_relative_differences']=check_scores(arm['expected_2k_metrics'], result)
        event(folder,dict(kind='evaluation',step=step,score_seconds=seconds,**result))
        print(f'{name} FIXED {step}: MSE {result["mse_all"]:.6f}; KL {result["kl_endpoint"]:.6f}; norm {result["norm_mean"]:.4f}',flush=True)
        return seconds

    existing=[json.loads(s) for s in (folder/'metrics.jsonl').read_text().splitlines()] if (folder/'metrics.jsonl').exists() else []
    scores=[x for x in existing if x['kind']=='evaluation']
    score_seconds=scores[-1]['score_seconds'] if scores else 0.
    if start%500==0 and not any(x['step']==start for x in scores):
        score_seconds=score(start)
    print(f'{name}: exact weights/Adam/RNG restored at update{start}, LR{arm["learning_rate"]}',flush=True)
    durations=[]; numerator=elements=0
    last_save_seconds=0.
    for index in range(start, stop_at):
        status('running',index)
        batch=[common['examples'][i] for i in common['batches'][index]]
        torch.cuda.synchronize();t=time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        if arm['kind']=='generator':
            teacher,student=hidden_pair(trainable,common['catalog'],model.model.language_model,model.get_input_embeddings(),batch)
        else:
            teacher,student=_hidden_pair(model.model.language_model,model.get_input_embeddings(),trainable,batch,mapping)
        loss=F.mse_loss(student,teacher)
        if not torch.isfinite(loss):
            raise ValueError(f'{name}: nonfinite loss at{index+1}')
        loss.backward();optimizer.step();torch.cuda.synchronize()
        duration=time.perf_counter()-t;durations.append(duration);training_seconds+=duration
        counts['snippets']+=len(batch)
        counts['original_snippet_tokens']+=sum(len(s['teacher']) for s in batch)
        counts['matched_hidden_positions']+=student.shape[0]*student.shape[1]
        numerator+=float(loss.detach())*student.numel();elements+=student.numel()
        step=index+1
        if step%100==0:
            event(folder,dict(kind='training',step=step,recent_mse=numerator/elements,
                additional_train_seconds=training_seconds,seconds_per_update=sum(durations[-100:])/len(durations[-100:])))
            print(f'{name} update{step}/20000: recent MSE {numerator/elements:.6f}; {duration:.3f}s/update',flush=True)
            numerator=elements=0
        if step%500==0 or step==stop_at or STOP_REQUESTED:
            status('saving',step);last_save_seconds=save(step)
        if step%500==0:
            score_seconds=score(step)
        if STOP_REQUESTED:
            status('interrupted',step,error='Slurm signal received; latest state saved')
            raise RuntimeError(f'{name}: interrupted by signal {STOP_REQUESTED[-1]}')
    if any(p.requires_grad or p.grad is not None for p in model.parameters()):
        raise ValueError('frozen Qwen acquired trainable parameters or gradients')
    stage='preflight_complete' if probe else 'complete'
    status(stage,stop_at)
    if not probe:
        if counts!=manifest['expected_20k_counts']:
            raise ValueError('completed source/matched-position counts differ from original plan')
        write_json(folder/'results.json',dict(completed=stop_at,counts=counts,
            additional_train_seconds=training_seconds,manifest_sha256=common['config_sha256']))
    profile=dict(arm=name,start=start,stop=stop_at,updates=len(durations),
        mean_seconds_per_update=sum(durations)/len(durations) if durations else None,
        checkpoint_seconds=last_save_seconds,score_seconds=score_seconds)
    if probe:
        if not durations:
            if not (folder/'profile.json').exists():
                raise RuntimeError('preflight checkpoint exists but timing metadata is missing; do not guess throughput')
            profile=json.loads((folder/'profile.json').read_text())
        else:
            write_json(folder/'profile.json',profile)
    del optimizer,trainable
    torch.cuda.empty_cache()
    return profile


def run(root, stage, arm=None):
    root=root.resolve()
    for signum in (signal.SIGTERM, signal.SIGUSR1):
        signal.signal(signum,lambda signum,_frame: STOP_REQUESTED.append(signum))
    started=time.perf_counter()
    common=prepare(root)
    setup_seconds=time.perf_counter()-started
    write_json(root/f'environment-{stage}-{arm or "all"}.json',dict(torch=torch.__version__,gpu=torch.cuda.get_device_name(0),
         identity_mse=common['identity_mse'],setup_seconds=setup_seconds,
         visible_devices=1,tf32=False))
    if stage=='probe':
        profiles=[]
        for name in ARM_NAMES:
            profile=train_arm(root,common,name,2100,probe=True)
            if profile['updates']:
                profile['projected_production_seconds']=(17900*profile['mean_seconds_per_update']+
                    36*(profile['checkpoint_seconds']+profile['score_seconds'])+setup_seconds)
            profiles.append(profile)
        write_json(root/'probe.json',dict(profiles=profiles,elapsed_seconds=time.perf_counter()-started))
        if any(p.get('projected_production_seconds',0)>4*3600-120 for p in profiles):
            raise RuntimeError('measured projection exceeds the approved four-hour production allocation; do not extend resources automatically')
        write_json(root/'probe-complete.json',dict(ok=True,at_utc=datetime.now(timezone.utc).isoformat()))
    else:
        if arm not in ARM_NAMES:raise ValueError('select one known comparison arm')
        if not (root/'probe-complete.json').exists():raise ValueError('preflight did not complete')
        train_arm(root,common,arm,20000)
