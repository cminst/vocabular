"""Controlled final-projection learning-rate tests for shared Token Distillation."""

import copy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import struct
import time

import torch
from torch.nn import functional as F

from experiments.qwen_distill_compare import identity_check
from experiments.qwen_generator_norms import geometry
from experiments.qwen_merge_distill import checkpoint, digest, write_json
from experiments.qwen_merge_generator import ExpansionCatalog, MergeConfig, MergeGenerator, generated_table, hidden_pair
from experiments.qwen_merge_lr import measure_rows, optimizer_steps
from experiments.qwen_token_distill import _batches, _examples, _load_backbone


ROOT=Path(__file__).resolve().parents[1]
REFERENCE=Path('/data/vocabular/qwen-merge-distill-instruct')
OUTPUT=REFERENCE/'diagnostics/projection-lr'
BODY_LR=3e-5
ARMS=[('3e-6',3e-6),('3e-7',3e-7),('3e-8',3e-8)]
UPDATES=2000
EVALUATIONS={100,500,1000,1500,2000}
PROBES={1,2,5,10,20,50,100}


def optimizer_for(generator, projection_lr):
    """Every parameter appears once; only the final weight and bias get a new LR."""
    body=[];projection=[]
    for name,parameter in generator.named_parameters():
        (projection if name.startswith('output_projection.') else body).append(parameter)
    parameters=body+projection
    if len({id(p) for p in parameters})!=len(parameters) or len(parameters)!=len(list(generator.parameters())):
        raise ValueError('optimizer groups omit or duplicate parameters')
    if len(projection)!=2:
        raise ValueError('expected exactly final projection weight and bias')
    return torch.optim.AdamW([dict(params=body,lr=BODY_LR),dict(params=projection,lr=projection_lr)],
        betas=(.9,.999),eps=1e-8,weight_decay=0.)


def events(folder):
    path=folder/'metrics.jsonl'
    return [json.loads(s) for s in path.read_text().splitlines()] if path.exists() else []


def event(folder,record):
    with (folder/'metrics.jsonl').open('a') as stream:
        stream.write(json.dumps(dict(record,at_utc=datetime.now(timezone.utc).isoformat()),allow_nan=False)+'\n')


@torch.inference_mode()
def measure(generator,common):
    rows=generated_table(generator,common['catalog'],common['model'].get_input_embeddings(),common['native'])
    score=measure_rows(rows,common['model'],common['native'],common['panel'],common['panel_batches'])
    score.update(geometry(rows))
    return score


def prepare(output):
    if not (output/'brief.md').is_file():
        raise ValueError('saved scientific brief required')
    torch.set_num_threads(8);torch.manual_seed(42);torch.backends.cuda.matmul.allow_tf32=False
    original=json.loads((REFERENCE/'config.json').read_text())
    for name,expected in original['sources'].items():
        if digest(ROOT/name)!=expected:
            raise ValueError('original source changed: '+name)
    source=ROOT/'results/qwen_olmo_superbpe_10gb'
    snippets=source/'distill-100k/data/snippets.jsonl'
    meta_path=source/'distill-100k/data/data.json'
    if digest(snippets)!=original['snippets_sha256'] or digest(meta_path)!=original['data_sha256']:
        raise ValueError('data changed')
    examples=_examples(snippets);batches=_batches(examples,32)
    order=hashlib.sha256()
    for batch in batches:
        order.update(struct.pack('<I',len(batch)));order.update(struct.pack('<'+'I'*len(batch),*batch))
    if order.hexdigest()!=original['ordered_batches_sha256']:
        raise ValueError('original batch plan changed')
    selection_path=REFERENCE/'diagnostics/final-fit/selection.json'
    panel=[examples[i] for i in json.loads(selection_path.read_text())['record_indices']]
    initial_path=REFERENCE/'model/initial_generator.pt'
    initial=torch.load(initial_path,map_location='cpu',weights_only=True)
    if initial['config_sha256']!=digest(REFERENCE/'config.json'):
        raise ValueError('initial generator belongs to another config')
    meta=json.loads(meta_path.read_text())
    catalog=ExpansionCatalog.from_tokenizer(source/'tokenizer.json',source/'model/tokenizer.model')
    for sample in panel:
        catalog.validate(sample)
    paths=[Path(__file__),ROOT/'scripts/train_qwen_projection_lr.py',ROOT/'experiments/qwen_merge_lr.py',
           ROOT/'experiments/qwen_generator_norms.py',ROOT/'experiments/qwen_distill_compare.py',selection_path,initial_path]
    settings=dict(reference=original,reference_config_sha256=digest(REFERENCE/'config.json'),
        source_sha256={str(p):digest(p) for p in paths},body_learning_rate=BODY_LR,projection_rates=ARMS,
        updates=UPDATES,control_updates=100,evaluate_at=sorted(EVALUATIONS|{0}),batch_size=32,
        optimizer=dict(name='AdamW',betas=[.9,.999],eps=1e-8,weight_decay=0.,schedule='constant',clipping=None),
        expected_counts=dict(snippets=63848,original_snippet_tokens=3199675,matched_hidden_positions=1585742),
        software=dict(torch=torch.__version__,gpu=torch.cuda.get_device_name(0)))
    settings=json.loads(json.dumps(settings))
    if (output/'config.json').exists() and json.loads((output/'config.json').read_text())!=settings:
        raise ValueError('scientific configuration changed; do not overwrite')
    write_json(output/'config.json',settings)
    model=_load_backbone(original['backbone_path'],None)
    for name,expected in original['backbone_sha256'].items():
        if digest(Path(original['backbone_path'])/name)!=expected:
            raise ValueError('Qwen weights changed')
    identity=identity_check(model)
    return dict(config=original,settings=settings,identity=digest(output/'config.json'),
        examples=examples,batches=batches,panel=panel,panel_batches=_batches(panel,32),
        native=meta['selected_native_ids'],catalog=catalog,model=model,initial=initial,
        probe_ids=sorted({s['token_id'] for s in panel}),identity_mse=identity)


def new_generator(common):
    torch.manual_seed(42)
    generator=MergeGenerator(MergeConfig(**common['config']['architecture'])).to('cuda')
    generator.load_state_dict(common['initial']['generator'])
    return generator


def control(output,common):
    path=output/'control.json'
    if path.exists():
        saved=json.loads(path.read_text())
        if saved['config_sha256']!=common['identity'] or not saved['passed']:
            raise ValueError('control invalid')
        return
    generator=new_generator(common);optimizer=optimizer_for(generator,BODY_LR)
    numerator=positions=0;first_loss=None
    for indices in common['batches'][:100]:
        samples=[common['examples'][i] for i in indices]
        optimizer.zero_grad(set_to_none=True)
        teacher,student=hidden_pair(generator,common['catalog'],common['model'].model.language_model,
            common['model'].get_input_embeddings(),samples)
        loss=F.mse_loss(student,teacher)
        if first_loss is None:first_loss=float(loss.detach())
        loss.backward();optimizer.step()
        n=student.shape[0]*student.shape[1];numerator+=float(loss.detach())*n;positions+=n
    expected=next(r['recent_mse'] for r in events(REFERENCE/'diagnostics/lr-pilots') if
        r.get('kind')=='training' and r.get('phase')=='fresh' and r.get('lr_key')=='3e-5' and r.get('step')==100)
    observed=numerator/positions
    passed=abs(expected-observed)<1e-7 and optimizer_steps(optimizer)==[100,100]
    receipt=dict(passed=passed,config_sha256=common['identity'],identity_mse=common['identity_mse'],
        first_loss=first_loss,weighted_mse=observed,reference_weighted_mse=expected,
        absolute_error=abs(observed-expected),positions=positions,optimizer_steps=optimizer_steps(optimizer))
    write_json(path,receipt)
    if not passed:raise ValueError('two-group optimizer failed unchanged-LR trajectory check')
    print('CONTROL PASSED',json.dumps(receipt),flush=True)
    del optimizer,generator


def run(output=OUTPUT):
    output.mkdir(parents=True,exist_ok=True)
    if (output/'results.json').exists():raise ValueError('completed pilot exists')
    started=time.perf_counter();common=prepare(output)
    write_json(output/'status.json',dict(stage='running',completed=0,total=6000,
        workers=[dict(profile='Eagle3',task='100-update unchanged-LR optimizer control')]))
    control(output,common)
    baseline=output/'baseline.json'
    if not baseline.exists():
        generator=new_generator(common)
        value=measure(generator,common)
        original=json.loads((REFERENCE/'diagnostics/lr-pilots/fresh-baseline.json').read_text())
        if abs(value['mse_all']-original['mse_all'])>1e-7:
            raise ValueError('initial fixed-panel MSE differs from original')
        write_json(baseline,value);del generator
    done=0
    for key,rate in ARMS:
        folder=output/key;folder.mkdir(exist_ok=True)
        identity=hashlib.sha256((common['identity']+key).encode()).hexdigest()
        if (folder/'results.json').exists():
            if json.loads((folder/'results.json').read_text())['config_sha256']!=identity:
                raise ValueError('completed arm differs')
            done+=UPDATES;continue
        generator=new_generator(common);optimizer=optimizer_for(generator,rate)
        local=0;counts=dict(snippets=0,original_snippet_tokens=0,matched_hidden_positions=0);seconds=0.
        path=folder/'checkpoint.pt'
        if path.exists():
            saved=torch.load(path,map_location='cpu',weights_only=True)
            if saved['config_sha256']!=identity:raise ValueError('checkpoint belongs to another arm')
            generator.load_state_dict(saved['generator']);optimizer.load_state_dict(copy.deepcopy(saved['optimizer']))
            local=saved['step'];counts=saved['counts'];seconds=saved['train_seconds']
            if [g['lr'] for g in optimizer.param_groups]!=[BODY_LR,rate] or optimizer_steps(optimizer)!=[local,local]:
                raise ValueError('restored optimizer rates or counters differ')
            torch.set_rng_state(saved['torch_rng']);torch.cuda.set_rng_state_all(saved['cuda_rng']);del saved
        def status(stage,step,**extra):
            value=dict(stage=stage,completed=step,total=UPDATES,projection_lr=rate,body_lr=BODY_LR,
                train_seconds=seconds,counts=counts,at_utc=datetime.now(timezone.utc).isoformat(),**extra)
            write_json(folder/'status.json',value)
            remaining=(6000-(done+step))*seconds/step if step else None
            write_json(output/'status.json',dict(value,stage='running',completed=done+step,total=6000,
                current_arm=key,elapsed_seconds=time.perf_counter()-started,eta_seconds=remaining,
                workers=[dict(profile='Eagle3',task=f'Projection LR{key}: {step:,}/2,000 updates; others run sequentially')]))
        if not events(folder):event(folder,dict(kind='evaluation',step=0,**json.loads(baseline.read_text())))
        if local in EVALUATIONS and not any(r.get('kind')=='evaluation' and r.get('step')==local for r in events(folder)):
            status('scoring',local)
            event(folder,dict(kind='evaluation',step=local,**measure(generator,common)))
        numerator=positions=0
        generator.train();status('running',local)
        for index in range(local,UPDATES):
            step=index+1;samples=[common['examples'][i] for i in common['batches'][index]]
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.synchronize();t=time.perf_counter()
            if step in PROBES:
                with torch.no_grad():before=common['catalog'].generate(generator,common['model'].get_input_embeddings(),common['probe_ids']).detach().clone()
            teacher,student=hidden_pair(generator,common['catalog'],common['model'].model.language_model,
                common['model'].get_input_embeddings(),samples)
            loss=F.mse_loss(student,teacher)
            if not torch.isfinite(loss):raise ValueError('nonfinite training loss')
            loss.backward();optimizer.step();torch.cuda.synchronize();seconds+=time.perf_counter()-t
            counts['snippets']+=len(samples);counts['original_snippet_tokens']+=sum(len(s['teacher']) for s in samples)
            n=student.shape[0]*student.shape[1];counts['matched_hidden_positions']+=n
            numerator+=float(loss.detach())*n;positions+=n
            if step in PROBES:
                with torch.no_grad():
                    after=common['catalog'].generate(generator,common['model'].get_input_embeddings(),common['probe_ids'])
                    record=dict(kind='probe',step=step,**geometry(after),update_norm_mean=float((after-before).norm(dim=-1).mean()))
                    event(folder,record);print('PROBE',key,json.dumps(record),flush=True);del before,after
            if step%100==0:
                event(folder,dict(kind='training',step=step,recent_mse=numerator/positions,counts=counts,train_seconds=seconds))
                print(f'LR{key} {step}/2000: MSE {numerator/positions:.6f}',flush=True)
                numerator=positions=0;status('running',step)
            if step in EVALUATIONS:
                checkpoint(path,generator,optimizer,step,identity,counts,seconds)
                status('scoring',step)
                score=measure(generator,common)
                if score['examples']!=1024 or score['matched_positions']!=25322:raise ValueError('panel accounting changed')
                event(folder,dict(kind='evaluation',step=step,**score))
                print(f'FIXED LR{key} step{step}: MSE {score["mse_all"]:.6f}; KL {score["kl_endpoint"]:.6f}; norm {score["norm_mean"]:.4f}',flush=True)
            if step%10==0:status('running',step)
        if counts!=common['settings']['expected_counts'] or optimizer_steps(optimizer)!=[UPDATES,UPDATES]:
            raise ValueError('final exact counts or Adam steps differ')
        if any(p.requires_grad or p.grad is not None for p in common['model'].parameters()):
            raise ValueError('frozen Qwen acquired gradients')
        write_json(folder/'results.json',dict(config_sha256=identity,body_lr=BODY_LR,projection_lr=rate,
            updates=UPDATES,counts=counts,train_seconds=seconds,score=score,optimizer_steps=optimizer_steps(optimizer)))
        status('complete',UPDATES);done+=UPDATES
        del generator,optimizer;torch.cuda.empty_cache()
    for path,expected in common['settings']['source_sha256'].items():
        if digest(Path(path))!=expected:raise ValueError('input/source changed during tests')
    write_json(output/'results.json',dict(config_sha256=common['identity'],arms=ARMS,additional_updates=6000,
        control_updates=100,elapsed_seconds=time.perf_counter()-started))
    write_json(output/'status.json',dict(stage='complete',completed=6000,total=6000,
        elapsed_seconds=time.perf_counter()-started,at_utc=datetime.now(timezone.utc).isoformat()))
    with (output/'brief.md').open('a') as stream:
        stream.write('\nCOMPLETED:3x2,000 fresh updates plus100 control; exact per-arm counts63848 snippets/3199675 original snippet tokens/1585742 matched positions. Latest weights+Adam checkpoints and score events retained per arm. No automatic extension or benchmark generation. See results.json and each arm/results.json.\n')
