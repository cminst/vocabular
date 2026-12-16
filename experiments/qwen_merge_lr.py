"""Matched fresh-start and Adam-preserving continuation LR pilots."""

import copy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import struct
import time

import torch
from torch.nn import functional as F

from experiments.qwen_merge_distill import checkpoint, digest, preflight, restore, write_json
from experiments.qwen_merge_generator import ExpansionCatalog, MergeConfig, MergeGenerator, generated_table, hidden_pair
from experiments.qwen_token_distill import BASE_REGULAR, _batches, _examples, _hidden_pair, _load_backbone


ROOT = Path(__file__).resolve().parents[1]
REFERENCE = Path('/data/vocabular/qwen-merge-distill-instruct')
OUTPUT = REFERENCE / 'diagnostics/lr-pilots'
PHASES = [('fresh', 2000), ('continuation', 1000)]
RATES = [('1e-4', 1e-4, '#D86B2D'), ('3e-5', 3e-5, '#2F8FD0'), ('1e-5', 1e-5, '#549E77')]
TOTAL = sum(steps for _, steps in PHASES) * len(RATES)


def initialize(generator, optimizer, saved, learning_rate):
    """Preserve weights and all existing Adam moments/steps; change only LR."""
    generator.load_state_dict(saved['generator'])
    if 'optimizer' in saved:
        # Adam leaves its step scalars on CPU; load_state_dict can otherwise
        # alias them back into saved and silently advance the next branch.
        optimizer.load_state_dict(copy.deepcopy(saved['optimizer']))
    for group in optimizer.param_groups:
        group['lr'] = learning_rate
    if saved.get('torch_rng') is not None:
        torch.set_rng_state(saved['torch_rng'])
    if saved.get('cuda_rng') and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(saved['cuda_rng'])


def optimizer_steps(optimizer):
    values = [int(state['step']) for state in optimizer.state.values() if 'step' in state]
    return [min(values), max(values)] if values else [0, 0]


def refresh(output):
    events = [json.loads(line) for line in (output/'metrics.jsonl').read_text().splitlines()] if (output/'metrics.jsonl').exists() else []
    protocol = ('Same initial weights/Adam within each phase; same original batch order. Only LR differs between arms. '
                'Fixed 1,024 TRAINING snippets; not a held-out benchmark. Norms cover all100k added rows. '
                'Continuation repeats the first1,000 original batches after the completed78,293-update run.')
    metrics = []
    tables = []
    original = json.loads((REFERENCE/'diagnostics/final-fit/results.json').read_text())['fixed_training_panel']
    for phase, budget in PHASES:
        for field, label in [('mse_all', 'Fixed-panel MSE'), ('norm_mean', 'Mean embedding norm'), ('kl_endpoint', 'Phrase-end KL')]:
            series = []
            for key, _, color in RATES:
                points = [r for r in events if r['phase']==phase and r['lr_key']==key and r['kind']=='evaluation']
                series.append(dict(name='LR '+key, color=color, points=[[r['step'],r[field]] for r in points]))
            if field=='mse_all':
                series.append(dict(name='Finished independent rows (pre-CPT)', color='#777777', dash='5 4', baseline=True,
                                   points=[[0,original['independent']['mse_all']],[budget,original['independent']['mse_all']]]))
            metrics.append(dict(id=phase+'-'+field, label=phase.capitalize()+' · '+label,
                title=phase.capitalize()+' LR comparison · '+label, precision=6,
                protocol=protocol, series=series))
        rows=[]
        for key, _, _ in RATES:
            arm=output/phase/key
            end=json.loads((arm/'status.json').read_text()) if (arm/'status.json').exists() else {}
            points=[r for r in events if r['phase']==phase and r['lr_key']==key and r['kind']=='evaluation']
            last=points[-1] if points else None
            rows.append(dict(label=key,cells=[end.get('stage','waiting'),f"{end.get('completed',0):,}/{budget:,}",
                *([f"{last[x]:.6f}" for x in ['mse_all','mse_endpoint','kl_endpoint','norm_mean']] if last else ['—']*4)]))
        tables.append(dict(title=phase.capitalize()+' · latest fixed-panel measurements',
             columns=['Constant LR','State','Pilot updates','All MSE ↓','Phrase-end MSE ↓','Phrase-end KL ↓','Mean norm'],
             rows=rows,note=protocol+' Original finished-generator fixed-panel MSE:0.172717; independent rows:0.114263.'))
    write_json(output/'chart.json',dict(title='Shared-generator learning-rate pilots',x_label='Pilot optimizer update',protocol=protocol,metrics=metrics))
    write_json(output/'summary.json',dict(heading='Shared-generator LR tests',progress_link=False,
        peak='Only the generator trains. Fresh:2,000 updates/arm; continuation:1,000 updates/arm with original Adam state. No automatic full run.',tables=tables))


def event(output, record):
    with (output/'metrics.jsonl').open('a') as stream:
        stream.write(json.dumps(record,allow_nan=False)+'\n')
    refresh(output)


@torch.inference_mode()
def measure(generator, catalog, model, native_ids, panel, batches):
    rows=generated_table(generator,catalog,model.get_input_embeddings(),native_ids)
    return measure_rows(rows,model,native_ids,panel,batches)


@torch.inference_mode()
def measure_rows(rows,model,native_ids,panel,batches):
    """Score any materialized added table with the exact LR-panel protocol."""
    norms=rows.float().norm(dim=-1)
    result=dict(norm_mean=float(norms.mean()),norm_median=float(norms.median()),norm_p95=float(norms.quantile(.95)),
                norm_max=float(norms.max()),norm_rows=len(norms))
    rows=rows.to('cuda')
    mapping={token:i for i,token in enumerate(native_ids)}
    mse_sum=positions=endpoint_sum=endpoints=following_sum=following_count=kl_sum=agree=0
    for indices in batches:
        samples=[panel[i] for i in indices]
        teacher,student=_hidden_pair(model.model.language_model,model.get_input_embeddings(),rows,samples,mapping)
        error=(student-teacher).square().mean(-1)
        mse_sum+=float(error.double().sum());positions+=error.numel()
        endpoint_sum+=float(error[:,0].double().sum());endpoints+=len(samples)
        following_sum+=float(error[:,1:].double().sum());following_count+=error[:,1:].numel()
        tz=model.lm_head(teacher[:,0].to(model.lm_head.weight.dtype)).float()
        sz=model.lm_head(student[:,0].to(model.lm_head.weight.dtype)).float()
        tl,sl=tz.log_softmax(-1),sz.log_softmax(-1)
        kl_sum+=float((tl.exp()*(tl-sl)).sum(-1).double().sum())
        agree+=int((tz.argmax(-1)==sz.argmax(-1)).sum())
    result.update(mse_all=mse_sum/positions,mse_endpoint=endpoint_sum/endpoints,
                  mse_following=following_sum/following_count,kl_endpoint=kl_sum/endpoints,
                  teacher_top1_endpoint=agree/endpoints,examples=endpoints,matched_positions=positions)
    return result


def run(output=OUTPUT):
    output.mkdir(parents=True,exist_ok=True)
    if not (output/'brief.md').is_file():
        raise ValueError('save the experiment brief before launching')
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32=False
    original=json.loads((REFERENCE/'config.json').read_text())
    for relative, expected in original['sources'].items():
        if digest(ROOT/relative)!=expected:
            raise ValueError('original source changed: '+relative)
    root=ROOT/'results/qwen_olmo_superbpe_10gb'
    source=root/'distill-100k/data'
    print('Verifying original data and loading exact ordered batches',flush=True)
    if digest(source/'data.json')!=original['data_sha256'] or digest(source/'snippets.jsonl')!=original['snippets_sha256']:
        raise ValueError('cached training data differs')
    meta=json.loads((source/'data.json').read_text())
    examples=_examples(source/'snippets.jsonl')
    batches=_batches(examples,32)
    order=hashlib.sha256()
    for batch in batches:
        order.update(struct.pack('<I',len(batch)))
        order.update(struct.pack('<'+'I'*len(batch),*batch))
    if order.hexdigest()!=original['ordered_batches_sha256']:
        raise ValueError('original training batch order differs')
    catalog=ExpansionCatalog.from_tokenizer(root/'tokenizer.json',root/'model/tokenizer.model')
    selection=json.loads((REFERENCE/'diagnostics/final-fit/selection.json').read_text())
    panel=[examples[i] for i in selection['record_indices']]
    panel_batches=_batches(panel,32)
    settings=dict(reference_config_sha256=digest(REFERENCE/'config.json'),
        initial_generator_sha256=digest(REFERENCE/'model/initial_generator.pt'),
        final_checkpoint_sha256=digest(REFERENCE/'model/checkpoint.pt'),
        selection_sha256=digest(REFERENCE/'diagnostics/final-fit/selection.json'),
        phases=PHASES,rates=[(k,r) for k,r,_ in RATES],
        optimizer=dict(name='AdamW',betas=[.9,.999],eps=1e-8,weight_decay=0.,schedule='constant',gradient_clipping=None),
        original_config=original,sources={str(p.relative_to(ROOT)):digest(p) for p in [Path(__file__),ROOT/'scripts/train_qwen_merge_lr.py']},
        software=dict(torch=torch.__version__,gpu=torch.cuda.get_device_name(0)),
        panel_overlap_with_pilot_batches={phase:len(set(selection['record_indices'])&{i for b in batches[:n] for i in b}) for phase,n in PHASES})
    settings=json.loads(json.dumps(settings))
    if (output/'config.json').exists() and json.loads((output/'config.json').read_text())!=settings:
        raise ValueError('existing pilot configuration differs')
    write_json(output/'config.json',settings)
    identity=digest(output/'config.json')
    model=_load_backbone(original['backbone_path'],None)
    reference_loss=json.loads((REFERENCE/'training.jsonl').read_text().splitlines()[0])['recent_mse']
    global_done=0
    started=time.perf_counter()
    for phase,budget in PHASES:
        initial_path=REFERENCE/'model'/('initial_generator.pt' if phase=='fresh' else 'checkpoint.pt')
        original_saved=torch.load(initial_path,map_location='cpu',weights_only=True)
        if original_saved['config_sha256']!=digest(REFERENCE/'config.json'):
            raise ValueError('starting checkpoint does not match original config')
        for key,rate,_ in RATES:
            arm=output/phase/key;arm.mkdir(parents=True,exist_ok=True)
            if (arm/'results.json').exists():
                if json.loads((arm/'results.json').read_text())['config_sha256']!=identity:
                    raise ValueError('completed arm configuration differs')
                global_done+=budget
                continue
            torch.manual_seed(42)
            generator=MergeGenerator(MergeConfig(**original['architecture'])).to('cuda')
            optimizer=torch.optim.AdamW(generator.parameters(),lr=1e-4,weight_decay=0.)
            initialize(generator,optimizer,original_saved,rate)
            arm_identity=hashlib.sha256((identity+':'+phase+':'+key).encode()).hexdigest()
            local=0;counts=dict(snippets=0,original_snippet_tokens=0,matched_hidden_positions=0);seconds=0.
            path=arm/'checkpoint.pt'
            if path.exists():
                saved=restore(path,generator,optimizer,arm_identity)
                local,counts,seconds=saved['step'],saved['counts'],saved['train_seconds']
                if any(group['lr']!=rate for group in optimizer.param_groups):
                    raise ValueError('resumed optimizer learning rate differs')
            print(f'{phase} LR{key}: restored Adam step range {optimizer_steps(optimizer)}; local update {local}/{budget}',flush=True)
            if phase=='fresh' and key=='1e-4' and local==0:
                preflight(generator,catalog,model,[examples[i] for i in batches[0]],output)
            def status(stage,step):
                stamp=dict(stage=stage,completed=step,total=budget,at_utc=datetime.now(timezone.utc).isoformat())
                write_json(arm/'status.json',stamp)
                write_json(output/'status.json',dict(stamp,stage='running' if stage=='complete' else stage,completed=global_done+step,total=TOTAL,
                    current_phase=phase,current_lr=key,elapsed_seconds=time.perf_counter()-started,
                    workers=[dict(profile='Eagle3',task=f'{phase} LR{key}: {step:,}/{budget:,} updates')]))
            status('scoring',local)
            baseline=output/(phase+'-baseline.json')
            if not baseline.exists():
                write_json(baseline,measure(generator,catalog,model,meta['selected_native_ids'],panel,panel_batches))
            if not (arm/'baseline-recorded.json').exists():
                event(output,dict(kind='evaluation',phase=phase,lr_key=key,step=0,**json.loads(baseline.read_text())))
                write_json(arm/'baseline-recorded.json',dict(recorded=True))
            score=None
            if local and local%500==0 and not any(
                r.get('kind')=='evaluation' and r.get('phase')==phase and r.get('lr_key')==key and r.get('step')==local
                for r in [json.loads(s) for s in (output/'metrics.jsonl').read_text().splitlines()]):
                score=measure(generator,catalog,model,meta['selected_native_ids'],panel,panel_batches)
                event(output,dict(kind='evaluation',phase=phase,lr_key=key,step=local,**score))
            generator.train()
            numerator=elements=0
            for index in range(local,budget):
                status('running',index)
                samples=[examples[i] for i in batches[index]]
                torch.cuda.synchronize();began=time.perf_counter()
                optimizer.zero_grad(set_to_none=True)
                teacher,student=hidden_pair(generator,catalog,model.model.language_model,model.get_input_embeddings(),samples)
                loss=F.mse_loss(student,teacher)
                if not torch.isfinite(loss):
                    raise ValueError('nonfinite pilot loss')
                if phase=='fresh' and key=='1e-4' and index==0:
                    observed=float(loss.detach());error=abs(observed-reference_loss)
                    write_json(output/'reference-control-check.json',dict(observed=observed,reference=reference_loss,absolute_error=error))
                    if error>1e-5:
                        raise ValueError('fresh control first loss differs from original run')
                loss.backward();optimizer.step();torch.cuda.synchronize()
                seconds+=time.perf_counter()-began
                counts['snippets']+=len(samples)
                counts['original_snippet_tokens']+=sum(len(s['teacher']) for s in samples)
                counts['matched_hidden_positions']+=student.shape[0]*student.shape[1]
                numerator+=float(loss.detach())*student.numel();elements+=student.numel()
                step=index+1
                if step%100==0:
                    event(output,dict(kind='training',phase=phase,lr_key=key,step=step,recent_mse=numerator/elements,train_seconds=seconds))
                    print(f'{phase} LR{key} update {step}/{budget}: recent MSE {numerator/elements:.6f}; training {seconds:.1f}s',flush=True)
                    numerator=elements=0
                if step%500==0:
                    checkpoint(path,generator,optimizer,step,arm_identity,counts,seconds)
                    status('scoring',step)
                    score=measure(generator,catalog,model,meta['selected_native_ids'],panel,panel_batches)
                    event(output,dict(kind='evaluation',phase=phase,lr_key=key,step=step,**score))
                    print(f'{phase} LR{key} FIXED update{step}: MSE {score["mse_all"]:.6f}, norm {score["norm_mean"]:.4f}, KL {score["kl_endpoint"]:.6f}',flush=True)
            if any(p.requires_grad or p.grad is not None for p in model.parameters()):
                raise ValueError('frozen Qwen acquired trainable weights or gradients')
            if score is None:
                score=measure(generator,catalog,model,meta['selected_native_ids'],panel,panel_batches)
            result=dict(phase=phase,learning_rate=rate,updates=budget,counts=counts,train_seconds=seconds,
                        optimizer_step_range=optimizer_steps(optimizer),score=score,config_sha256=identity)
            write_json(arm/'results.json',result)
            status('complete',budget);refresh(output)
            global_done+=budget
            del optimizer,generator
            torch.cuda.empty_cache()
        del original_saved
    write_json(output/'status.json',dict(stage='complete',completed=TOTAL,total=TOTAL,
        elapsed_seconds=time.perf_counter()-started,at_utc=datetime.now(timezone.utc).isoformat()))
    refresh(output)
    with (output/'brief.md').open('a') as stream:
        stream.write(f'\nCompleted all six arms: {TOTAL:,} optimizer updates total. Exact per-arm counts/checkpoints and fixed-panel metrics are in fresh/*/results.json and continuation/*/results.json; no further run launched.\n')
