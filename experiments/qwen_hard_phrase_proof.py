"""Two independent direct-vector TD proofs and conditional generator fitting.

Stage A reuses the original direct-row hidden alignment; only a2048-value
vector trains. Stage B uses embedding regression and starts only after both
vectors achieve the approved sustained-copy condition. Copy losses never
enter either optimizer.
"""

from datetime import datetime, timedelta, timezone
from importlib.metadata import PackageNotFoundError, version
import importlib.util
import json
import math
from pathlib import Path
import shutil
import time

import numpy as np
import torch
from torch.nn import functional as F

from experiments.qwen_instruct_eval import generate
from experiments.qwen_merge_distill import cpu_tree, digest, save_torch, write_json
from experiments.qwen_merge_generator import ExpansionCatalog, MergeConfig, MergeGenerator
from experiments.qwen_perplexity import response_prediction, score_jobs
from experiments.qwen_phrase_panel_td import checked_json
from experiments.qwen_projection_lr import optimizer_for
from experiments.qwen_random_context_td import BASE, samples
from experiments.qwen_single_phrase_td import append, control_scores, copy_sample
from experiments.qwen_token_distill import _hidden_pair, _load_backbone, extended_input_weight


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = Path('/data/vocabular/qwen-hard-phrase-proof')
FULL = Path('/data/vocabular/qwen-merge-distill-2048')
RANDOM = Path('/data/vocabular/qwen-random-context-td')
PEAK, FLOOR, CAP = 1e-4, 1e-6, 10000


def vector_lr(update):
    if not 1 <= update <= CAP:raise ValueError('update outside vector budget')
    return FLOOR+(PEAK-FLOOR)*.5*(1+math.cos(math.pi*(update-1)/(CAP-1)))


def advance_streak(start, step, correct):
    start = (step if start is None else start) if correct else None
    return start, start is not None and step-start >= 1000


def vector_counts(phrase, step):
    return dict(updates=step, snippet_presentations=20*step,
                original_snippet_token_occurrences=20*step*(48+phrase['original_pieces']), matched_hidden_positions=500*step)


def expired(output):
    deadline = datetime.fromisoformat(json.loads((output/'started.json').read_text())['deadline_utc'])
    return datetime.now(timezone.utc) >= deadline


def status(output, stage, label, step=0, total=10000, **extra):
    now = datetime.now(timezone.utc)
    started = json.loads((output/'started.json').read_text())
    done = sum((output/'vectors'/str(i)/'results.json').exists() for i in [346183,332729])
    done += int((output/'generator/results.json').exists())
    write_json(output/'status.json', dict(stage=stage, completed=done, total=3, active=label,
        active_step=step, active_total=total, at_utc=now.isoformat(),
        elapsed_seconds=(now-datetime.fromisoformat(started['at_utc'])).total_seconds(),
        eta_seconds=max(0,(datetime.fromisoformat(started['deadline_utc'])-now).total_seconds()),
        workers=[] if stage=='complete' else [dict(profile='Eagle3',task=f'{label}: {step:,}/{total:,}')], **extra))


def hidden(model, row, phrase, batch):
    return _hidden_pair(model.model.language_model, model.get_input_embeddings(), row, batch, {phrase['native_id']:0})


@torch.no_grad()
def copy_score(model, tokenizer, table, phrase, row, target_ids):
    table[phrase['input_id']] = row[0].to(table.dtype)
    job = response_prediction(phrase['mixed'], target_ids)
    nll = score_jobs(model, table, [job], 16384, 128)
    [(text,capped)] = generate(model,tokenizer,table,[phrase['mixed']],64,42,greedy=True,thinking=False)
    return dict(response=text,capped=capped,correct=text.strip()==phrase['phrase'].strip(),
                strict_correct=text==phrase['phrase'],copy_sequence_nll=nll,
                copy_mean_token_nll=nll/len(target_ids),copy_probability=math.exp(-nll),embedding_norm=float(row.norm()))


@torch.no_grad()
def measure(model, table, row, case, step):
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        values = dict(step=step)
        for name,panel in [('natural',case['phrase']['train_snippets']),('natural_monitor',case['phrase']['monitor_snippets']),
                           ('random_pool',case['pool']),('random_monitor',case['monitor']),('copy_hidden',[case['copy_context']])]:
            target,student = hidden(model,row,case['phrase'],panel)
            values[name+'_mse'] = float(F.mse_loss(student,target))
            values[name+'_endpoint_mse'] = float(F.mse_loss(student[:,0],target[:,0]))
            values[name+'_following_mse'] = float(F.mse_loss(student[:,1:],target[:,1:]))
        values.update(copy_score(model,case['tokenizer'],table,case['phrase'],row,case['target_ids']))
        if not all(math.isfinite(v) for v in values.values() if isinstance(v,float)):
            raise ValueError('nonfinite vector measurement')
        return values


def prepare(output):
    if not (output/'brief.before.md').exists() or not json.loads((output/'approval.json').read_text())['approved']:
        raise ValueError('approved immutable brief required')
    if importlib.util.find_spec('fla') is not None:raise ValueError('native TD environment must not stage FLA')
    plan = json.loads((output/'proposal.json').read_text())
    reference = json.loads((RANDOM/'config.json').read_text())
    original = json.loads((FULL/'config.json').read_text())['reference']
    for path,expected in reference['sources'].items():
        if digest(Path(path)) != expected:raise ValueError('reference source changed: '+path)
    for name,expected in reference['reference']['software'].items():
        try:actual=version(name)
        except PackageNotFoundError:actual=None
        if actual!=expected:raise ValueError('reference software changed: '+name)
    for name,expected in original['backbone_sha256'].items():
        if digest(Path(original['backbone_path'])/name)!=expected:raise ValueError('frozen Qwen changed')
    source = ROOT/'results/qwen_olmo_superbpe_10gb'
    for path,expected in [(source/'tokenizer.json',original['tokenizer_sha256']),
                           (source/'model/tokenizer.model',original['supermerges_sha256']),
                           (source/'distill-100k/data/snippets.jsonl',original['snippets_sha256'])]:
        if digest(path)!=expected:raise ValueError('reference tokenizer/corpus changed')
    if digest(FULL/'model/checkpoint.pt')!=reference['initial_checkpoint_sha256']:
        raise ValueError('original generator checkpoint changed')
    for ref in plan['reference_results']:
        if digest(Path(ref['reference_result']))!=ref['reference_result_sha256']:raise ValueError('hard-target reference changed')
    catalog = ExpansionCatalog.from_tokenizer(source/'tokenizer.json',source/'model/tokenizer.model')
    contexts=np.random.Generator(np.random.PCG64(42)).integers(0,BASE,(200000,48),dtype=np.uint32)
    previous=np.load(RANDOM/'train_contexts.npy',allow_pickle=False)
    monitor=np.load(RANDOM/'monitor_contexts.npy',allow_pickle=False)
    if not np.array_equal(contexts[:20000],previous):raise ValueError('extended random stream changed its original prefix')
    keys={r.tobytes() for r in contexts}
    if len(keys)!=200000 or any(r.tobytes() in keys for r in monitor):raise ValueError('context duplicate or monitor overlap')
    del keys
    path=output/'train_contexts.npy'
    if path.exists():
        if not np.array_equal(np.load(path,allow_pickle=False),contexts):raise ValueError('saved context stream changed')
    else:
        with (output/'train_contexts.part').open('wb') as stream:np.save(stream,contexts,allow_pickle=False)
        (output/'train_contexts.part').replace(path)
    copies={s['input_id']:s for s in json.loads(Path('/data/vocabular/qwen-phrase-kd-baselines/plan.json').read_text())['reference']['samples']}
    controls=[copies[c['input_id']] for c in json.loads((RANDOM/'proposal.json').read_text())['monitoring']['controls']]
    paths=[Path(__file__),ROOT/'scripts/train_qwen_hard_phrases.py',*map(Path,reference['sources'])]
    settings=dict(proposal_sha256=digest(output/'proposal.json'),brief_sha256=digest(output/'brief.before.md'),
        architecture=reference['architecture'],initial_checkpoint_sha256=reference['initial_checkpoint_sha256'],
        context_sha256=digest(path),original_prefix_preserved=True,numpy_version=np.__version__,
        sources={str(p):digest(p) for p in paths})
    checked_json(output/'config.json',settings)
    snapshots=output/'source';snapshots.mkdir(exist_ok=True)
    for p in set(paths):shutil.copyfile(p,snapshots/(digest(p)[:12]+'-'+p.name))
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(original['backbone_path'],local_files_only=True)
    model=_load_backbone(original['backbone_path'],None)
    generator=MergeGenerator(MergeConfig(**settings['architecture'])).to('cuda')
    saved=torch.load(FULL/'model/checkpoint.pt',map_location='cpu',weights_only=True)
    if saved['step']!=78293 or saved['config_sha256']!=digest(FULL/'config.json'):raise ValueError('native initialization mismatch')
    generator.load_state_dict(saved['generator']);del saved
    generator.eval().requires_grad_(False)
    base_table=extended_input_weight(model.get_input_embeddings().weight,FULL/'model')
    cases=[]
    for phrase in plan['targets']:
        for sample in phrase['train_snippets']+phrase['monitor_snippets']:catalog.validate(sample)
        target=tokenizer.encode(phrase['phrase'].strip(),add_special_tokens=False)+[tokenizer.eos_token_id]
        if tokenizer.decode(target[:-1],clean_up_tokenization_spaces=False)!=phrase['phrase'].strip():raise ValueError('copy answer round-trip mismatch')
        directory=output/'vectors'/str(phrase['input_id']);directory.mkdir(parents=True,exist_ok=True)
        config=dict(run_config_sha256=digest(output/'config.json'),phrase=phrase,stage='direct-vector',target_ids=target,
                    optimizer=plan['stage_a']['optimizer'],max_updates=10000)
        checked_json(directory/'config.json',config)
        with torch.no_grad():initial=catalog.generate(generator,model.get_input_embeddings(),[phrase['native_id']]).detach().clone()
        cases.append(dict(phrase=phrase,directory=directory,identity=digest(directory/'config.json'),tokenizer=tokenizer,
            target_ids=target,initial=initial,pool=samples(phrase,contexts,range(20)),monitor=samples(phrase,monitor,range(5)),
            copy_context=copy_sample(phrase,phrase['native_id'])))
    return plan,settings,contexts,model,generator,catalog,base_table,cases,controls


def preflight_all(output,model,generator,base_table,cases):
    if (output/'preflight.json').exists():
        saved=json.loads((output/'preflight.json').read_text())
        if saved['config_sha256']!=digest(output/'config.json'):raise ValueError('native preflight identity changed')
        return
    reports=[]
    for case in cases:
        row=torch.nn.Parameter(case['initial'].clone())
        table=base_table.clone()
        initial=measure(model,table,row,case,0)
        repeat=measure(model,table,row,case,0)
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            [(stock,cap)]=generate(model,case['tokenizer'],model.get_input_embeddings().weight,[case['phrase']['stock']],64,42,greedy=True,thinking=False)
        if initial['correct'] or repeat['response']!=initial['response'] or cap or stock.strip()!=case['phrase']['phrase'].strip():
            raise ValueError('native initial eligibility or within-backend replay mismatch')
        target,student=hidden(model,row,case['phrase'],case['pool'])
        loss=F.mse_loss(student,target);loss.backward()
        if not torch.isfinite(loss) or row.grad is None or not torch.isfinite(row.grad).all() or not row.grad.count_nonzero():
            raise ValueError('direct-vector gradient check failed')
        if any(p.requires_grad or p.grad is not None for p in model.parameters()) or any(p.requires_grad or p.grad is not None for p in generator.parameters()):
            raise ValueError('frozen model/generator gradient check failed')
        identity=dict(token_id=0,teacher=[11,12,13,14],left=1,span=1,right=2)
        a,b=_hidden_pair(model.model.language_model,model.get_input_embeddings(),model.get_input_embeddings().weight[12:13].detach().float(),[identity],{0:0})
        identity_mse=float(F.mse_loss(a,b))
        if identity_mse>1e-8:raise ValueError('identical-input hidden-state check failed')
        torch.testing.assert_close(table[case['phrase']['input_id']],row[0].to(table.dtype),rtol=0,atol=0)
        write_json(case['directory']/'native-baseline.json',initial)
        reports.append(dict(input_id=case['phrase']['input_id'],passed=True,stock_response=stock,initial_response=initial['response'],
                            gradient_norm=float(row.grad.norm()),identity_mse=identity_mse,only2048_values_train=True))
        row.grad=None
    write_json(output/'preflight.json',dict(passed=True,config_sha256=digest(output/'config.json'),targets=reports))


def optimizer_steps(optimizer):
    return sorted({int(s['step']) for s in optimizer.state.values()})


def check_checkpoint_owner(saved, wanted, output):
    """A different stage may be overwritten only after it has a final receipt."""
    previous=saved['stage']
    if previous==wanted:return
    path=(output/'generator' if previous=='generator' else output/'vectors'/previous.removeprefix('vector-'))/'results.json'
    if not path.exists():raise ValueError('unfinished checkpoint belongs to '+previous)


def generator_eligible(results):
    return len(results)==2 and all(r['confirmed'] for r in results)


def restore_vector(path,case,row,optimizer):
    saved=torch.load(path,map_location='cpu',weights_only=True)
    if saved['stage']!='vector-'+str(case['phrase']['input_id']) or saved['config_sha256']!=case['identity']:
        raise ValueError('vector checkpoint identity mismatch')
    row.data.copy_(saved['row'].to(row.device));optimizer.load_state_dict(saved['optimizer'])
    torch.set_rng_state(saved['torch_rng']);torch.cuda.set_rng_state_all(saved['cuda_rng'])
    if optimizer_steps(optimizer)!=[saved['step']] or len(saved['trajectory'])!=saved['step']+1:
        raise ValueError('vector Adam counter or trajectory mismatch')
    return saved


def vector_stage(output,model,generator,base_table,contexts,case,plan,catalog,controls):
    directory,phrase=case['directory'],case['phrase']
    if (directory/'results.json').exists():
        result=json.loads((directory/'results.json').read_text())
        if result['config_sha256']!=case['identity'] or digest(directory/'solution.pt')!=result['solution_sha256']:
            raise ValueError('completed vector proof changed')
        return result
    row=torch.nn.Parameter(case['initial'].clone())
    optimizer=torch.optim.AdamW([row],lr=PEAK,betas=(.9,.999),eps=1e-8,weight_decay=0.)
    if sum(p.numel() for g in optimizer.param_groups for p in g['params'])!=2048:raise ValueError('vector optimizer trains more than2048 values')
    table=base_table.clone();records=[];trajectory=[];step=0;seconds=0.;streak=None;confirmed=False
    active=output/'active_checkpoint.pt'
    if active.exists():
        header=torch.load(active,map_location='cpu',weights_only=True)
        check_checkpoint_owner(header,'vector-'+str(phrase['input_id']),output)
        own=header['stage']=='vector-'+str(phrase['input_id']);del header
        if own:
            saved=restore_vector(active,case,row,optimizer)
            step,seconds,streak=saved['step'],saved['train_seconds'],saved['streak_start']
            records=saved['records'];trajectory=list(saved['trajectory'].unbind(0));del saved
            if (directory/'metrics.jsonl').exists():shutil.copyfile(directory/'metrics.jsonl',directory/'metrics.before-resume.jsonl')
            (directory/'metrics.jsonl').write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in records))
    if not trajectory:
        if (directory/'metrics.jsonl').exists():raise ValueError('unsaved partial vector run; stop for review')
        initial=measure(model,table,row,case,0)
        if initial['response']!=json.loads((directory/'native-baseline.json').read_text())['response']:raise ValueError('native replay changed')
        append(directory,records,dict(kind='evaluation',**initial))
        trajectory.append(row[0].detach().cpu().clone())
    common=dict(catalog=catalog,controls=controls,tokenizer=case['tokenizer'])
    if not (directory/'controls-step0.json').exists():
        with torch.no_grad(),torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            write_json(directory/'controls-step0.json',control_scores(generator,model,table,common))
    write_json(directory/'trainable.json',dict(stage='A',trainable_values=2048,generator_frozen=True,Qwen_frozen=True,new_Adam=True))

    def save():
        save_torch(active,dict(stage='vector-'+str(phrase['input_id']),config_sha256=case['identity'],step=step,row=row.detach().cpu(),
            optimizer=cpu_tree(optimizer.state_dict()),records=records,trajectory=torch.stack(trajectory),streak_start=streak,
            train_seconds=seconds,torch_rng=torch.get_rng_state(),cuda_rng=[s.cpu() for s in torch.cuda.get_rng_state_all()]))

    status(output,'running','Stage A · '+phrase['phrase'],step)
    reason='update cap reached'
    for update in range(step+1,10001):
        if expired(output):reason='wall budget reached';save();break
        optimizer.param_groups[0]['lr']=vector_lr(update)
        batch=samples(phrase,contexts,range(20*(update-1),20*update))
        optimizer.zero_grad(set_to_none=True);torch.cuda.synchronize();began=time.perf_counter()
        target,student=hidden(model,row,phrase,batch)
        loss=F.mse_loss(student,target)
        if not torch.isfinite(loss):raise ValueError('nonfinite vector TD loss')
        loss.backward()
        if row.grad is None or not torch.isfinite(row.grad).all():raise ValueError('nonfinite vector gradient')
        optimizer.step();torch.cuda.synchronize();seconds+=time.perf_counter()-began;step=update
        trajectory.append(row[0].detach().cpu().clone())
        append(directory,records,dict(kind='training',step=step,train_mse=float(loss.detach()),learning_rate=optimizer.param_groups[0]['lr'],
            train_seconds=seconds,endpoint_mse=float(F.mse_loss(student[:,0],target[:,0]).detach()),following_mse=float(F.mse_loss(student[:,1:],target[:,1:]).detach())))
        if step in plan['monitoring']['steps']:
            values=measure(model,table,row,case,step)
            streak,confirmed=advance_streak(streak,step,values['correct'])
            append(directory,records,dict(kind='evaluation',streak_start=streak,confirmed=confirmed,**values))
            write_json(directory/'status.json',dict(stage='running',completed=step,total=10000,latest=values,confirmed=confirmed,streak_start=streak))
            status(output,'running','Stage A · '+phrase['phrase'],step,latest=values)
            print(f'Vector {phrase["input_id"]} step{step}: monitorMSE{values["random_monitor_mse"]:.6f}; copy{values["response"]!r}; streak{streak}; confirmed{confirmed}',flush=True)
            if confirmed:reason='sustained exact copy confirmed';save();break
        if step%250==0:save()
    save()
    if any(p.requires_grad or p.grad is not None for p in model.parameters()) or any(p.requires_grad or p.grad is not None for p in generator.parameters()):
        raise ValueError('frozen model or generator changed gradient eligibility')
    latest=next(r for r in reversed(records) if r['kind']=='evaluation')
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        final_copy=copy_score(model,case['tokenizer'],table,phrase,row,case['target_ids'])
        baked_table=base_table.clone();baked_table[phrase['input_id']]=row[0].detach().to('cpu',torch.bfloat16).to('cuda')
        [(baked_text,_)] = generate(model,case['tokenizer'],baked_table,[phrase['mixed']],64,42,greedy=True,thinking=False)
    if baked_text!=final_copy['response']:raise ValueError('saved BF16 vector changed greedy output')
    if confirmed and not final_copy['correct']:raise ValueError('confirmed copy failed final bake check')
    with torch.no_grad(),torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        write_json(directory/'controls-final.json',control_scores(generator,model,table,common))
    save_torch(directory/'solution.pt',dict(row_fp32=row.detach().cpu(),row_bf16=row.detach().to('cpu',torch.bfloat16),
               input_id=phrase['input_id'],config_sha256=case['identity']))
    save_torch(directory/'trajectory.pt',dict(steps=list(range(step+1)),vectors=torch.stack(trajectory),config_sha256=case['identity']))
    result=dict(input_id=phrase['input_id'],phrase=phrase['phrase'],stage='A',updates=step,confirmed=confirmed,stop_reason=reason,
        counts=vector_counts(phrase,step),streak_start=streak,final=final_copy,latest_fixed_panels=latest,
        train_seconds=seconds,optimizer_steps=optimizer_steps(optimizer),config_sha256=case['identity'],
        solution_sha256=digest(directory/'solution.pt'),trajectory_sha256=digest(directory/'trajectory.pt'))
    write_json(directory/'results.json',result)
    write_json(directory/'status.json',dict(stage='complete',completed=step,total=10000,confirmed=confirmed,stop_reason=reason,latest=latest))
    with (output/'brief.md').open('a') as stream:stream.write(f'\nStageA {phrase["phrase"]!r}: {step}updates,confirmed={confirmed},reason={reason},final={final_copy["response"]!r}. {directory}.\n')
    return result


def generator_stage(output,model,generator,catalog,base_table,cases,controls):
    directory=output/'generator';directory.mkdir(exist_ok=True)
    if (directory/'results.json').exists():return json.loads((directory/'results.json').read_text())
    targets=torch.cat([torch.load(c['directory']/'solution.pt',map_location='cpu',weights_only=True)['row_fp32'] for c in cases]).to('cuda').detach()
    generator.requires_grad_(True).train()
    optimizer=optimizer_for(generator,3e-7)
    if optimizer.state:raise ValueError('generator regression requires fresh Adam moments')
    config=dict(run_config_sha256=digest(output/'config.json'),stage='B',objective='two solved FP32 vectors mean squared error',
                fresh_Adam=True,target_sha256=[digest(c['directory']/'solution.pt') for c in cases])
    checked_json(directory/'config.json',config);identity=digest(directory/'config.json')
    native=[c['phrase']['native_id'] for c in cases]
    common=dict(catalog=catalog,controls=controls,tokenizer=cases[0]['tokenizer'])
    table=base_table.clone();records=[];step=0;active=output/'active_checkpoint.pt'
    if active.exists():
        saved=torch.load(active,map_location='cpu',weights_only=True)
        check_checkpoint_owner(saved,'generator',output)
        if saved['stage']=='generator':
            if saved['config_sha256']!=identity:raise ValueError('generator-fit native identity changed')
            generator.load_state_dict(saved['generator']);optimizer.load_state_dict(saved['optimizer']);step=saved['step'];records=saved['records']
            torch.set_rng_state(saved['torch_rng']);torch.cuda.set_rng_state_all(saved['cuda_rng'])
            if set(optimizer_steps(optimizer))!={step}:raise ValueError('generator-fit Adam counters differ')
            (directory/'metrics.jsonl').write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in records))
        del saved
    def probe():
        with torch.no_grad(),torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            rows=catalog.generate(generator,model.get_input_embeddings(),native)
            values=dict(step=step,embedding_mse=float(F.mse_loss(rows,targets)),phrases=[])
            for i,case in enumerate(cases):values['phrases'].append(dict(input_id=case['phrase']['input_id'],**copy_score(model,case['tokenizer'],table,case['phrase'],rows[i:i+1],case['target_ids'])))
            return values
    if not records:
        if (directory/'metrics.jsonl').exists():raise ValueError('unsaved partial generator fit exists')
        with torch.no_grad(),torch.random.fork_rng(devices=[torch.cuda.current_device()]):write_json(directory/'controls-step0.json',control_scores(generator,model,table,common))
        append(directory,records,dict(kind='evaluation',**probe()))
    def save():
        save_torch(active,dict(stage='generator',config_sha256=identity,step=step,generator=cpu_tree(generator.state_dict()),optimizer=cpu_tree(optimizer.state_dict()),
                   records=records,torch_rng=torch.get_rng_state(),cuda_rng=[s.cpu() for s in torch.cuda.get_rng_state_all()]))
    reason='5000-update fit completed'
    for update in range(step+1,5001):
        if expired(output):reason='wall budget reached';save();break
        optimizer.zero_grad(set_to_none=True)
        rows=catalog.generate(generator,model.get_input_embeddings(),native)
        loss=F.mse_loss(rows,targets)
        if not torch.isfinite(loss):raise ValueError('nonfinite generator embedding loss')
        loss.backward();optimizer.step();step=update
        append(directory,records,dict(kind='training',step=step,embedding_mse=float(loss.detach())))
        if step%100==0:
            values=probe();append(directory,records,dict(kind='evaluation',**values))
            write_json(directory/'status.json',dict(stage='running',completed=step,total=5000,latest=values))
            status(output,'running','Stage B · generator regression',step,5000,latest=values)
            print(f'Generator step{step}: embeddingMSE{values["embedding_mse"]:.8f}; copies{[v["correct"] for v in values["phrases"]]}',flush=True)
        if step%250==0:save()
    save()
    final=probe()
    with torch.no_grad(),torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        rows=catalog.generate(generator,model.get_input_embeddings(),native)
        baked=base_table.clone()
        for i,c in enumerate(cases):baked[c['phrase']['input_id']]=rows[i].to('cpu',torch.bfloat16).to('cuda')
        # Confirm individually with the unchanged batch1 protocol.
        verified=[]
        for c in cases:
            [(text,cap)]=generate(model,c['tokenizer'],baked,[c['phrase']['mixed']],64,42,greedy=True,thinking=False)
            verified.append(dict(input_id=c['phrase']['input_id'],response=text,correct=text.strip()==c['phrase']['phrase'].strip(),capped=cap))
        write_json(directory/'controls-final.json',control_scores(generator,model,table,common))
    if [v['response'] for v in verified]!=[v['response'] for v in final['phrases']]:raise ValueError('generator baking changed batch1 outputs')
    save_torch(directory/'generator.pt',dict(generator=cpu_tree(generator.state_dict()),config_sha256=identity))
    save_torch(directory/'rows.pt',dict(input_ids=[c['phrase']['input_id'] for c in cases],rows=rows.detach().cpu(),config_sha256=identity))
    result=dict(stage='B',updates=step,stop_reason=reason,final=final,baked=verified,both_copy=all(v['correct'] for v in verified),
                config_sha256=identity,generator_sha256=digest(directory/'generator.pt'),optimizer_steps=optimizer_steps(optimizer))
    write_json(directory/'results.json',result)
    write_json(directory/'status.json',dict(stage='complete',completed=step,total=5000,latest=final,stop_reason=reason))
    with (output/'brief.md').open('a') as stream:stream.write(f'\nStageB: {step}updates, reason={reason}, baked copies={[v["correct"] for v in verified]}. {directory}.\n')
    return result


def run(output=OUTPUT):
    torch.set_num_threads(8);torch.manual_seed(42);torch.backends.cuda.matmul.allow_tf32=False
    if not (output/'started.json').exists():
        now=datetime.now(timezone.utc);write_json(output/'started.json',dict(at_utc=now.isoformat(),deadline_utc=(now+timedelta(hours=2.5)).isoformat()))
    status(output,'preparing','Validate approved inputs',0)
    plan,settings,contexts,model,generator,catalog,base_table,cases,controls=prepare(output)
    preflight_all(output,model,generator,base_table,cases)
    solved=[]
    for case in cases:
        if expired(output):break
        solved.append(vector_stage(output,model,generator,base_table,contexts,case,plan,catalog,controls))
    stage_b=None
    if generator_eligible(solved) and not expired(output):
        stage_b=generator_stage(output,model,generator,catalog,base_table,cases,controls)
    else:
        directory=output/'generator';directory.mkdir(exist_ok=True)
        write_json(directory/'status.json',dict(stage='not started · both confirmed vectors required and wall budget must remain',completed=0,total=5000))
    for path,expected in settings['sources'].items():
        if digest(Path(path))!=expected:raise ValueError('training source changed: '+path)
    result=dict(config_sha256=digest(output/'config.json'),vectors=solved,generator=stage_b,
                both_vectors_confirmed=len(solved)==2 and all(r['confirmed'] for r in solved),generator_both_copy=stage_b['both_copy'] if stage_b else False)
    write_json(output/'results.json',result)
    status(output,'complete','Finished',0,outcome=result['generator_both_copy'])
    with (output/'brief.md').open('a') as stream:stream.write(f'\nFINISHED: both direct vectors confirmed={result["both_vectors_confirmed"]}; generator both copy={result["generator_both_copy"]}. Exact counts/results in results.json. No scientific deviations recorded.\n')
