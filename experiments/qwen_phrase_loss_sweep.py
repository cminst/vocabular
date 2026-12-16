"""Independent vector-only loss diagnostics for two predetermined hard phrases.

All Qwen weights are frozen. Copy-task arms are explicitly labeled and never
counted as TD-only recovery. Reference runs and their sources are immutable.
"""

from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from experiments.qwen_hard_phrase_proof import (
    FULL, RANDOM, hidden, measure, optimizer_steps,
)
from experiments.qwen_instruct_eval import generate
from experiments.qwen_merge_distill import cpu_tree, digest, save_torch, write_json
from experiments.qwen_merge_generator import ExpansionCatalog, MergeConfig, MergeGenerator
from experiments.qwen_phrase_panel_td import checked_json
from experiments.qwen_random_context_td import samples
from experiments.qwen_single_phrase_td import append, control_scores, copy_sample
from experiments.qwen_token_distill import _load_backbone, extended_input_weight


ROOT=Path(__file__).resolve().parents[1]
OUTPUT=Path('/data/vocabular/qwen-phrase-loss-sweep')
REFERENCE=Path('/data/vocabular/qwen-hard-phrase-proof')


def learning_rate(update):
    if not 1<=update<=1000:raise ValueError('update outside approved trial budget')
    return 1e-6+(1e-4-1e-6)*.5*(1+math.cos(math.pi*(update-1)/999))


def expired(output):
    return datetime.now(timezone.utc)>=datetime.fromisoformat(json.loads((output/'started.json').read_text())['deadline_utc'])


def state(output,stage,active='',step=0,**extra):
    done=len(list((output/'trials').glob('*/results.json')))
    write_json(output/'status.json',dict(stage=stage,completed=done,total=20,active=active,active_step=step,
        at_utc=datetime.now(timezone.utc).isoformat(),workers=[] if stage in {'complete','failed'} else [dict(profile='Eagle3',task=active)],**extra))


def wait_for_reference(output):
    while True:
        old=json.loads((REFERENCE/'status.json').read_text())
        if old['stage']=='failed':raise ValueError('reference job failed; inspect it before starting sweep')
        if old['stage']=='complete':return
        state(output,'waiting','Waiting for the existing two-phrase proof to finish',reference=old)
        print('Waiting for existing proof:',old.get('active'),old.get('active_step'),flush=True)
        time.sleep(15)


def aligned_inputs(model,row,phrase,batch,*,prefix_only=False):
    left,span,right=(batch[0][k] for k in ['left','span','right'])
    if any((s['left'],s['span'],s['right'])!=(left,span,right) for s in batch):raise ValueError('unaligned batch')
    teacher=torch.tensor([s['teacher'] for s in batch],device='cuda')
    if prefix_only:teacher=teacher[:,:left+span]
    weight=model.get_input_embeddings()
    with torch.no_grad():original=weight(teacher)
    injected=torch.cat([original[:,:left],row[:,None,:].to(original.dtype).expand(len(batch),1,-1),original[:,left+span:]],dim=1)
    return original,injected,left,span


@contextmanager
def block_outputs(backbone):
    values=[]
    handles=[layer.register_forward_hook(lambda module,args,out:values.append(out)) for layer in backbone.layers]
    try:yield values
    finally:
        for handle in handles:handle.remove()


def relative_mse(student,target):
    return F.mse_loss(student.float(),target.float())/(target.float().square().mean()+1e-8)


def cache_loss(student,teacher,include_kv):
    """Compare fixed recurrent/conv memory; optionally aligned last K/V only."""
    terms=[];details={}
    for index,(s,t) in enumerate(zip(student.layers,teacher.layers,strict=True)):
        if hasattr(t,'recurrent_states'):
            for field in ['recurrent_states','conv_states']:
                for j in range(t.number_of_states):
                    a,b=getattr(s,field)[j],getattr(t,field)[j]
                    if a.shape!=b.shape:raise ValueError('fixed-size memory shapes differ')
                    value=relative_mse(a,b);terms.append(value);details[f'{index}.{field}.{j}']=float(value.detach())
        elif include_kv:
            # Original phrase has multiple slots. Only the endpoint is aligned;
            # earlier phrase slots are deliberately not equated with one slot.
            for field in ['keys','values']:
                value=relative_mse(getattr(s,field)[:,:,-1:],getattr(t,field)[:,:,-1:])
                terms.append(value);details[f'{index}.{field}.endpoint']=float(value.detach())
    if not terms:raise ValueError('no differentiable memory was exposed')
    return torch.stack(terms).mean(),details


def forward_kl(model,student,teacher,chunk=32):
    """Full-vocabulary forward KL; frozen BF16 projections, FP32 probabilities."""
    s=student.reshape(-1,student.shape[-1]);t=teacher.reshape(-1,teacher.shape[-1])
    total=s.sum()*0
    for begin in range(0,len(s),chunk):
        with torch.no_grad():
            target=model.lm_head(t[begin:begin+chunk].to(model.lm_head.weight.dtype)).float().log_softmax(-1)
        predicted=model.lm_head(s[begin:begin+chunk].to(model.lm_head.weight.dtype)).float().log_softmax(-1)
        total=total+F.kl_div(predicted,target,log_target=True,reduction='sum')/len(s)
    return total


def answer_hidden(model,row,case):
    p=case['phrase'];answer=case['target_ids'];left=p['mixed'].index(p['input_id'])
    stock=torch.tensor([p['stock']+answer[:-1]],device='cuda').expand(20,-1)
    original=model.get_input_embeddings()(stock).detach()
    span=p['original_pieces']
    student=torch.cat([original[:,:left],row[:,None,:].to(original.dtype).expand(20,1,-1),original[:,left+span:]],dim=1)
    return original,student,len(p['stock'])-1,len(p['mixed'])-1


def objective(arm,model,row,case,contexts,update):
    phrase=case['phrase'];backbone=model.model.language_model
    if arm in {'copy_ce','copy_response_kl'}:
        original,injected,tpos,spos=answer_hidden(model,row,case)
        student=backbone(inputs_embeds=injected,use_cache=False).last_hidden_state[:,spos:]
        if arm=='copy_response_kl':
            with torch.no_grad():target=backbone(inputs_embeds=original,use_cache=False).last_hidden_state[:,tpos:]
            loss=forward_kl(model,student,target)
        else:
            labels=torch.tensor(case['target_ids'],device='cuda').expand(20,-1).reshape(-1)
            logits=model.lm_head(student.reshape(-1,student.shape[-1])).float()
            loss=F.cross_entropy(logits,labels)
        return loss,dict(main=float(loss.detach()),positions=20*len(case['target_ids']))
    batch=(phrase['train_snippets'] if arm=='natural_final' else [case['copy_context']]*20 if arm=='copy_prompt_hidden'
           else samples(phrase,contexts,range(20*(update-1),20*update)))
    if arm in {'recurrent_memory','memory_plus_td'}:
        original,injected,left,span=aligned_inputs(model,row,phrase,batch,prefix_only=True)
        with torch.no_grad():target=backbone(inputs_embeds=original,use_cache=True)
        student=backbone(inputs_embeds=injected,use_cache=True)
        loss,details=cache_loss(student.past_key_values,target.past_key_values,arm=='memory_plus_td')
        info=dict(memory=float(loss.detach()),memory_terms=details,positions=20)
        if arm=='memory_plus_td':
            t,s=hidden(model,row,phrase,batch);mse=F.mse_loss(s,t)
            info['hidden']=float(mse.detach());loss=loss+mse
        return loss,info
    if arm=='all_layers_random':
        original,injected,left,span=aligned_inputs(model,row,phrase,batch)
        with torch.no_grad(),block_outputs(backbone) as teacher:
            backbone(inputs_embeds=original,use_cache=False)
        with block_outputs(backbone) as student:
            backbone(inputs_embeds=injected,use_cache=False)
        if len(teacher)!=24 or len(student)!=24:raise ValueError('expected exactly24 block outputs')
        terms=[F.mse_loss(s[:,left:].float(),t[:,left+span-1:].float()) for s,t in zip(student,teacher,strict=True)]
        loss=torch.stack(terms).mean()
        return loss,dict(main=float(loss.detach()),layers=[float(v.detach()) for v in terms],positions=500)
    target,student=hidden(model,row,phrase,batch)
    if arm=='endpoint_random':loss=F.mse_loss(student[:,0],target[:,0])
    elif arm=='random_logits':loss=forward_kl(model,student,target)
    elif arm in {'random_final','natural_final','copy_prompt_hidden'}:loss=F.mse_loss(student,target)
    else:raise ValueError('unknown approved loss '+arm)
    return loss,dict(main=float(loss.detach()),positions=20 if arm=='endpoint_random' else student.shape[0]*student.shape[1])


def make_prompts(tokenizer,phrase):
    marker='UNIQUE_PHRASE_INSERTION_POINT'
    variants=[dict(name='original',stock=phrase['stock'],mixed=phrase['mixed'])]
    instructions=[
        'Copy the following text exactly. Respond with only that text.',
        'Repeat this phrase verbatim, with no explanation:',
        'Return exactly the words below, in their original order. Add nothing.',
        'Transcribe the following phrase. Do not paraphrase or add quotation marks.',
        'Your entire answer must be an exact copy of this text:',
    ]
    canonical=phrase['train_snippets'][0]['teacher'][24:24+phrase['original_pieces']]
    for i,instruction in enumerate(instructions,1):
        rendered=tokenizer.apply_chat_template([dict(role='user',content=instruction+'\n\n'+marker)],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        if rendered.count(marker)!=1:raise ValueError('copy template marker missing or repeated')
        before,after=rendered.split(marker)
        left=tokenizer.encode(before,add_special_tokens=False);right=tokenizer.encode(after,add_special_tokens=False)
        variants.append(dict(name=f'unseen-{i}',instruction=instruction,stock=left+canonical+right,mixed=left+[phrase['input_id']]+right))
    return variants


@torch.no_grad()
def evaluate(model,table,row,case,step):
    values=measure(model,table,row,case,step)
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        scores=[]
        for prompt in case['prompts']:
            [(text,capped)]=generate(model,case['tokenizer'],table,[prompt['mixed']],64,42,greedy=True,thinking=False)
            scores.append(dict(name=prompt['name'],response=text,capped=capped,correct=text.strip()==case['phrase']['phrase'].strip()))
        values['copy_templates']=scores
        values['unseen_copy_count']=sum(s['correct'] for s in scores[1:])
        values['total_copy_count']=sum(s['correct'] for s in scores)
    return values


def prepare(output):
    import importlib.util
    if importlib.util.find_spec('fla') is not None:raise ValueError('reference native backend requires no staged FLA')
    plan=json.loads((output/'proposal.json').read_text())
    if digest(REFERENCE/'config.json')!=plan['reference_config_sha256'] or digest(REFERENCE/'proposal.json')!=plan['reference_proposal_sha256']:
        raise ValueError('reference configuration changed')
    old=json.loads((REFERENCE/'config.json').read_text());full=json.loads((FULL/'config.json').read_text())
    for path,expected in old['sources'].items():
        if digest(Path(path))!=expected:raise ValueError('reference source changed: '+path)
    if digest(Path(plan['initial_checkpoint']))!=old['initial_checkpoint_sha256']:raise ValueError('initial full TD changed')
    from importlib.metadata import PackageNotFoundError,version
    reference=json.loads((RANDOM/'config.json').read_text())['reference']
    for package,expected in reference['software'].items():
        try:actual=version(package)
        except PackageNotFoundError:actual=None
        if actual!=expected:raise ValueError('reference environment changed: '+package)
    original=full['reference'];backbone=Path(original['backbone_path'])
    for name,expected in original['backbone_sha256'].items():
        if digest(backbone/name)!=expected:raise ValueError('original Qwen changed')
    source=ROOT/'results/qwen_olmo_superbpe_10gb'
    for path,expected in [(source/'tokenizer.json',original['tokenizer_sha256']),
        (source/'model/tokenizer.model',original['supermerges_sha256']),
        (source/'distill-100k/data/snippets.jsonl',original['snippets_sha256'])]:
        if digest(path)!=expected:raise ValueError('reference data changed')
    contexts=np.load(REFERENCE/'train_contexts.npy',mmap_mode='r',allow_pickle=False)[:20000]
    if digest(REFERENCE/'train_contexts.npy')!=old['context_sha256']:raise ValueError('context stream changed')
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(backbone,local_files_only=True)
    catalog=ExpansionCatalog.from_tokenizer(source/'tokenizer.json',source/'model/tokenizer.model')
    model=_load_backbone(backbone,None)
    generator=MergeGenerator(MergeConfig(**old['architecture'])).to('cuda')
    checkpoint=torch.load(FULL/'model/checkpoint.pt',map_location='cpu',weights_only=True)
    if checkpoint['step']!=78293 or checkpoint['config_sha256']!=digest(FULL/'config.json'):raise ValueError('wrong original generator initialization')
    generator.load_state_dict(checkpoint['generator']);del checkpoint
    generator.eval().requires_grad_(False)
    table=extended_input_weight(model.get_input_embeddings().weight,FULL/'model')
    monitor=np.load(RANDOM/'monitor_contexts.npy',allow_pickle=False)
    copies={s['input_id']:s for s in json.loads(Path('/data/vocabular/qwen-phrase-kd-baselines/plan.json').read_text())['reference']['samples']}
    controls=[copies[c['input_id']] for c in json.loads((RANDOM/'proposal.json').read_text())['monitoring']['controls']]
    cases=[]
    for phrase in plan['targets']:
        for sample in phrase['train_snippets']+phrase['monitor_snippets']:catalog.validate(sample)
        with torch.no_grad():initial=catalog.generate(generator,model.get_input_embeddings(),[phrase['native_id']]).detach().clone()
        case=dict(phrase=phrase,initial=initial,tokenizer=tokenizer,target_ids=tokenizer.encode(phrase['phrase'].strip(),add_special_tokens=False)+[tokenizer.eos_token_id],
            pool=samples(phrase,contexts,range(20)),monitor=samples(phrase,monitor,range(5)),copy_context=copy_sample(phrase,phrase['native_id']))
        case['prompts']=make_prompts(tokenizer,phrase);cases.append(case)
    paths=[Path(__file__),ROOT/'scripts/train_qwen_phrase_losses.py',*map(Path,old['sources'])]
    config=dict(proposal_sha256=digest(output/'proposal.json'),brief_sha256=digest(output/'brief.before.md'),
        reference_sha256=plan['reference_config_sha256'],sources={str(p):digest(p) for p in paths},
        prompts={str(c['phrase']['input_id']):c['prompts'] for c in cases},software=reference['software'])
    checked_json(output/'config.json',config)
    snapshot=output/'source';snapshot.mkdir(exist_ok=True)
    import shutil
    for path in set(paths):shutil.copyfile(path,snapshot/(digest(path)[:12]+'-'+path.name))
    return plan,model,generator,catalog,table,contexts,cases,controls


def preflight(output,plan,model,generator,table,contexts,cases):
    path=output/'preflight.json'
    if path.exists():
        saved=json.loads(path.read_text())
        if saved['config_sha256']!=digest(output/'config.json') or not saved['passed']:raise ValueError('preflight receipt changed')
        return
    reports=[];baselines=[]
    for case in cases:
        row=torch.nn.Parameter(case['initial'].clone())
        first=evaluate(model,table,row,case,0);again=evaluate(model,table,row,case,0)
        native=json.loads((REFERENCE/'vectors'/str(case['phrase']['input_id'])/'native-baseline.json').read_text())
        if first['response']!=native['response'] or first['copy_templates']!=again['copy_templates']:
            raise ValueError('within-backend initialization replay failed')
        stocks=[]
        with torch.no_grad(),torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            for prompt in case['prompts']:
                [(text,cap)]=generate(model,case['tokenizer'],model.get_input_embeddings().weight,[prompt['stock']],64,42,greedy=True,thinking=False)
                stocks.append(dict(name=prompt['name'],response=text,capped=cap,correct=text.strip()==case['phrase']['phrase'].strip()))
        if not stocks[0]['correct'] or first['correct']:raise ValueError('original hard-phrase eligibility changed')
        baselines.append(dict(input_id=case['phrase']['input_id'],initial=first,stock=stocks))
        for arm in plan['arms']:
            row.grad=None
            loss,details=objective(arm['id'],model,row,case,contexts,1)
            loss.backward()
            if not torch.isfinite(loss) or row.grad is None or not torch.isfinite(row.grad).all() or not row.grad.count_nonzero():
                raise ValueError('loss/gradient preflight failed: '+arm['id'])
            if any(p.requires_grad or p.grad is not None for p in model.parameters()) or any(p.requires_grad or p.grad is not None for p in generator.parameters()):
                raise ValueError('a frozen Qwen/generator parameter received gradients')
            reports.append(dict(input_id=case['phrase']['input_id'],arm=arm['id'],loss=float(loss.detach()),
                gradient_norm=float(row.grad.norm()),trainable_values=row.numel(),details=details))
            del loss;row.grad=None
            print('Preflight passed:',case['phrase']['phrase'],arm['id'],flush=True)
    # Same inputs through differentiable cache extraction must compare to zero.
    sample=dict(teacher=[11,12,13,14],left=1,span=1,right=2)
    identity_row=model.get_input_embeddings().weight[12:13].detach().float().requires_grad_()
    a,b,_,_=aligned_inputs(model,identity_row,{},[sample],prefix_only=True)
    backbone=model.model.language_model
    with torch.no_grad():teacher=backbone(inputs_embeds=a,use_cache=True)
    student=backbone(inputs_embeds=b,use_cache=True)
    identity_loss,terms=cache_loss(student.past_key_values,teacher.past_key_values,True)
    if float(identity_loss.detach())>1e-8:raise ValueError('identical-input memory loss is nonzero')
    # Prove that cache tensors, rather than just final outputs, carry gradients.
    for layer in student.past_key_values.layers:
        if hasattr(layer,'recurrent_states'):
            if not all(s.requires_grad for s in [*layer.recurrent_states.values(),*layer.conv_states.values()]):
                raise ValueError('cache state detached from the input vector')
    x=torch.randn(3,2048,device='cuda',dtype=torch.bfloat16,requires_grad=True)
    kl=forward_kl(model,x,x.detach());kl.backward()
    if abs(float(kl.detach()))>1e-7 or x.grad is None or float(x.grad.abs().max())>1e-5:
        raise ValueError('identical-input KL arithmetic/gradient check failed')
    write_json(output/'baselines.json',baselines)
    write_json(path,dict(passed=True,config_sha256=digest(output/'config.json'),targets=reports,
        memory_identity_mse=float(identity_loss.detach()),memory_identity_terms=terms,identical_KL=float(kl.detach()),
        identical_KL_max_gradient=float(x.grad.abs().max()),all_checks_before_optimizer_updates=True))


def trial(output,plan,arm,case,model,generator,catalog,base_table,contexts,controls,checkpoint_commit=None):
    phrase=case['phrase'];key=str(phrase['input_id'])+'-'+arm['id'];directory=output/'trials'/key;directory.mkdir(parents=True,exist_ok=True)
    config=dict(run_config_sha256=digest(output/'config.json'),input_id=phrase['input_id'],arm=arm,optimizer=plan['optimizer'],steps=1000,trainable_values=2048)
    checked_json(directory/'config.json',config);identity=digest(directory/'config.json')
    if not (directory/'brief.md').exists():
        (directory/'brief.md').write_text((output/'brief.before.md').read_text()+f'\nTHIS TRIAL: {key}; objective={arm["objective"]}; exposure={arm["category"]}.\n')
    if (directory/'results.json').exists():
        result=json.loads((directory/'results.json').read_text())
        if result['config_sha256']!=identity or digest(directory/'vector.pt')!=result['vector_sha256']:raise ValueError('completed trial changed')
        return result
    torch.manual_seed(42)
    row=torch.nn.Parameter(case['initial'].clone());optimizer=torch.optim.AdamW([row],lr=1e-4,betas=(.9,.999),eps=1e-8,weight_decay=0.)
    if sum(p.numel() for g in optimizer.param_groups for p in g['params'])!=2048:raise ValueError('optimizer must update exactly2048 values')
    table=base_table.clone();step=0;records=[];trajectory=[];seconds=0.;native=directory/'checkpoint.pt'
    if native.exists():
        saved=torch.load(native,map_location='cpu',weights_only=True)
        if saved['config_sha256']!=identity:raise ValueError('native trial identity mismatch')
        row.data.copy_(saved['row'].to(row.device));optimizer.load_state_dict(saved['optimizer'])
        step=saved['step'];records=saved['records'];trajectory=list(saved['trajectory'].unbind(0));seconds=saved['train_seconds']
        torch.set_rng_state(saved['torch_rng']);torch.cuda.set_rng_state_all(saved['cuda_rng'])
        if optimizer_steps(optimizer)!=([] if step==0 else [step]) or len(trajectory)!=step+1:raise ValueError('native Adam/trajectory counters disagree')
        (directory/'metrics.jsonl').write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in records))
        del saved
    common=dict(catalog=catalog,controls=controls,tokenizer=case['tokenizer'])
    if not trajectory:
        if (directory/'metrics.jsonl').exists():raise ValueError('unsaved partial trial exists')
        append(directory,records,dict(kind='evaluation',**evaluate(model,table,row,case,0)))
        trajectory.append(row[0].detach().cpu().clone())
        with torch.no_grad(),torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            write_json(directory/'controls-step0.json',control_scores(generator,model,table,common))
    def save(durable=False):
        value=dict(config_sha256=identity,step=step,row=row.detach().cpu(),optimizer=cpu_tree(optimizer.state_dict()),
            trajectory=torch.stack(trajectory),records=records,train_seconds=seconds,torch_rng=torch.get_rng_state(),cuda_rng=[s.cpu() for s in torch.cuda.get_rng_state_all()])
        save_torch(native,value)
        if durable:save_torch(directory/f'checkpoint-{step:04d}.pt',value)
        if checkpoint_commit is not None:checkpoint_commit()
    if step==0:save(durable=True)
    state(output,'running',key,step)
    reason='1000-update screen completed'
    for update in range(step+1,1001):
        if expired(output):reason='four-hour wall limit reached';break
        optimizer.param_groups[0]['lr']=learning_rate(update);optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize();began=time.perf_counter()
        loss,details=objective(arm['id'],model,row,case,contexts,update)
        if not torch.isfinite(loss):raise ValueError('nonfinite training loss: '+key)
        loss.backward()
        if row.grad is None or not torch.isfinite(row.grad).all():raise ValueError('nonfinite training gradient: '+key)
        optimizer.step();torch.cuda.synchronize();seconds+=time.perf_counter()-began;step=update
        append(directory,records,dict(kind='training',step=step,loss=float(loss.detach()),details=details,
            learning_rate=optimizer.param_groups[0]['lr'],train_seconds=seconds))
        del loss
        trajectory.append(row[0].detach().cpu().clone())
        if step in plan['evaluation_steps']:
            values=evaluate(model,table,row,case,step);append(directory,records,dict(kind='evaluation',**values))
            write_json(directory/'status.json',dict(stage='running',completed=step,total=1000,latest=values))
            state(output,'running',key,step,latest=values)
            if checkpoint_commit is not None:checkpoint_commit()
            print(f'{key} step{step}: original={values["response"]!r}; unseen={values["unseen_copy_count"]}/5; randomMSE={values["random_monitor_mse"]:.6f}',flush=True)
        if step in plan['checkpoint_steps']:save(durable=True)
    save()
    final=evaluate(model,table,row,case,step)
    with torch.no_grad(),torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        write_json(directory/'controls-final.json',control_scores(generator,model,table,common))
        baked=base_table.clone();baked[phrase['input_id']]=row[0].detach().to('cpu',torch.bfloat16).to('cuda')
        [(response,_)]=generate(model,case['tokenizer'],baked,[phrase['mixed']],64,42,greedy=True,thinking=False)
    if response!=final['response']:raise ValueError('baking changed the greedy batch1 output')
    if any(p.requires_grad or p.grad is not None for p in model.parameters()) or any(p.requires_grad or p.grad is not None for p in generator.parameters()):
        raise ValueError('frozen parameter invariant changed')
    save_torch(directory/'vector.pt',dict(row_fp32=row.detach().cpu(),row_bf16=row.detach().to('cpu',torch.bfloat16),input_id=phrase['input_id'],config_sha256=identity))
    measured=[r for r in records if r['kind']=='evaluation']
    result=dict(arm=arm,input_id=phrase['input_id'],phrase=phrase['phrase'],updates=step,stop_reason=reason,completed=step==1000,
        final=final,ever_original_copy=any(r['correct'] for r in measured),max_unseen_copy_count=max([final['unseen_copy_count']]+[r['unseen_copy_count'] for r in measured]),
        train_seconds=seconds,config_sha256=identity,optimizer_steps=optimizer_steps(optimizer),vector_sha256=digest(directory/'vector.pt'),
        batch_presentations=20*step,copy_response_loss_training=arm['id'] in {'copy_response_kl','copy_ce'},
        copy_prompt_loss_training=arm['id'] in {'copy_response_kl','copy_ce','copy_prompt_hidden'})
    write_json(directory/'results.json',result)
    write_json(directory/'status.json',dict(stage='complete' if step==1000 else 'stopped at wall limit',completed=step,total=1000,latest=final))
    with (output/'brief.md').open('a') as stream:stream.write(f'\n{key}: {step}updates, final original copy={final["correct"]}, unseen={final["unseen_copy_count"]}/5, reason={reason}, artifacts={directory}.\n')
    with (directory/'brief.md').open('a') as stream:stream.write(f'\nCOMPLETED: {step}updates, final original exact={final["correct"]}, unseen={final["unseen_copy_count"]}/5. Actual counts and source identities: results.json. No scientific deviations.\n')
    return result


def run(output=OUTPUT):
    wait_for_reference(output)
    if (output/'results.json').exists():raise ValueError('sweep already finalized; no retraining')
    torch.set_num_threads(8);torch.manual_seed(42);torch.backends.cuda.matmul.allow_tf32=False
    if not (output/'started.json').exists():
        now=datetime.now(timezone.utc);write_json(output/'started.json',dict(at_utc=now.isoformat(),deadline_utc=(now+timedelta(hours=4)).isoformat()))
    state(output,'preparing','Validate assets and preflight all20 loss/phrase paths')
    plan,model,generator,catalog,table,contexts,cases,controls=prepare(output)
    preflight(output,plan,model,generator,table,contexts,cases)
    completed=[]
    for arm in plan['arms']:
        for case in cases:
            if expired(output):break
            completed.append(trial(output,plan,arm,case,model,generator,catalog,table,contexts,controls))
        if expired(output):break
    config=json.loads((output/'config.json').read_text())
    for path,expected in config['sources'].items():
        if digest(Path(path))!=expected:raise ValueError('source changed during sweep: '+path)
    write_json(output/'results.json',dict(completed_trials=sum(r['completed'] for r in completed),trials=completed,
        wall_limit_reached=expired(output),config_sha256=digest(output/'config.json')))
    state(output,'complete','Sweep finished',outcome='See per-trial recovery; copy-trained arms remain separately labeled')
    with (output/'brief.md').open('a') as stream:stream.write(f'\nFINISHED: {len(completed)} trials with receipts; actual counts and outcomes in results.json. No scientific deviations.\n')
