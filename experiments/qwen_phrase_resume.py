"""Exact native continuation of the wall-limited phrase trials.

Original numerical source files remain immutable. This module only transports,
validates and restores their existing checkpoints and renews the wall deadline.
"""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timedelta,timezone
import hashlib
import json
from pathlib import Path

import torch

from experiments.qwen_checkpoint_copy import copy_file,read_json
from experiments.qwen_hard_phrase_proof import copy_score
from experiments.qwen_merge_distill import digest,write_json
from experiments.qwen_phrase_loss_sweep import learning_rate,trial
from experiments.qwen_phrase_modal import load


PREFIX='qwen-phrase-loss-b300'


def fingerprint(source,name):
    hasher=hashlib.sha256();size=0
    for block in source.read_file(name):hasher.update(block);size+=len(block)
    return dict(sha256=hasher.hexdigest(),bytes=size)


def stage(sources,destination,jobs,commit):
    """Reuse scoped-client streaming copy; verify every input and checkpoint."""
    inputs=f'{PREFIX}/inputs';source=sources['qxli2-1']
    manifest=read_json(source,inputs+'/asset-manifest.json')
    shared={inputs+'/'+name:info for name,info in manifest['files'].items()}
    for name in ['asset-manifest.json','source-manifest.json','gate.json']:
        shared[inputs+'/'+name]=fingerprint(source,inputs+'/'+name)
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda name:copy_file(source,destination,name,shared[name]),shared))
    receipts=[]
    for job in jobs:
        origin=sources[job['source_profile']];key=job['key'];root=f'{PREFIX}/workers/{key}';folder=f'{root}/trials/{key}'
        existing=destination/root/'copy-for-resume.json'
        if existing.exists():receipts.append(json.loads(existing.read_text()));continue
        result=read_json(origin,folder+'/results.json')
        if result['updates']!=job['step'] or result['completed']:raise ValueError('source resume step changed: '+key)
        names=[root+'/'+n for n in ['config.json','brief.before.md','brief.md','started.json','native-preflight.json']]
        names += [folder+'/'+n for n in ['config.json','checkpoint.pt','results.json','vector.pt','controls-step0.json','controls-final.json','brief.md','metrics.jsonl','status.json']]
        files={name:fingerprint(origin,name) for name in names}
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(lambda name:copy_file(origin,destination,name,files[name]),names))
        receipt=dict(key=key,source_profile=job['source_profile'],step=job['step'],files=files,all_hashes_verified=True)
        write_json(existing,receipt);receipts.append(receipt)
    commit();return dict(shared_verified=True,trials=receipts,bytes=sum(x['bytes'] for x in shared.values())+sum(v['bytes'] for r in receipts for v in r['files'].values()))


def validate_checkpoint(directory):
    """Reject reset Adam/data counters or a mismatching exported terminal row."""
    checkpoint=torch.load(directory/'checkpoint.pt',map_location='cpu',weights_only=True)
    config=json.loads((directory/'config.json').read_text());step=checkpoint['step']
    if checkpoint['config_sha256']!=digest(directory/'config.json'):raise ValueError('native configuration identity differs')
    if config['steps']!=1000 or config['trainable_values']!=2048 or not 0<step<=1000:raise ValueError('invalid resume budget or row shape')
    states=checkpoint['optimizer']['state']
    if len(states)!=1 or {int(s['step']) for s in states.values()}!={step}:raise ValueError('Adam counter differs from saved update')
    if abs(checkpoint['optimizer']['param_groups'][0]['lr']-learning_rate(step))>1e-15:raise ValueError('saved cosine LR differs')
    if checkpoint['row'].shape!=(1,2048) or checkpoint['row'].dtype!=torch.float32:raise ValueError('native row precision/shape differs')
    if len(checkpoint['trajectory'])!=step+1 or not torch.equal(checkpoint['trajectory'][-1],checkpoint['row'][0]):raise ValueError('trajectory and native row differ')
    for state in states.values():
        if any(not torch.isfinite(v).all() for v in state.values() if isinstance(v,torch.Tensor)):raise ValueError('nonfinite saved Adam state')
    previous=json.loads((directory/'results.json').read_text()) if (directory/'results.json').exists() else None
    if previous:
        if previous['updates']!=step or previous['config_sha256']!=checkpoint['config_sha256']:raise ValueError('terminal result and checkpoint differ')
        if digest(directory/'vector.pt')!=previous['vector_sha256']:raise ValueError('saved terminal vector file changed')
        vector=torch.load(directory/'vector.pt',map_location='cpu',weights_only=True)
        if not torch.equal(vector['row_fp32'],checkpoint['row']):raise ValueError('exported and native vectors differ')
    return checkpoint,previous


def resume(inputs,backbone,output,job,brief,commit):
    key=job['key'];directory=output/'trials'/key
    if (directory/'results.json').exists():
        existing=json.loads((directory/'results.json').read_text())
        if existing['completed']:return existing
    saved,previous=validate_checkpoint(directory)
    if saved['step']<job['step']:raise ValueError('receiver has an older checkpoint than authorized')
    plan,model,generator,catalog,table,contexts,cases,controls=load(inputs,backbone)
    case=next(c for c in cases if c['phrase']['input_id']==job['input_id']);arm=next(a for a in plan['arms'] if a['id']==job['arm'])
    old=json.loads((output/'config.json').read_text())
    current=dict(asset_manifest_sha256=digest(inputs/'asset-manifest.json'),proposal_sha256=digest(inputs/'proposal.json'),
        sources=json.loads((inputs/'source-manifest.json').read_text()),runtime=dict(torch=torch.__version__,CUDA=torch.version.cuda,device=torch.cuda.get_device_name()))
    if old!=current:raise ValueError('runtime/assets/numerical source changed during resume')
    if json.loads((directory/'config.json').read_text())['run_config_sha256']!=digest(output/'config.json'):raise ValueError('worker and trial identities differ')
    row=saved['row'].to('cuda')
    with torch.no_grad(),torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        first=copy_score(model,case['tokenizer'],table,case['phrase'],row,case['target_ids'])
        repeat=copy_score(model,case['tokenizer'],table,case['phrase'],row,case['target_ids'])
    if first['response']!=repeat['response'] or (previous and first['response']!=previous['final']['response']):raise ValueError('saved-vector same-B300 replay differs')
    step=saved['step'];del saved,row
    history=directory/'attempts'/f'before-resume-{step}';history.mkdir(parents=True,exist_ok=True)
    for name in ['results.json','vector.pt','controls-final.json','status.json']:
        path=directory/name
        if path.exists():
            if (history/name).exists():raise ValueError('resume archive already exists: '+name)
            path.replace(history/name)
    old_deadline=json.loads((output/'started.json').read_text())
    write_json(history/'started.json',old_deadline)
    now=datetime.now(timezone.utc)
    write_json(output/'started.json',dict(at_utc=old_deadline['at_utc'],deadline_utc=(now+timedelta(minutes=25)).isoformat(),resumed_at_utc=now.isoformat(),resumed_from_step=step))
    (history/'resume-brief.md').write_text(brief)
    write_json(history/'resume-receipt.json',dict(step=step,next_update=step+1 if step<1000 else None,next_lr=learning_rate(step+1) if step<1000 else None,Adam_restored=True,cosine_horizon=1000,
        checkpoint_sha256=digest(directory/'checkpoint.pt'),same_backend_replay=first,source_profile=job['source_profile'],target_updates=1000))
    commit()
    print(f'RESUMING {key}: native step/Adam={step}, next={step+1}, target=1000; original cosine/data restored',flush=True)
    try:
        result=trial(output,plan,arm,case,model,generator,catalog,table,contexts,controls,checkpoint_commit=commit)
        if not result['completed']:raise RuntimeError('trial still unfinished after generous continuation deadline')
        return result
    finally:commit()
