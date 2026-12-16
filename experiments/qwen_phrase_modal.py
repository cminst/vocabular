"""Portable assets and native B300 preflight for the unchanged phrase sweep.

Uses the exact existing objective, evaluation and trial implementations.
Original FP32 initial vectors are transported, not recomputed on a new GPU.
"""

from datetime import datetime,timedelta,timezone
import json
from pathlib import Path
import threading
import time

import numpy as np
import torch

from experiments.qwen_hard_phrase_proof import measure
from experiments.qwen_instruct_distill import prepare_backbone
from experiments.qwen_instruct_eval import generate
from experiments.qwen_merge_distill import digest,save_torch,write_json
from experiments.qwen_merge_generator import ExpansionCatalog,MergeConfig,MergeGenerator
from experiments.qwen_phrase_loss_sweep import (
    aligned_inputs,cache_loss,evaluate,forward_kl,make_prompts,objective,trial,
)
from experiments.qwen_random_context_td import samples
from experiments.qwen_single_phrase_td import copy_sample
from experiments.qwen_token_distill import _load_backbone,extended_input_weight


LOCAL=Path('/data/vocabular/qwen-phrase-loss-b300')
FULL=Path('/data/vocabular/qwen-merge-distill-2048')
PROOF=Path('/data/vocabular/qwen-hard-phrase-proof')
ROOT=Path(__file__).resolve().parents[1]


def bundle(output=LOCAL):
    """Small metadata plus references to existing large assets; no weight copies."""
    plan=json.loads((output/'proposal.json').read_text())
    full=json.loads((FULL/'config.json').read_text());reference=json.loads((PROOF/'config.json').read_text())
    for path,sha in reference['sources'].items():
        if digest(Path(path))!=sha:raise ValueError('original reference source changed: '+path)
    if digest(FULL/'model/checkpoint.pt')!=reference['initial_checkpoint_sha256']:raise ValueError('original native generator changed')
    inputs=output/'inputs';inputs.mkdir(exist_ok=True)
    vectors={}
    for phrase in plan['targets']:
        folder=PROOF/'vectors'/str(phrase['input_id'])
        if (folder/'trajectory.pt').exists():
            saved=torch.load(folder/'trajectory.pt',map_location='cpu',weights_only=True)
            vectors[phrase['input_id']]=saved['vectors'][0:1].clone()
        else:
            saved=torch.load(PROOF/'active_checkpoint.pt',map_location='cpu',weights_only=True)
            if saved['stage']!='vector-'+str(phrase['input_id']):raise ValueError('initial phrase vector unavailable')
            vectors[phrase['input_id']]=saved['trajectory'][0:1].clone()
        if vectors[phrase['input_id']].shape!=(1,2048) or vectors[phrase['input_id']].dtype!=torch.float32:raise ValueError('wrong initial vector shape/precision')
        del saved
    save_torch(inputs/'initial_vectors.pt',vectors)
    copies={s['input_id']:s for s in json.loads(Path('/data/vocabular/qwen-phrase-kd-baselines/plan.json').read_text())['reference']['samples']}
    selected=json.loads(Path('/data/vocabular/qwen-random-context-td/proposal.json').read_text())['monitoring']['controls']
    write_json(inputs/'common.json',dict(original=full['reference'],architecture=full['architecture'],
        original_config_sha256=digest(FULL/'config.json'),controls=[copies[c['input_id']] for c in selected],
        initializer='exact original-generator FP32 step0 vectors from proof trajectories; generator native78293',
        local_native_baselines=[json.loads((PROOF/'vectors'/str(p['input_id'])/'native-baseline.json').read_text()) for p in plan['targets']]))
    data=np.load(PROOF/'train_contexts.npy',mmap_mode='r',allow_pickle=False)[:20000]
    with (inputs/'train_contexts.npy').open('wb') as stream:np.save(stream,data,allow_pickle=False)
    source=ROOT/'results/qwen_olmo_superbpe_10gb'
    files={
        'initial_vectors.pt':inputs/'initial_vectors.pt','common.json':inputs/'common.json','train_contexts.npy':inputs/'train_contexts.npy',
        'monitor_contexts.npy':Path('/data/vocabular/qwen-random-context-td/monitor_contexts.npy'),
        'generator.pt':FULL/'model/generator.pt','mean_rows.pt':FULL/'model/mean_rows.pt','rows.pt':FULL/'model/rows.pt',
        'tokenizer.json':source/'tokenizer.json','tokenizer.model':source/'model/tokenizer.model',
        'proposal.json':output/'proposal.json','brief.before.md':output/'brief.before.md',
    }
    manifest=dict(files={name:dict(sha256=digest(path),bytes=path.stat().st_size) for name,path in files.items()},
        reference_config_sha256=digest(FULL/'config.json'),proof_config_sha256=digest(PROOF/'config.json'))
    write_json(output/'asset-manifest.json',manifest)
    return files,manifest


def validate_assets(inputs):
    manifest=json.loads((inputs/'asset-manifest.json').read_text())
    for name,info in manifest['files'].items():
        path=inputs/name
        if path.stat().st_size!=info['bytes'] or digest(path)!=info['sha256']:raise ValueError('staged asset changed: '+name)
    return manifest


def load(inputs,backbone):
    torch.set_num_threads(8);torch.manual_seed(42);torch.backends.cuda.matmul.allow_tf32=False
    import importlib.util
    if importlib.util.find_spec('fla') is not None:raise ValueError('native backend requires no FLA')
    from transformers import AutoTokenizer
    common=json.loads((inputs/'common.json').read_text());plan=json.loads((inputs/'proposal.json').read_text())
    for name,sha in common['original']['backbone_sha256'].items():
        if digest(backbone/name)!=sha:raise ValueError('pinned Qwen asset differs: '+name)
    tokenizer=AutoTokenizer.from_pretrained(backbone,local_files_only=True)
    model=_load_backbone(backbone,None)
    generator=MergeGenerator(MergeConfig(**common['architecture'])).to('cuda')
    saved=torch.load(inputs/'generator.pt',map_location='cpu',weights_only=True)
    if saved['config_sha256']!=common['original_config_sha256']:raise ValueError('generator export belongs to another run')
    generator.load_state_dict(saved['generator']);del saved
    generator.eval().requires_grad_(False)
    table=extended_input_weight(model.get_input_embeddings().weight,inputs)
    catalog=ExpansionCatalog.from_tokenizer(inputs/'tokenizer.json',inputs/'tokenizer.model')
    contexts=np.load(inputs/'train_contexts.npy',allow_pickle=False);monitor=np.load(inputs/'monitor_contexts.npy',allow_pickle=False)
    initial=torch.load(inputs/'initial_vectors.pt',map_location='cpu',weights_only=True)
    cases=[]
    for phrase in plan['targets']:
        for sample in phrase['train_snippets']+phrase['monitor_snippets']:catalog.validate(sample)
        case=dict(phrase=phrase,initial=initial[phrase['input_id']].to('cuda'),tokenizer=tokenizer,
            target_ids=tokenizer.encode(phrase['phrase'].strip(),add_special_tokens=False)+[tokenizer.eos_token_id],
            pool=samples(phrase,contexts,range(20)),monitor=samples(phrase,monitor,range(5)),copy_context=copy_sample(phrase,phrase['native_id']))
        case['prompts']=make_prompts(tokenizer,phrase);cases.append(case)
    return plan,model,generator,catalog,table,contexts,cases,common['controls']


def native_check(model,generator,table,case,arms,contexts):
    """References are generated here on this GPU, never compared across backends."""
    row=torch.nn.Parameter(case['initial'].clone());first=evaluate(model,table,row,case,0);repeat=evaluate(model,table,row,case,0)
    if first['copy_templates']!=repeat['copy_templates']:raise ValueError('within-B300 replay failed')
    stocks=[]
    with torch.no_grad(),torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        for prompt in case['prompts']:
            [(text,cap)]=generate(model,case['tokenizer'],model.get_input_embeddings().weight,[prompt['stock']],64,42,greedy=True,thinking=False)
            stocks.append(dict(name=prompt['name'],response=text,capped=cap,correct=text.strip()==case['phrase']['phrase'].strip()))
    if first['correct'] or not stocks[0]['correct']:raise ValueError('B300 original-prompt hard-phrase eligibility changed')
    reports=[]
    for arm in arms:
        row.grad=None;loss,details=objective(arm['id'],model,row,case,contexts,1);loss.backward()
        if not torch.isfinite(loss) or row.grad is None or not torch.isfinite(row.grad).all() or not row.grad.count_nonzero():raise ValueError('B300 loss/gradient failed: '+arm['id'])
        if any(p.requires_grad or p.grad is not None for p in model.parameters()) or any(p.requires_grad or p.grad is not None for p in generator.parameters()):raise ValueError('frozen parameter gradient invariant failed')
        reports.append(dict(input_id=case['phrase']['input_id'],arm=arm['id'],loss=float(loss.detach()),gradient_norm=float(row.grad.norm()),trainable_values=2048,details=details))
        del loss;row.grad=None
    return dict(input_id=case['phrase']['input_id'],initial=first,stock=stocks),reports


def probe(inputs,backbone,output):
    plan,model,generator,catalog,table,contexts,cases,controls=load(inputs,backbone)
    baselines=[];reports=[]
    for case in cases:
        baseline,gradients=native_check(model,generator,table,case,plan['arms'],contexts)
        baselines.append(baseline);reports.extend(gradients)
    sample=dict(teacher=[11,12,13,14],left=1,span=1,right=2)
    row=model.get_input_embeddings().weight[12:13].detach().float().requires_grad_()
    a,b,_,_=aligned_inputs(model,row,{},[sample],prefix_only=True);lm=model.model.language_model
    with torch.no_grad():t=lm(inputs_embeds=a,use_cache=True)
    s=lm(inputs_embeds=b,use_cache=True);memory,terms=cache_loss(s.past_key_values,t.past_key_values,True)
    if float(memory.detach())>1e-8:raise ValueError('B300 identical-input memory is not zero')
    x=torch.randn(3,2048,device='cuda',dtype=torch.bfloat16,requires_grad=True)
    kl=forward_kl(model,x,x.detach());kl.backward()
    if abs(float(kl.detach()))>1e-7 or float(x.grad.abs().max())>1e-5:raise ValueError('B300 identical-input KL arithmetic failed')
    result=dict(passed=True,targets=reports,memory_identity_mse=float(memory.detach()),memory_identity_terms=terms,
        identical_KL=float(kl.detach()),identical_KL_max_gradient=float(x.grad.abs().max()),all_checks_before_optimizer_updates=True,
        device=torch.cuda.get_device_name(),torch=torch.__version__,CUDA=torch.version.cuda)
    output.mkdir(parents=True,exist_ok=True);write_json(output/'preflight.json',result);write_json(output/'baselines.json',baselines)
    return dict(preflight=result,baselines=baselines)


def execute(inputs,backbone,output,arm_id,input_id,commit):
    output.mkdir(parents=True,exist_ok=True)
    if not (output/'started.json').exists():
        now=datetime.now(timezone.utc);write_json(output/'started.json',dict(at_utc=now.isoformat(),deadline_utc=(now+timedelta(seconds=420)).isoformat()))
    plan,model,generator,catalog,table,contexts,cases,controls=load(inputs,backbone)
    arm=next(a for a in plan['arms'] if a['id']==arm_id);case=next(c for c in cases if c['phrase']['input_id']==input_id)
    config=dict(asset_manifest_sha256=digest(inputs/'asset-manifest.json'),proposal_sha256=digest(inputs/'proposal.json'),
        sources=json.loads((inputs/'source-manifest.json').read_text()),runtime=dict(torch=torch.__version__,CUDA=torch.version.cuda,device=torch.cuda.get_device_name()))
    from experiments.qwen_phrase_panel_td import checked_json
    checked_json(output/'config.json',config)
    if not (output/'brief.before.md').exists():
        (output/'brief.before.md').write_text((inputs/'brief.before.md').read_text());(output/'brief.md').write_text((inputs/'brief.before.md').read_text())
    receipt=output/'native-preflight.json'
    if not receipt.exists():
        baseline,gradients=native_check(model,generator,table,case,[arm],contexts)
        write_json(receipt,dict(baseline=baseline,gradients=gradients,passed=True));commit()
    stop=threading.Event();errors=[]
    def sync():
        while not stop.wait(5):
            try:commit()
            except Exception as error:errors.append(repr(error));stop.set()
    writer=threading.Thread(target=sync,daemon=True);writer.start()
    try:
        result=trial(output,plan,arm,case,model,generator,catalog,table,contexts,controls)
        if errors:raise RuntimeError('checkpoint commit failed: '+str(errors))
        return result
    finally:
        stop.set();writer.join();commit()
