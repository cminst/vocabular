"""Trace shared-generator scale growth without changing production checkpoints."""

import json
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from experiments.qwen_merge_distill import digest, write_json
from experiments.qwen_merge_generator import ExpansionCatalog, MergeConfig, MergeGenerator
from experiments.qwen_merge_lr import measure_rows
from experiments.qwen_token_distill import _batches, _hidden_pair, _load_backbone


ROOT = Path(__file__).resolve().parents[1]
RUN = Path('/data/vocabular/qwen-merge-distill-instruct')
REFERENCE = Path('/data/vocabular/qwen_olmo_superbpe_10gb/distill-instruct-100k')
OUTPUT = RUN / 'diagnostics/norm-mechanism'
RATES = [('1e-4', 1e-4), ('1e-5', 1e-5)]
SCALES = [.0625, .125, .25, .5, .75, 1., 1.5, 2.]


def geometry(rows):
    x = rows.float()
    mean = x.mean(0)
    energy = x.square().sum(-1).mean()
    return dict(norm_mean=float(x.norm(dim=-1).mean()),
                norm_rms=float(energy.sqrt()), mean_vector_norm=float(mean.norm()),
                common_energy_fraction=float(mean.square().sum() / energy),
                centered_norm_mean=float((x - mean).norm(dim=-1).mean()))


def output_parts(generator, catalog, embedding, ids):
    """Exact output decomposition: W*LayerNorm(summary) + bias."""
    captured = []
    def hook(_module, args):
        captured.append(args[0].detach())
    handle = generator.output_projection.register_forward_pre_hook(hook)
    try:
        with torch.no_grad():
            rows = catalog.generate(generator, embedding, ids)
    finally:
        handle.remove()
    features = captured[0]
    projected = F.linear(features, generator.output_projection.weight, None)
    bias = generator.output_projection.bias
    if not torch.allclose(rows, projected + bias, atol=1e-6, rtol=1e-5):
        raise ValueError('output decomposition failed')
    return dict(rows=geometry(rows), summary_features=geometry(features),
                output_weight_norm=float(generator.output_projection.weight.norm()),
                output_weight_rms=float(generator.output_projection.weight.square().mean().sqrt()),
                output_bias_norm=float(bias.norm()), projected_without_bias=geometry(projected),
                output_layernorm_gain_rms=float(generator.output_norm.weight.square().mean().sqrt()))


def run(output=OUTPUT):
    output.mkdir(parents=True, exist_ok=True)
    if not (output/'brief.md').is_file():
        raise ValueError('save diagnostic brief before execution')
    if (output/'results.json').exists():
        raise ValueError('completed diagnostic exists; do not overwrite it')
    torch.set_num_threads(8)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    began = time.perf_counter()
    config = json.loads((RUN/'config.json').read_text())
    data = ROOT/'results/qwen_olmo_superbpe_10gb'
    source = data/'distill-100k/data/snippets.jsonl'
    selection = json.loads((RUN/'diagnostics/final-fit/selection.json').read_text())
    if digest(source) != config['snippets_sha256']:
        raise ValueError('source snippets changed')
    paths = [RUN/'config.json', RUN/'model/initial_generator.pt', RUN/'model/generator.pt',
             RUN/'model/rows.pt', REFERENCE/'model/rows.pt',
             RUN/'diagnostics/final-fit/selection.json', Path(__file__),
             ROOT/'experiments/qwen_merge_generator.py', ROOT/'experiments/qwen_token_distill.py']
    fingerprints = {str(p):digest(p) for p in paths}
    write_json(output/'config.json', dict(reference=config, source_sha256=fingerprints,
               scales=SCALES, replay_rates=RATES, replay_updates=100,
               evaluation='same1024_training_snippets', device=torch.cuda.get_device_name(0)))
    # Keep the exact full batch plan, but release unneeded snippet objects afterward.
    examples = [json.loads(line) for line in source.open()]
    batches = _batches(examples,32)
    panel = [examples[i] for i in selection['record_indices']]
    first_batches = [[examples[i] for i in b] for b in batches[:100]]
    del examples, batches
    panel_batches = _batches(panel,32)
    native = json.loads((data/'distill-100k/data/data.json').read_text())['selected_native_ids']
    catalog = ExpansionCatalog.from_tokenizer(data/'tokenizer.json', data/'model/tokenizer.model')
    probe_ids = sorted({s['token_id'] for s in panel})
    for sample in panel:
        catalog.validate(sample)
    write_json(output/'status.json',dict(stage='loading',completed=0,total=1))
    model = _load_backbone(config['backbone_path'],None)
    embedding = model.get_input_embeddings()
    for name, expected in config['backbone_sha256'].items():
        if digest(Path(config['backbone_path'])/name) != expected:
            raise ValueError('backbone changed: '+name)
    original = torch.load(REFERENCE/'model/rows.pt',map_location='cpu',mmap=True,weights_only=True)
    shared = torch.load(RUN/'model/rows.pt',map_location='cpu',mmap=True,weights_only=True)
    if native != original['native_ids'] or native != shared['native_ids']:
        raise ValueError('row ID ordering changed')
    tables = {'independent':original['distilled_rows'], 'generator':shared['distilled_rows']}
    result = dict(stock=geometry(embedding.weight.detach()),
                  geometry={k:geometry(v) for k,v in tables.items()},
                  scales=[], replay=[], checkpoints={}, first_update_groups=[])
    for name, path in [('initial',RUN/'model/initial_generator.pt'),
                       ('2k-1e-4',RUN/'diagnostics/lr-pilots/fresh/1e-4/checkpoint.pt'),
                       ('2k-1e-5',RUN/'diagnostics/lr-pilots/fresh/1e-5/checkpoint.pt'),
                       ('full-1e-4',RUN/'model/generator.pt')]:
        saved=torch.load(path,map_location='cpu',mmap=True,weights_only=True)
        generator=MergeGenerator(MergeConfig(**config['architecture'])).to('cuda')
        generator.load_state_dict(saved['generator'])
        result['checkpoints'][name]=output_parts(generator,catalog,embedding,probe_ids)
        print('DECOMPOSE',name,json.dumps(result['checkpoints'][name]),flush=True)
        del generator,saved
    write_json(output/'partial.json',result)
    mapping={token:i for i,token in enumerate(native)}
    for method, table in tables.items():
        scales=SCALES if method=='generator' else [.5,1.,2.,4.,8.]
        for scale in scales:
            score=measure_rows((table.float()*scale).to(torch.bfloat16),model,native,panel,panel_batches)
            item=dict(method=method,intervention='scale',scale=scale,**score)
            result['scales'].append(item)
            print('SCALE',json.dumps(item),flush=True)
            write_json(output/'partial.json',result)
        if method=='generator':
            centered=(table.float()-table.float().mean(0)).to(torch.bfloat16)
            score=measure_rows(centered,model,native,panel,panel_batches)
            result['scales'].append(dict(method=method,intervention='remove_mean',**score))
            print('CENTER',json.dumps(score),flush=True)
        # Analytic directional derivative for uniform output scaling; gradients
        # flow through the same BF16 injection as training.
        vectors=table.to(device='cuda',dtype=torch.float32).requires_grad_()
        radial=loss_total=0.
        count=0
        for indices in panel_batches:
            samples=[panel[i] for i in indices]
            a,b=_hidden_pair(model.model.language_model,embedding,vectors,samples,mapping)
            loss=(a-b).square().sum()/2048
            loss.backward()
            count+=a.shape[0]*a.shape[1]
            loss_total+=float(loss.detach())
        radial=float((vectors.grad*vectors).sum())/count
        result.setdefault('radial_derivatives',{})[method]=dict(d_mse_d_log_scale=radial,
            mse=loss_total/count,matched_positions=count)
        del vectors
    initial=torch.load(RUN/'model/initial_generator.pt',map_location='cpu',weights_only=True,mmap=True)
    for key,rate in RATES:
        torch.manual_seed(42)
        generator=MergeGenerator(MergeConfig(**config['architecture'])).to('cuda')
        generator.load_state_dict(initial['generator'])
        optimizer=torch.optim.AdamW(generator.parameters(),lr=rate,weight_decay=0.)
        for step,samples in enumerate(first_batches,1):
            ids=sorted({s['token_id'] for s in samples})
            rows=catalog.generate(generator,embedding,ids)
            rows.retain_grad()
            teacher,student=_hidden_pair(model.model.language_model,embedding,rows,samples,{t:i for i,t in enumerate(ids)})
            loss=F.mse_loss(student,teacher)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            record=dict(rate=key,step=step,loss=float(loss.detach()),
                batch_rows_before=geometry(rows.detach()),
                d_loss_d_log_scale=float((rows.grad*rows.detach()).sum()),
                row_gradient_norm=float(rows.grad.norm()))
            track=step in [1,2,5,10,20,50,100]
            if track:
                with torch.no_grad():
                    probe_before=catalog.generate(generator,embedding,probe_ids).detach().clone()
                old={n:p.detach().clone() for n,p in generator.named_parameters()}
            optimizer.step()
            if track:
                with torch.no_grad():
                    probe_after=catalog.generate(generator,embedding,probe_ids).detach().clone()
                    delta=probe_after-probe_before
                    record.update(probe_before=geometry(probe_before),probe_after=geometry(probe_after),
                        update_norm_mean=float(delta.norm(dim=-1).mean()),
                        update_mean_vector_norm=float(delta.mean(0).norm()),
                        update_radial_dot=float((probe_before*delta).sum(-1).mean()),
                        output=output_parts(generator,catalog,embedding,probe_ids))
                    if step==1:
                        after={n:p.detach().clone() for n,p in generator.named_parameters()}
                        for group in ['output_projection','output_norm','body']:
                            for n,p in generator.named_parameters():
                                belongs=n.startswith(group+'.') if group!='body' else not n.startswith(('output_projection.','output_norm.'))
                                p.copy_(after[n] if belongs else old[n])
                            isolated=catalog.generate(generator,embedding,probe_ids)
                            result['first_update_groups'].append(dict(rate=key,group=group,
                                row_norm=geometry(isolated),
                                update_norm_mean=float((isolated-probe_before).norm(dim=-1).mean())))
                        for n,p in generator.named_parameters():
                            p.copy_(after[n])
                        del after
                del old,probe_before,probe_after
                print('REPLAY',key,step,json.dumps(record),flush=True)
            result['replay'].append(record)
            if step%10==0:
                write_json(output/'partial.json',result)
        del optimizer,generator
    if any(p.requires_grad or p.grad is not None for p in model.parameters()):
        raise ValueError('frozen Qwen changed trainability or acquired gradients')
    if any(digest(Path(p))!=h for p,h in fingerprints.items()):
        raise ValueError('read-only source was modified')
    result['elapsed_seconds']=time.perf_counter()-began
    write_json(output/'results.json',result)
    write_json(output/'status.json',dict(stage='complete',completed=1,total=1,
               elapsed_seconds=result['elapsed_seconds']))

