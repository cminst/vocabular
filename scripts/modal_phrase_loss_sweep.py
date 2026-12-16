"""Run the exact two-phrase loss trials as independent Modal B300 workers.

Requires explicit MODAL_PROFILE. Stages upload/prepare/probe/gate/work/fetch
are coordinated by the local controller; dry run unless --submit. Profiles
each receive five disjoint trials. Same vector-only objectives and1000updates;
Qwen/generator frozen. torch2.13.0+cu132 is the disclosed B300 runtime change.
Global all20-path preflight must pass before workers start; each worker also
generates its own native replay reference. No local wrong-text replay guard.

One B300 per trial, at most5/profile,480s timeout with60s save reserve,
no retries and no explicit CPU/RAM allocation. CPU preparation downloads the
pinned Qwen revision into the existing volume; each profile uploads/reuses
the exact shared generator/rows/context assets. Unique worker directories,
explicit commits during training and at completion, durable row/Adam
checkpoints every250. Only small metadata/metrics are fetched locally.
The parent controller enforces the documented28-dollar total task envelope.
"""

import json
import os
from pathlib import Path
import time

import modal


LOCAL=Path('/data/vocabular/qwen-phrase-loss-b300')
PREFIX='qwen-phrase-loss-b300'
REMOTE=Path('/artifacts')/PREFIX
PROFILE=os.environ.get('MODAL_PROFILE')
if modal.is_local() and not PROFILE:raise ValueError('set MODAL_PROFILE explicitly')
app=modal.App('vocabular-phrase-loss-b300')
volume=modal.Volume.from_name('vocabular-assistant-evals',create_if_missing=True)

image=(modal.Image.debian_slim(python_version='3.12')
    .uv_pip_install('torch==2.13.0+cu132',index_url='https://download.pytorch.org/whl/cu132')
    .uv_pip_install('transformers==5.15.1','tokenizers==0.22.2','numpy==2.3.5',
        'safetensors==0.8.0','huggingface_hub==1.28.0','einops==0.8.2','datasets==5.0.1','pillow==12.3.0')
    .env({'OMP_NUM_THREADS':'8','PYTHONHASHSEED':'0','HF_HUB_DISABLE_TELEMETRY':'1'})
    .add_local_python_source('experiments')
    .add_local_file(Path(__file__),'/root/scripts/modal_phrase_loss_sweep.py'))
from huggingface_hub import get_token
token=os.environ.get('HF_TOKEN') or get_token()
secrets=[modal.Secret.from_dict({'HF_TOKEN':token})] if token else []


def validate_sources():
    import hashlib
    sources=json.loads((REMOTE/'inputs/source-manifest.json').read_text())
    for name,expected in sources['files'].items():
        path=Path('/root')/name
        if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:raise ValueError('remote source changed: '+name)
    return sources


def upload():
    files=json.loads((LOCAL/'upload-files.json').read_text())
    expected=json.loads((LOCAL/'asset-manifest.json').read_text())
    try:existing=json.loads(b''.join(volume.read_file(f'{PREFIX}/inputs/asset-manifest.json')))
    except (FileNotFoundError,modal.exception.NotFoundError):existing=None
    if existing:
        if existing!=expected:raise ValueError('existing immutable input bundle differs')
        print('Reusing identical assets',PROFILE,flush=True)
    else:
        print('Uploading existing assets',PROFILE,sum(Path(p).stat().st_size for p in files.values())/1e9,'GB',flush=True)
        with volume.batch_upload() as batch:
            for name,path in files.items():batch.put_file(path,f'{PREFIX}/inputs/{name}')
            batch.put_file(LOCAL/'asset-manifest.json',f'{PREFIX}/inputs/asset-manifest.json')
            batch.put_file(LOCAL/'source-manifest.json',f'{PREFIX}/inputs/source-manifest.json')


@app.function(image=image,volumes={'/artifacts':volume},secrets=secrets,timeout=900,retries=0)
def prepare():
    from experiments.qwen_phrase_modal import validate_assets
    from experiments.qwen_instruct_distill import prepare_backbone
    validate_sources();validate_assets(REMOTE/'inputs')
    path=prepare_backbone(Path('/artifacts/inputs'));volume.commit()
    return dict(backbone=str(path),assets_verified=True)


@app.function(image=image,gpu='B300',volumes={'/artifacts':volume},secrets=secrets,timeout=180,retries=0,max_containers=1)
def preflight():
    from experiments.qwen_phrase_modal import probe
    from experiments.qwen_instruct_distill import INSTRUCT_REVISION
    validate_sources()
    result=probe(REMOTE/'inputs',Path('/artifacts/inputs/backbone')/INSTRUCT_REVISION,REMOTE/'probe')
    volume.commit();return result


@app.function(image=image,gpu='B300',volumes={'/artifacts':volume},secrets=secrets,timeout=480,retries=0,max_containers=5)
def work(arm:str,input_id:int):
    from experiments.qwen_phrase_modal import execute
    from experiments.qwen_instruct_distill import INSTRUCT_REVISION
    from experiments.qwen_merge_distill import write_json
    import traceback
    validate_sources()
    gate=json.loads((REMOTE/'inputs/gate.json').read_text())
    if not gate['passed']:raise ValueError('all20-path preflight did not pass')
    key=str(input_id)+'-'+arm;output=REMOTE/'workers'/key
    try:return execute(REMOTE/'inputs',Path('/artifacts/inputs/backbone')/INSTRUCT_REVISION,output,arm,input_id,volume.commit)
    except BaseException as error:
        output.mkdir(parents=True,exist_ok=True);(output/'error.txt').write_text(traceback.format_exc())
        write_json(output/'status.json',dict(stage='failed',error=repr(error),active=key));volume.commit();raise


def assignments():
    plan=json.loads((LOCAL/'proposal.json').read_text())
    jobs=[dict(arm=a['id'],input_id=p['input_id']) for a in plan['arms'] for p in plan['targets']]
    index=plan['profiles'].index(PROFILE)
    return jobs[index::len(plan['profiles'])]


def fetch():
    """Bounded files only; never download checkpoints or duplicate backbone."""
    for job in assignments():
        key=str(job['input_id'])+'-'+job['arm'];remote=f'{PREFIX}/workers/{key}'
        folder=LOCAL/'trials'/key;folder.mkdir(parents=True,exist_ok=True)
        for name in ['config.json','metrics.jsonl','status.json','results.json','controls-step0.json','controls-final.json','brief.md']:
            try:body=b''.join(volume.read_file(f'{remote}/trials/{key}/{name}'))
            except (FileNotFoundError,modal.exception.NotFoundError):continue
            if len(body)>8<<20:raise ValueError('metadata download unexpectedly large')
            part=folder/(name+'.part');part.write_bytes(body);part.replace(folder/name)
        for name in ['status.json','native-preflight.json','error.txt']:
            try:body=b''.join(volume.read_file(f'{remote}/{name}'))
            except (FileNotFoundError,modal.exception.NotFoundError):continue
            (folder/('worker-'+name)).write_bytes(body)


@app.local_entrypoint()
def main(stage:str='plan',submit:bool=False):
    if not submit:
        print(json.dumps(dict(profile=PROFILE,stage=stage,jobs=assignments(),gpu='B300',trial_updates=1000,timeout=480,submitted=False),indent=2));return
    if stage=='upload':upload()
    elif stage=='prepare':print(prepare.remote(),flush=True)
    elif stage=='probe':
        result=preflight.remote()
        for name in ['preflight','baselines']:(LOCAL/(name+'.json')).write_text(json.dumps(result[name],indent=2)+'\n')
    elif stage=='gate':
        value=json.loads((LOCAL/'preflight.json').read_text())
        if not value['passed']:raise ValueError('failed GPU preflight')
        gate=LOCAL/'gate.json';gate.write_text(json.dumps(dict(passed=True,preflight=value,source=json.loads((LOCAL/'source-manifest.json').read_text())))+'\n')
        with volume.batch_upload() as batch:batch.put_file(gate,f'{PREFIX}/inputs/gate.json')
    elif stage=='work':
        calls=[(j,work.spawn(j['arm'],j['input_id'])) for j in assignments()]
        receipt=LOCAL/'profiles'/PROFILE;receipt.mkdir(parents=True,exist_ok=True)
        (receipt/'calls.json').write_text(json.dumps([dict(**j,call_id=c.object_id) for j,c in calls],indent=2)+'\n')
        for job,call in calls:print('Finished',job,call.get()['updates'],flush=True)
        fetch()
    elif stage=='fetch':fetch()
    else:raise ValueError('unknown stage '+stage)
