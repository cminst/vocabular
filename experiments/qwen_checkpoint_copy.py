"""Copy a committed Qwen run between profile-local volumes without GPU use."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re


RUN_NAME=os.getenv('VOCABULAR_RUN_NAME','qwen-kd-modal-1b')
if not re.fullmatch(r'[a-z0-9][a-z0-9-]{0,63}',RUN_NAME):
    raise ValueError('invalid VOCABULAR_RUN_NAME')
PREFIX=RUN_NAME+'/full'
OUTPUT=PREFIX+'/output'


def read_json(volume,name):
    return json.loads(b''.join(volume.read_file(name)))


def copy_file(source,destination,name,expected=None):
    path=destination/name;path.parent.mkdir(parents=True,exist_ok=True)
    if expected and path.exists() and path.stat().st_size==expected['bytes']:
        with path.open('rb') as stream:
            if hashlib.file_digest(stream,'sha256').hexdigest()==expected['sha256']:return
    temporary=path.with_name(path.name+'.copying');size=0;hasher=hashlib.sha256()
    with temporary.open('wb') as stream:
        for content in source.read_file(name):
            stream.write(content);hasher.update(content);size+=len(content)
    if expected and (size!=expected['bytes'] or hasher.hexdigest()!=expected['sha256']):
        raise ValueError(f'cloud checkpoint/input copy differs: {name}')
    temporary.replace(path)
    print(f'Copied {name}: {size/1e9:.3f}GB',flush=True)


def copy_run(source,destination,source_profile,destination_profile):
    latest=read_json(source,OUTPUT+'/latest.json')
    if latest['directory']!=f"checkpoint-{latest['step']}":raise ValueError('invalid checkpoint directory')
    progress=read_json(source,OUTPUT+'/status.json')
    invocation=read_json(source,OUTPUT+'/invocation-result.json')
    if (progress['stage'] not in ('checkpointed','complete') or progress['completed']!=latest['step']
            or invocation['completed']!=latest['step'] or invocation['profile']!=source_profile):
        raise ValueError('source allocation has not completed at a committed checkpoint')
    if read_json(source,f"{OUTPUT}/{latest['directory']}/complete.json")!=latest:
        raise ValueError('source completion manifest differs from checkpoint pointer')
    configuration=read_json(source,OUTPUT+'/configuration.json')
    actual=hashlib.sha256(json.dumps(configuration,sort_keys=True).encode()).hexdigest()
    if actual!=latest['config_sha256']:raise ValueError('checkpoint configuration hash differs')
    current=destination/OUTPUT/'latest.json'
    if current.exists():
        saved=json.loads(current.read_text())
        if saved['step']>latest['step'] or saved['config_sha256']!=latest['config_sha256']:
            raise ValueError('receiver has a newer or different checkpoint')
    manifest=read_json(source,PREFIX+'/manifest.json')
    if manifest.get('data_remote'):
        raise ValueError('aliased source inputs need an explicit copy mapping; source left intact')
    files=dict(manifest['files'])
    files.update({f"{OUTPUT}/{latest['directory']}/{name}":item for name,item in latest['files'].items()})
    for name in files:
        if Path(name).is_absolute() or '..' in Path(name).parts:raise ValueError('unsafe artifact path')
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda name:copy_file(source,destination,name,files[name]),files))
    small=['configuration.json','status.json','training.jsonl','evaluations.jsonl','checkpoints.jsonl',
           'invocations.jsonl','invocation-result.json']
    for entry in source.iterdir(OUTPUT,recursive=True):
        relative=entry.path.lstrip('/').removeprefix(OUTPUT+'/')
        if relative.startswith(('validation/','sources/')) and relative.endswith(('.json','.py')):small.append(relative)
    for name in small:
        try:copy_file(source,destination,OUTPUT+'/'+name)
        except FileNotFoundError:
            if name in ('configuration.json','status.json','invocation-result.json'):raise
    manifest['profile']=destination_profile
    receipt=dict(source=dict(profile=source_profile,latest=latest),destination_profile=destination_profile,
                 step=latest['step'],verified_bytes=sum(item['bytes'] for item in files.values()),
                 all_checkpoint_and_input_hashes_verified=True)
    for name,value in [(PREFIX+'/manifest.json',manifest),
        (f"{OUTPUT}/{latest['directory']}/complete.json",latest),(OUTPUT+'/latest.json',latest),
        (OUTPUT+'/copy-receipt.json',receipt)]:
        path=destination/name;path.parent.mkdir(parents=True,exist_ok=True)
        temporary=path.with_name(path.name+'.copying');temporary.write_text(json.dumps(value,indent=2)+'\n');temporary.replace(path)
    return receipt
