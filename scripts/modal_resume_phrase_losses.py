"""Finish only the18 incomplete B300 phrase-loss trials from native checkpoints.

Original objectives, source manifests, model/tokenizer, saved row+Adam+RNG,
data cursor and1000-step cosine horizon are unchanged. Two completed trials
are skipped. A separate resume brief records placement and wall-limit changes.

--stage prepare CPU-copies checked immutable inputs and latest native states
directly between existing profile-local volumes using scoped credentials;
no large checkpoint/model passes through Eagle3. Pinned Qwen is cached in the
destination volume. --stage work submits the assigned remaining trials on
independent B300s,timeout1800s,loop deadline1500s,no retries. No explicit CPU
or RAM reservation. Before updates, validate native counters/hashes/LR and
replay the saved trained vector on the identical B300 backend.

Existing numerical files remain immutable. New orchestration is committed and
fingerprinted separately. Durable intermediate commits and all original raw
metrics continue in the existing namespace/dashboard. Dry run without--submit.
"""

import json
import os
from pathlib import Path

import modal
from modal.config import config

from scripts.modal_phrase_loss_sweep import image,volume,secrets,REMOTE,PREFIX,validate_sources


LOCAL=Path('/data/vocabular/qwen-phrase-loss-b300')
PROFILE=os.environ.get('MODAL_PROFILE')
app=modal.App('vocabular-phrase-loss-resume')
image=image.add_local_file(Path(__file__),'/root/scripts/modal_resume_phrase_losses.py')


def validate_resume_sources():
    from experiments.qwen_merge_distill import digest
    manifest=json.loads((REMOTE/'resume/source-manifest.json').read_text())
    for name,sha in manifest['files'].items():
        if digest(Path('/root')/name)!=sha:raise ValueError('resume source differs: '+name)


@app.function(image=image,volumes={'/artifacts':volume},secrets=secrets,timeout=1800,retries=0)
def prepare():
    from experiments.qwen_phrase_resume import stage
    from experiments.qwen_instruct_distill import prepare_backbone
    plan=json.loads((REMOTE/'resume/plan.json').read_text())
    sources={}
    for i,profile in enumerate(plan['source_profiles']):
        client=modal.Client.from_credentials(os.environ[f'SOURCE_{i}_ID'],os.environ[f'SOURCE_{i}_SECRET'])
        sources[profile]=modal.Volume.from_name('vocabular-assistant-evals',client=client)
    jobs=[j for j in plan['jobs'] if j['destination_profile']==os.environ['DESTINATION_PROFILE']]
    receipt=stage(sources,Path('/artifacts'),jobs,volume.commit)
    validate_sources();validate_resume_sources();prepare_backbone(Path('/artifacts/inputs'));volume.commit()
    return receipt


@app.function(image=image,gpu='B300',volumes={'/artifacts':volume},secrets=secrets,timeout=1800,retries=0,max_containers=6)
def work(job:dict):
    from experiments.qwen_phrase_resume import resume
    from experiments.qwen_instruct_distill import INSTRUCT_REVISION
    from experiments.qwen_merge_distill import write_json
    import traceback
    validate_sources();validate_resume_sources();root=REMOTE/'workers'/job['key']
    try:
        brief=(REMOTE/'resume/brief.before.md').read_text()
        return resume(REMOTE/'inputs',Path('/artifacts/inputs/backbone')/INSTRUCT_REVISION,root,job,brief,volume.commit)
    except BaseException as error:
        root.mkdir(parents=True,exist_ok=True);(root/'error.txt').write_text(traceback.format_exc())
        write_json(root/'status.json',dict(stage='failed',active=job['key'],error=repr(error)));volume.commit();raise


@app.local_entrypoint()
def main(stage:str='plan',submit:bool=False):
    plan=json.loads((LOCAL/'resume/plan.json').read_text());jobs=[j for j in plan['jobs'] if j['destination_profile']==PROFILE]
    if not submit:
        print(json.dumps(dict(profile=PROFILE,stage=stage,jobs=jobs,submitted=False),indent=2));return
    if stage=='prepare':
        with volume.batch_upload() as batch:
            for name in ['plan.json','brief.before.md','source-manifest.json']:batch.put_file(LOCAL/'resume'/name,f'{PREFIX}/resume/{name}')
        values={'DESTINATION_PROFILE':PROFILE}
        for i,source in enumerate(plan['source_profiles']):
            values[f'SOURCE_{i}_ID']=config.get('token_id',profile=source)
            values[f'SOURCE_{i}_SECRET']=config.get('token_secret',profile=source)
        access=modal.Secret.from_dict(values)
        receipt=prepare.with_options(secrets=[*secrets,access]).remote()
        target=LOCAL/'resume/profiles'/PROFILE;target.mkdir(parents=True,exist_ok=True)
        (target/'copy-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    elif stage=='work':
        calls=[(j,work.spawn(j)) for j in jobs]
        target=LOCAL/'resume/profiles'/PROFILE;target.mkdir(parents=True,exist_ok=True)
        (target/'calls.json').write_text(json.dumps([dict(**j,call_id=c.object_id) for j,c in calls],indent=2)+'\n')
        for job,call in calls:
            result=call.get();print('COMPLETED',job['key'],result['updates'],flush=True)
    else:raise ValueError('unknown resume stage '+stage)
