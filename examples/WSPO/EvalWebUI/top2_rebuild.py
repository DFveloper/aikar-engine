import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from post_eval_rebuild import active, gpu_busy, read, save
from priority_rebuild import pause_evaluator

SOURCE=Path(__file__).resolve().parent


def merge_completed_runs(folders,destination):
    if destination.exists():raise FileExistsError('Combined evaluation already exists')
    manifest=None
    vectors=[]
    directories=[]
    for folder in folders:
        current=read(folder/'manifest.json')
        if manifest is None:manifest=current
        if current['cases']!=manifest['cases'] or current['data_sha256']!=manifest['data_sha256']:raise ValueError('Evaluation cases or dataset changed')
        for key in ['temperature','scale','sampling_seed','max_tokens','parallel','seed_rule']:
            if current.get(key)!=manifest.get(key):raise ValueError('Evaluation configuration differs: '+key)
        for vector in current['vectors']:
            if any(old['number']==vector['number'] for old in vectors):raise ValueError('Duplicate vector number')
            directory=folder/f"vector-{vector['number']:02d}"
            if read(directory/'summary.json',{}).get('total')!=len(manifest['cases']):raise ValueError('Incomplete evaluation')
            if hashlib.sha256(Path(vector['path']).read_bytes()).hexdigest()!=vector['sha256']:raise ValueError('Source vector changed')
            for case in manifest['cases']:
                row=read(directory/f"response-{case['key']}.json",{})
                if row.get('case_key')!=case['key'] or row.get('vector')!=vector['number'] or str(row.get('id'))!=str(case['sample']['id']):raise ValueError('Missing or mismatched response')
            vectors.append(vector);directories.append(directory)
    staging=destination.with_name(destination.name+'.pending')
    staging.mkdir()
    try:
        for directory in directories:
            target=staging/directory.name;target.mkdir()
            shutil.copy2(directory/'summary.json',target/'summary.json')
            for case in manifest['cases']:shutil.copy2(directory/f"response-{case['key']}.json",target/f"response-{case['key']}.json")
        manifest=dict(manifest,vectors=vectors,selection='All completed fixed-150 runs before the top-two rebuild')
        save(staging/'manifest.json',manifest)
        save(staging/'status.json',dict(status='complete',vectors_completed=len(vectors),vectors_total=len(vectors)))
        staging.replace(destination)
    except BaseException:
        shutil.rmtree(staging,ignore_errors=True);raise
    return manifest



def validate_candidates(manifest,config):
    if [item['number'] for item in manifest['vectors']]!=config['selected_vectors'] or len(manifest['vectors'])!=2:raise ValueError('Expected exactly the selected two candidates')
    digest=hashlib.sha256(json.dumps(manifest['cases'],sort_keys=True,ensure_ascii=False).encode()).hexdigest()
    if digest!=config['cases_sha256']:raise ValueError('Fixed evaluation cases changed')


def main(job):
    config=read(job/'pipeline-plan.json')
    candidates=Path(config['candidates']);new_evaluation=Path(config['new_evaluation'])
    def status(phase,**extra):
        value=dict(status=phase,pid=os.getpid(),updated_at=time.time(),evaluation=str(candidates),display_runs=[candidates.name,new_evaluation.name],**extra)
        save(job/'status.json',value);print(json.dumps(value),flush=True)
    def run(command,log):
        with (job/log).open('a') as stream:subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT,check=True)
    def evaluate(folder,phase):
        current=read(folder/'status.json',{})
        if current.get('status')=='complete':return
        status(phase,active_evaluation=str(folder))
        with (folder/'evaluation.log').open('a') as log:
            evaluator=subprocess.Popen([sys.executable,'-u',str(folder/'evaluate_wrong.py')],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
        save(folder/'background.json',dict(pid=evaluator.pid))
        watcher=None
        try:
            with (folder/'rescore.log').open('a') as log:
                watcher=subprocess.Popen([sys.executable,'-u',str(SOURCE/'rescore.py'),str(folder),'--watch'],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
            save(folder/'rescore-background.json',dict(pid=watcher.pid,sync_curation=False,auto_reload_policy=True))
            if evaluator.wait()!=0:raise RuntimeError('Evaluation failed: '+str(folder))
            if watcher.wait(timeout=60)!=0:raise RuntimeError('Live scorer failed')
            run([sys.executable,str(SOURCE/'rescore.py'),str(folder)],'final-evaluation-scoring.log')
        finally:
            if active(evaluator.pid,str(folder/'evaluate_wrong.py')):pause_evaluator(folder,evaluator.pid)
            if watcher and watcher.poll() is None:watcher.terminate();watcher.wait(timeout=10)
    try:
        validate_candidates(read(candidates/'manifest.json'),config)
        while gpu_busy():
            status('waiting_for_gpu');time.sleep(30)
        evaluate(candidates,'evaluating_candidates')
        validate_candidates(read(candidates/'manifest.json'),config)
        status('assembling_completed_evaluations')
        combined=Path(config['combined'])
        manifest=merge_completed_runs([Path(folder) for folder in config['completed_sources']]+[candidates],combined)
        plan=dict(config['build_template'],evaluation=str(combined),vectors=[v['number'] for v in manifest['vectors']],vector_files=manifest['vectors'],
            case_keys=[case['key'] for case in manifest['cases']],cases_sha256=hashlib.sha256(json.dumps(manifest['cases'],sort_keys=True,ensure_ascii=False).encode()).hexdigest(),artifact=config['artifact'])
        plan['scoring_runs']=list(dict.fromkeys(plan['scoring_runs']+[str(candidates),str(combined)]+config['completed_sources']))
        plan['training_data']='Cumulative production and curated data plus every completed fixed-150 response including vectors 19, 43 and 64; latest scoring and exact-text deduplication'
        save(job/'plan.json',plan)
        run([sys.executable,str(SOURCE/'post_eval_rebuild.py'),'--job',str(job)],'rebuild.log')
        build=read(job/'status.json',{})
        if build.get('status')!='complete':raise RuntimeError('Vector generation did not complete')
        vector=Path(build['vector'])
        new_manifest=dict(manifest,vectors=[dict(number=config['new_vector_number'],path=str(vector),sha256=hashlib.sha256(vector.read_bytes()).hexdigest())],selection='Latest rebuilt vector evaluated on the same fixed 150 cases')
        save(new_evaluation/'manifest.json',new_manifest)
        shutil.copy2(candidates/'evaluate_wrong.py',new_evaluation/'evaluate_wrong.py')
        evaluate(new_evaluation,'evaluating_new_vector')
        status('final_scoring',active_evaluation=str(new_evaluation))
        run([sys.executable,str(SOURCE/'curate_data.py')],'final-curation.log')
        run([sys.executable,str(SOURCE/'install_curation.py')],'final-install.log')
        result=read(new_evaluation/'best-vector.json')
        save(job/'new-vector-result.json',result)
        status('priority_complete',vector=str(vector),result=result,original_remaining_evaluation='paused')
    except BaseException as error:
        status('failed',error=str(error));raise


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--job',type=Path,required=True)
    main(parser.parse_args().job.resolve())
