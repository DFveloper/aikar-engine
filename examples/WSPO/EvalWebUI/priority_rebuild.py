import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from post_eval_rebuild import active, read, save

SOURCE=Path(__file__).resolve().parent


def snapshot(source,destination,target):
    manifest=read(source/'manifest.json')
    numbers=[item['number'] for item in manifest['vectors']]
    selected=manifest['vectors'][:numbers.index(target)+1]
    cases=manifest['cases']
    for vector in selected:
        directory=source/f"vector-{vector['number']:02d}"
        if read(directory/'summary.json',{}).get('total')!=len(cases):raise ValueError('Boundary vector is incomplete')
        for case in cases:
            row=read(directory/f"response-{case['key']}.json",{})
            if row.get('case_key')!=case['key'] or row.get('vector')!=vector['number'] or str(row.get('id'))!=str(case['sample']['id']):raise ValueError('Missing or mismatched boundary response')
    if destination.exists():raise FileExistsError('Boundary snapshot already exists')
    staging=destination.with_name(destination.name+'.pending')
    staging.mkdir()
    try:
        manifest['vectors']=selected
        manifest['selection']='Completed vectors through boundary '+str(target)
        save(staging/'manifest.json',manifest)
        for vector in selected:
            directory=source/f"vector-{vector['number']:02d}"
            output=staging/directory.name;output.mkdir()
            for case in cases:shutil.copy2(directory/f"response-{case['key']}.json",output/f"response-{case['key']}.json")
            shutil.copy2(directory/'summary.json',output/'summary.json')
        save(staging/'status.json',dict(status='complete',vectors_completed=len(selected),vectors_total=len(selected),boundary_vector=target))
        staging.replace(destination)
    except BaseException:
        shutil.rmtree(staging,ignore_errors=True)
        raise
    return manifest


def stop_process(pid,marker):
    if active(pid,marker):
        os.kill(pid,signal.SIGTERM)
        for _ in range(100):
            if not active(pid,marker):return
            time.sleep(.1)
        raise RuntimeError('Process did not exit: '+str(pid))


def pause_evaluator(evaluation,pid):
    marker=str(evaluation/'evaluate_wrong.py')
    if not active(pid,marker):return
    os.kill(pid,signal.SIGSTOP)
    try:
        children=[]
        for entry in Path('/proc').iterdir():
            if not entry.name.isdigit():continue
            try:
                fields=(entry/'stat').read_text().split(') ',1)[1].split()
                if int(fields[1])==pid:children.append(int(entry.name))
            except (OSError,ValueError,IndexError):continue
        for child in children:
            if active(child):os.kill(child,signal.SIGTERM)
        for _ in range(100):
            if not any(active(child) for child in children):break
            time.sleep(.1)
        else:raise RuntimeError('Evaluation server did not exit')
        os.kill(pid,signal.SIGTERM)
    finally:
        if active(pid,marker):os.kill(pid,signal.SIGCONT)
    for _ in range(100):
        if not active(pid,marker):return
        time.sleep(.1)
    raise RuntimeError('Evaluator did not exit')


def main(job,resume_generation=False):
    config=read(job/'priority-plan.json')
    evaluation=Path(config['evaluation']);target=config['target_vector']
    original_plan=read(job/'original-full-plan.json')
    def status(phase,**extra):
        value=dict(status=phase,pid=os.getpid(),updated_at=time.time(),evaluation=str(evaluation),target_vector=target,**extra)
        save(job/'status.json',value);print(json.dumps(value),flush=True)
    def run(command,log):
        with (job/log).open('a') as stream:subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT,check=True)
    try:
        if resume_generation:
            manifest=read(Path(config['snapshot'])/'manifest.json')
        else:
            status('waiting_for_current_vector')
            while not (evaluation/f'vector-{target:02d}/summary.json').exists():
                if not active(config['evaluator_pid'],str(evaluation/'evaluate_wrong.py')):raise RuntimeError('Evaluator exited before boundary completion')
                time.sleep(.1)
            status('pausing_at_boundary')
            pause_evaluator(evaluation,config['evaluator_pid'])
            stop_process(read(evaluation/'rescore-background.json',{}).get('pid'),str(SOURCE/'rescore.py'))
            frozen=Path(config['snapshot'])
            manifest=snapshot(evaluation,frozen,target)
            paused=read(evaluation/'status.json',{})
            paused.update(status='paused',vector=target,completed=len(manifest['cases']),total=len(manifest['cases']),vectors_completed=len(manifest['vectors']),vectors_total=len(original_plan['vectors']),pause_reason='Generate and evaluate the new vector first',priority_job=str(job))
            save(evaluation/'status.json',paused)
            plan=dict(original_plan,evaluation=str(frozen),vectors=[v['number'] for v in manifest['vectors']],vector_files=manifest['vectors'],artifact=config['artifact'],training_data='Cumulative curated data plus every completed evaluation through the current-vector boundary')
            plan['scoring_runs']=list(dict.fromkeys(original_plan['scoring_runs']+[str(frozen)]))
            save(job/'plan.json',plan)
            (job/'job.lock').unlink(missing_ok=True)
            status('final_scoring')
        command=[sys.executable,str(SOURCE/'post_eval_rebuild.py'),'--job',str(job)]
        if resume_generation:command.append('--resume-generation')
        run(command,'priority-build.log')
        build=read(job/'status.json')
        if build.get('status')!='complete':raise RuntimeError('Vector build did not complete')
        vector=Path(build['vector']);priority=Path(config['priority_evaluation'])
        priority.mkdir(exist_ok=True)
        priority_manifest=dict(manifest,vectors=[dict(number=config['new_vector_number'],path=str(vector),sha256=hashlib.sha256(vector.read_bytes()).hexdigest())],selection='Priority evaluation of the freshly generated vector on the same fixed 150 cases',note='Generated after vector '+str(target)+' completed; remaining original vectors stay paused')
        save(priority/'manifest.json',priority_manifest)
        shutil.copy2(evaluation/'evaluate_wrong.py',priority/'evaluate_wrong.py')
        status('evaluating_priority_vector',vector=str(vector),priority_evaluation=str(priority))
        with (priority/'evaluation.log').open('a') as stream:
            child=subprocess.Popen([sys.executable,'-u',str(priority/'evaluate_wrong.py')],stdout=stream,stderr=subprocess.STDOUT)
            save(priority/'background.json',dict(pid=child.pid))
            if child.wait()!=0:raise RuntimeError('Priority evaluation failed')
        run([sys.executable,str(SOURCE/'rescore.py'),str(priority)],'priority-scoring.log')
        result=read(priority/'best-vector.json')
        save(job/'priority-result.json',result)
        status('priority_complete',vector=str(vector),priority_evaluation=str(priority),result=result,remaining_evaluation='paused')
    except BaseException as error:
        status('failed',error=str(error));raise


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--job',type=Path,required=True)
    parser.add_argument('--resume-generation',action='store_true')
    args=parser.parse_args()
    main(args.job.resolve(),args.resume_generation)
