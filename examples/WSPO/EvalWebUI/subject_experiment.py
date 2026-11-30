import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from post_eval_rebuild import active, gpu_busy, read, save, validate_vector
from priority_rebuild import pause_evaluator
from subject_data import TASKS, compare_rows, prepare_subject, rank_by_task, read_rows, sample_for, winner_seed, task_for_index
from scoring import ANSWER_ONLY_VERSION, rescore_answer_only

SOURCE=Path(__file__).resolve().parent


def policy_hashes():
    return {name:hashlib.sha256((SOURCE/name).read_bytes()).hexdigest() for name in ['reasoning_score.py','scoring.py','name_aliases.json','subject_data.py','subject_experiment.py']}


def load_samples(dataset):
    sys.path.insert(0,str(dataset.parent))
    from eval_datasets import normalize_row
    rows=[normalize_row('musr',json.loads(line),index) for index,line in enumerate(line for line in dataset.read_text().split('\n') if line.strip())]
    if len(rows)!=750:raise ValueError('Unexpected MuSR dataset size')
    for index,row in enumerate(rows):row['task']=task_for_index(index)
    return {str(row['id']):row for row in rows}


def source_corpus(config,samples):
    rows=[];templates={}
    for path in sorted(Path(config['production_run']).glob('round-*/rollouts.jsonl')):
        for row in read_rows(path):
            identifier=str(sample_for(row,samples)['id']);templates[identifier]=row
            rows.append((row,dict(file=str(path),role='subject_pool')))
    supplemental=read_rows(Path(config['supplemental_source']))
    for row in supplemental:rows.append((row,dict(file=config['supplemental_source'],role='subject_pool')))
    for folder in config['corpus_evaluations']:
        for path in sorted(Path(folder).glob('vector-*/response-*.json')):
            row=read(path);sample=sample_for(row,samples);template=templates[str(sample['id'])]
            row=dict(row,source_id=str(sample['id']),prompt=template['prompt'],rendered_prompt=template['rendered_prompt'])
            rows.append((row,dict(file=str(path),role='subject_pool')))
    return rows,supplemental


def prepare(job,attempt,preflight=False):
    config=read(job/'experiment-plan.json');dataset=Path(config['dataset'])
    if hashlib.sha256(dataset.read_bytes()).hexdigest()!=config['dataset_sha256']:raise ValueError('Dataset changed')
    samples=load_samples(dataset);cases=read(Path(config['baseline65'])/'manifest.json')['cases']
    digest=hashlib.sha256(json.dumps(cases,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
    if digest!=config['cases_sha256']:raise ValueError('Fixed 150 cases changed')
    for case in cases:
        sample=samples[str(case['sample']['id'])]
        if any(sample.get(key)!=case['sample'].get(key) for key in ['task','question','choices','answer']):raise ValueError('Dataset and fixed-case metadata differ')
    hashes=policy_hashes()
    ranks=rank_by_task([Path(path) for path in config['comparison_runs']],cases)
    if not preflight and not any(row['vector']['number']==65 for row in ranks[TASKS[0]]):raise ValueError('Vector 65 is not complete')
    corpus,supplemental=source_corpus(config,samples)
    output=job/('preflight' if preflight else f'attempt-{attempt:02d}')
    if output.exists():raise FileExistsError(str(output))
    output.mkdir()
    reports={}
    for task in TASKS:
        winner=ranks[task][0];seed,seed_hashes=winner_seed(winner['vector'],supplemental)
        reports[task]=prepare_subject(task,winner,seed,corpus,samples,output/task,seed_hashes)
    if policy_hashes()!=hashes:raise RuntimeError('Answer grading changed during preparation')
    manifest=dict(attempt=attempt,directory=str(output),policy_sha256=hashes,grading_policy=ANSWER_ONLY_VERSION,winners={task:ranks[task][0] for task in TASKS},rankings=ranks,subjects=reports,
        experiment=True,selection_criterion='Highest task correctness under answer-only grading; ties use lowest task completion-token total',ungradable_training='excluded from both classes',seed_policy='Preserve the winning vector actual input corpus and add current subject-specific records')
    save(output/'manifest.json',manifest)
    if not preflight:
        snapshot_baselines(config,cases,samples)
        save(job/'frozen-inputs.json',manifest)
    print(json.dumps(dict(preflight=preflight,winners={task:ranks[task][0]['vector']['number'] for task in TASKS},classes={task:{key:reports[task][key] for key in ['positive','negative','excluded_ungradable','seed_records']} for task in TASKS})),flush=True)
    return manifest


def snapshot_baselines(config,cases,samples):
    destination=Path(config['baseline_snapshot'])
    if destination.exists():shutil.rmtree(destination)
    destination.mkdir()
    vectors=[]
    template=read(Path(config['baseline65'])/'manifest.json')
    for folder in config['comparison_runs']:
        run=Path(folder);manifest=read(run/'manifest.json')
        for vector in manifest['vectors']:
            directory=run/f"vector-{vector['number']:02d}"
            if read(directory/'summary.json',{}).get('total')!=len(cases):continue
            if any(v['number']==vector['number'] for v in vectors):raise ValueError('Duplicate complete vector identity')
            target=destination/directory.name;target.mkdir()
            for case in cases:
                row=rescore_answer_only(read(directory/f"response-{case['key']}.json"),case['sample'])
                save(target/f"response-{case['key']}.json",row)
            save(target/'summary.json',read(directory/'summary.json'))
            vectors.append(vector)
    save(destination/'manifest.json',dict(template,vectors=vectors,grading_mode='answer_only',experiment=True))
    save(destination/'status.json',dict(status='complete',vectors_completed=len(vectors),vectors_total=len(vectors)))
    from rescore import Rescorer
    Rescorer(destination).update()


def report(job):
    config=read(job/'experiment-plan.json');frozen=read(job/'frozen-inputs.json')
    baseline=Path(config['baseline65']);evaluation=Path(config['evaluation']);cases=read(baseline/'manifest.json')['cases']
    base={case['key']:read(baseline/'vector-65'/f"response-{case['key']}.json") for case in cases}
    champions={};experimental={}
    for task in TASKS:
        winner=frozen['winners'][task];directory=Path(winner['run'])/f"vector-{winner['vector']['number']:02d}"
        champions[task]={case['key']:read(directory/f"response-{case['key']}.json") for case in cases if case['sample']['task']==task}
    manifest=read(evaluation/'manifest.json')
    for vector in manifest['vectors']:
        directory=evaluation/f"vector-{vector['number']:02d}"
        for case in cases:
            if case['sample']['task']==vector['task']:experimental[case['key']]=read(directory/f"response-{case['key']}.json")
    if any(row is None for row in experimental.values()) or len(experimental)!=len(cases):raise ValueError('Subject evaluation incomplete')
    from rescore import Rescorer
    Rescorer(Path(config['baseline_snapshot'])).update()
    result=compare_rows(cases,base,champions,experimental)
    result.update(winners=frozen['winners'],training_policy=frozen['grading_policy'],evaluation_policy=ANSWER_ONLY_VERSION,training_policy_sha256=frozen['policy_sha256'],evaluation_policy_sha256=policy_hashes())
    save(job/'comparison.json',result)
    overall=result['overall']
    lines=['# Subject-vector experiment','',f"Fixed cases: {overall['total']}",f"Vector 65: {overall['baseline_correct']}/{overall['total']}",f"Existing task winners: {overall['champion_correct']}/{overall['total']}",f"New subject routing: {overall['experimental_correct']}/{overall['total']}",f"Delta versus 65: {overall['delta_correct']:+d}",f"Delta versus existing task winners: {overall['delta_vs_champions']:+d}",f"Gains/losses: {overall['gains']}/{overall['losses']}",'',result['scope'],'']
    for task,values in result['by_task'].items():lines.append(f"- {task}: baseline {values['baseline_correct']}/{values['total']}, previous winner {values['champion_correct']}/{values['total']}, experiment {values['experimental_correct']}/{values['total']}")
    (job/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    return result


def main(job):
    config=read(job/'experiment-plan.json');evaluation=Path(config['evaluation'])
    def status(phase,**extra):
        value=dict(status=phase,pid=os.getpid(),updated_at=time.time(),evaluation=str(evaluation),display_runs=[evaluation.name,Path(config['baseline_snapshot']).name],**extra)
        save(job/'status.json',value);print(json.dumps(value),flush=True)
    def run(command,log):
        with (job/log).open('a') as stream:subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT,check=True)
    try:
        while read(Path(config['dependency_job'])/'status.json',{}).get('status')!='priority_complete':
            dependency=read(Path(config['dependency_job'])/'status.json',{})
            if dependency.get('status')=='failed':raise RuntimeError('Vector 65 pipeline failed')
            status('waiting_for_vector65',dependency=dependency.get('status'));time.sleep(10)
        for attempt in range(1,4):
            status('selecting_subject_winners',attempt=attempt)
            before=policy_hashes()
            try:run([sys.executable,str(SOURCE/'subject_experiment.py'),'--job',str(job),'--prepare','--attempt',str(attempt)],'prepare.log')
            except subprocess.CalledProcessError:
                if policy_hashes()!=before:continue
                raise
            frozen=read(job/'frozen-inputs.json');vectors=[]
            for task in TASKS:
                if policy_hashes()!=frozen['policy_sha256']:break
                while gpu_busy():status('waiting_for_gpu',task=task);time.sleep(30)
                inputs=Path(frozen['directory'])/task
                for name,digest in frozen['subjects'][task]['input_sha256'].items():
                    if hashlib.sha256((inputs/name).read_bytes()).hexdigest()!=digest:raise ValueError('Frozen subject input changed')
                artifact=Path(config['artifact'])/f'attempt-{attempt:02d}'/task;artifact.mkdir(parents=True)
                command=read(Path(config['generator_template']))
                for flag,value in [('--positive-file',str(inputs/'positive.txt')),('--negative-file',str(inputs/'negative.txt')),('-o',str(artifact/'control_vector.pending.gguf'))]:command[command.index(flag)+1]=value
                save(artifact/'generator-command.json',command)
                status('generating_subject_vector',task=task,attempt=attempt,winner=frozen['winners'][task]['vector']['number'])
                with (artifact/'generator.log').open('w') as log:
                    subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True,env=dict(os.environ,GGML_CUDA_P2P='1',GGML_CUDA_DISABLE_VOLTA_LAZY_KV='1'))
                pending=artifact/'control_vector.pending.gguf';validation=validate_vector(pending,Path(config['reference_vector']));output=artifact/'control_vector.gguf';pending.replace(output)
                save(artifact/'build-manifest.json',dict(generator_command=command,inputs=frozen['subjects'][task],validation=validation,policy_sha256=frozen['policy_sha256']))
                vectors.append(dict(number=config['vector_numbers'][task],task=task,path=str(output),sha256=validation['sha256']))
            if len(vectors)==3 and policy_hashes()==frozen['policy_sha256']:break
            status('policy_changed_retrying',attempt=attempt)
        else:raise RuntimeError('Answer grading changed repeatedly during generation')
        template=read(Path(config['baseline65'])/'manifest.json')
        save(evaluation/'manifest.json',dict(template,vectors=vectors,grading_mode='answer_only',routing=True,experiment=True,selection='Apply each subject vector only to its task on the same fixed 150 cases'))
        status('evaluating_subject_vectors')
        with (evaluation/'evaluation.log').open('a') as log:
            child=subprocess.Popen([sys.executable,'-u',str(evaluation/'evaluate_wrong.py')],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
        save(evaluation/'background.json',dict(pid=child.pid))
        watcher=None
        try:
            with (evaluation/'rescore.log').open('a') as log:watcher=subprocess.Popen([sys.executable,'-u',str(SOURCE/'rescore.py'),str(evaluation),'--watch'],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
            save(evaluation/'rescore-background.json',dict(pid=watcher.pid,sync_curation=False,auto_reload_policy=True))
            if child.wait()!=0:raise RuntimeError('Subject-routed evaluation failed')
            if watcher.wait(timeout=60)!=0:raise RuntimeError('Subject live scorer failed')
        finally:
            if active(child.pid,str(evaluation/'evaluate_wrong.py')):pause_evaluator(evaluation,child.pid)
            if watcher and watcher.poll() is None:watcher.terminate();watcher.wait(timeout=10)
        run([sys.executable,str(SOURCE/'rescore.py'),str(evaluation)],'final-scoring.log')
        run([sys.executable,str(SOURCE/'subject_experiment.py'),'--job',str(job),'--report'],'comparison.log')
        result=read(job/'comparison.json');status('experiment_complete',result=result['overall'],by_task=result['by_task'])
    except BaseException as error:status('failed',error=str(error));raise


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--job',type=Path,required=True);parser.add_argument('--prepare',action='store_true');parser.add_argument('--preflight',action='store_true');parser.add_argument('--report',action='store_true');parser.add_argument('--attempt',type=int,default=1)
    args=parser.parse_args();job=args.job.resolve()
    if args.prepare or args.preflight:prepare(job,args.attempt,args.preflight)
    elif args.report:report(job)
    else:main(job)
