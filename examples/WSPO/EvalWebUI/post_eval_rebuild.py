import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import time

SOURCE=Path(__file__).resolve().parent
POLICY_FILES=['rebuild_pool.py','name_aliases.json','reasoning_score.py','cliche_policy.py','context_evidence.py','scoring.py','rescore.py','curate_data.py']


def read(path,default=None):
    try:return json.loads(path.read_text())
    except (OSError,ValueError):return default


def save(path,value):
    temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2))
    temporary.replace(path)


def active(pid,marker=None):
    if not pid:return False
    try:
        if marker and marker.encode() not in Path(f'/proc/{pid}/cmdline').read_bytes():return False
        return Path(f'/proc/{pid}/stat').read_text().split(') ',1)[1][0]!='Z'
    except OSError:return False


def complete(evaluation,plan):
    manifest=read(evaluation/'manifest.json',{})
    if [row['number'] for row in manifest.get('vectors',[])]!=plan['vectors']:raise ValueError('Scheduled vector selection changed')
    if [row['key'] for row in manifest.get('cases',[])]!=plan['case_keys']:raise ValueError('Scheduled sample selection changed')
    if plan.get('vector_files') is not None and manifest.get('vectors')!=plan['vector_files']:raise ValueError('Scheduled vector files changed')
    if plan.get('cases_sha256') is not None and hashlib.sha256(json.dumps(manifest.get('cases',[]),sort_keys=True,ensure_ascii=False).encode()).hexdigest()!=plan['cases_sha256']:raise ValueError('Scheduled case content changed')
    if manifest.get('data_sha256')!=plan['dataset_sha256']:raise ValueError('Scheduled dataset changed')
    if read(evaluation/'status.json',{}).get('status')!='complete':return False
    for number in plan['vectors']:
        directory=evaluation/f'vector-{number:02d}'
        summary=read(directory/'summary.json',{})
        if summary.get('total')!=len(plan['case_keys']):return False
        for key in plan['case_keys']:
            if not (directory/f'response-{key}.json').exists():return False
    return not active(read(evaluation/'background.json',{}).get('pid'),str(evaluation/'evaluate_wrong.py'))


def policy_hashes():
    return {name:hashlib.sha256((SOURCE/name).read_bytes()).hexdigest() for name in POLICY_FILES}


def validate_vector(path,reference):
    data=path.read_bytes()
    if len(data)<24:raise ValueError('Empty generated vector')
    magic,version,tensors,metadata=struct.unpack('<4sIQQ',data[:24])
    expected=struct.unpack('<4sIQQ',reference.read_bytes()[:24])
    if magic!=b'GGUF' or version not in [2,3] or tensors!=expected[2] or not tensors or not metadata:
        raise ValueError('Generated vector header does not match the reference structure')
    sys.path.insert(0,str(SOURCE.parents[2]/'gguf-py'))
    import numpy as np
    from gguf import GGUFReader
    actual=GGUFReader(str(path))
    baseline=GGUFReader(str(reference))
    expected_tensors={tensor.name:tensor for tensor in baseline.tensors}
    if set(expected_tensors)!={tensor.name for tensor in actual.tensors}:raise ValueError('Unexpected vector tensor names')
    nonzero=False
    for tensor in actual.tensors:
        expected_tensor=expected_tensors[tensor.name]
        if tensor.data.shape!=expected_tensor.data.shape or tensor.tensor_type!=expected_tensor.tensor_type:
            raise ValueError('Unexpected vector tensor shape or type')
        if not np.isfinite(tensor.data).all():raise ValueError('Non-finite vector values')
        nonzero=nonzero or bool(np.any(tensor.data))
    if not nonzero:raise ValueError('Generated vector is entirely zero')
    return dict(sha256=hashlib.sha256(data).hexdigest(),bytes=len(data),tensors=tensors,gguf_version=version)


def gpu_busy():
    result=subprocess.run(['nvidia-smi','--query-gpu=uuid,name','--format=csv,noheader'],capture_output=True,text=True,check=True,timeout=10)
    devices={line.split(',',1)[0].strip() for line in result.stdout.splitlines() if 'V100' in line}
    if len(devices)!=2:raise RuntimeError('Two V100 devices are required')
    result=subprocess.run(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_memory','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True,timeout=10)
    busy=[]
    for line in result.stdout.splitlines():
        fields=[part.strip() for part in line.split(',')]
        if len(fields)==3 and fields[0] in devices and fields[2].isdigit() and int(fields[2])>100:
            busy.append(dict(gpu=fields[0],pid=int(fields[1]),memory_mib=int(fields[2])))
    return busy


def generate(job, plan, status):
    frozen=read(job/'frozen-inputs.json')
    inputs=Path(frozen['directory'])
    report=read(inputs/'input-manifest.json')
    hashes=frozen['policy_sha256']
    if policy_hashes()!=hashes:raise ValueError('Scoring policy changed since inputs were frozen')
    for name in ('positive','negative'):
        expected=report['input_sha256'][name+'.txt']
        if expected and hashlib.sha256((inputs/(name+'.txt')).read_bytes()).hexdigest()!=expected:
            raise ValueError('Frozen training input changed: '+name)
    ranking=read(job/'final-ranking.json')
    artifact=Path(plan['artifact'])
    if (artifact/'control_vector.gguf').exists():raise FileExistsError('Generated vector already exists')
    while True:
        busy=gpu_busy()
        if not busy:break
        status('waiting_for_gpu',busy=busy)
        time.sleep(30)
    command=read(Path(plan['generator_template']))
    command[command.index('--positive-file')+1]=str(inputs/'positive.txt')
    command[command.index('--negative-file')+1]=str(inputs/'negative.txt')
    pending=artifact/'control_vector.pending.gguf'
    command[command.index('-o')+1]=str(pending)
    save(job/'generator-command.json',command)
    status('generating_vector',positive=report['positive'],negative=report['negative'],input_pairs=report['balanced_pairs'],best_evaluated_vector=ranking[0])
    with (artifact/'generator.log').open('w') as log:
        env=dict(os.environ,GGML_CUDA_P2P='1',GGML_CUDA_DISABLE_VOLTA_LAZY_KV='1')
        env.update(plan.get('generator_env',{}))
        subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True,env=env)
    validation=validate_vector(pending,Path(plan['reference_vector']))
    output=artifact/'control_vector.gguf'
    pending.replace(output)
    save(artifact/'build-manifest.json',dict(vector=str(output),validation=validation,inputs=report,policy_sha256=hashes,best_evaluated_vector=ranking[0],generator_command=command,completed_at=time.time()))
    status('complete',vector=str(output),validation=validation,positive=report['positive'],negative=report['negative'])


def main(job,resume_generation=False):
    plan=read(job/'plan.json')
    evaluation=Path(plan['evaluation'])
    artifact=Path(plan['artifact'])
    status_path=job/'status.json'
    lock=job/'job.lock'
    descriptor=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    os.write(descriptor,str(os.getpid()).encode());os.close(descriptor)
    def status(phase,**extra):
        value=dict(status=phase,pid=os.getpid(),updated_at=time.time(),evaluation=str(evaluation),artifact=str(artifact),**extra)
        save(status_path,value)
        print(json.dumps(value),flush=True)
    def run(command,log):
        save(job/(log+'.command.json'),command)
        with (job/log).open('a') as stream:
            subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT,check=True)
    try:
        if resume_generation:
            generate(job,plan,status)
            return
        while not complete(evaluation,plan):
            observed=read(evaluation/'status.json',{})
            if observed.get('status')=='failed':raise RuntimeError('Evaluation failed; vector build blocked until evaluation is repaired')
            status('waiting_for_evaluation',vectors_completed=observed.get('vectors_completed',0),vectors_total=len(plan['vectors']),current_vector=observed.get('vector'),current_completed=observed.get('completed'))
            time.sleep(30)
        while active(read(evaluation/'rescore-background.json',{}).get('pid'),str(SOURCE/'rescore.py')):
            status('waiting_for_score_watcher')
            time.sleep(10)
        if hashlib.sha256(Path(plan['dataset']).read_bytes()).hexdigest()!=plan['dataset_sha256']:raise ValueError('Dataset bytes changed')
        for vector in plan.get('vector_files',[]):
            if hashlib.sha256(Path(vector['path']).read_bytes()).hexdigest()!=vector['sha256']:raise ValueError('An evaluated source vector changed')
        artifact.mkdir(parents=True,exist_ok=True)
        if (artifact/'control_vector.gguf').exists():raise FileExistsError('Refusing to overwrite an existing generated vector')
        for attempt in range(1,4):
            hashes=policy_hashes()
            status('final_scoring',attempt=attempt,policy_sha256=hashes)
            for folder in plan['scoring_runs']:
                run([sys.executable,str(SOURCE/'rescore.py'),folder],f'final-scoring-attempt-{attempt}.log')
            legacy=[]
            for folder in plan.get('legacy_validation_runs',[]):
                directory=Path(folder)
                values=[read(path) for path in sorted(directory.glob('vector-*/summary.json'))]
                legacy.extend(values)
                if str(directory)!=plan.get('legacy_comparison'):
                    save(directory/'summary.json',values)
            if legacy and plan.get('legacy_comparison'):
                directory=Path(plan['legacy_comparison'])
                ordered=sorted(legacy,key=lambda item:(-item['correct'],item['completion_tokens']))
                save(directory/'ranking.json',ordered)
                save(directory/'best-vector.json',ordered[0])
                previous=read(directory/'status.json',{})
                previous['winner']=ordered[0]
                save(directory/'status.json',previous)
            for number in plan['vectors']:
                directory=evaluation/f'vector-{number:02d}'
                save(directory/'responses.json',[read(directory/f'response-{key}.json') for key in plan['case_keys']])
            run([sys.executable,str(SOURCE/'curate_data.py')],f'curation-attempt-{attempt}.log')
            run([sys.executable,str(SOURCE/'install_curation.py')],f'install-attempt-{attempt}.log')
            inputs=artifact/f'inputs-attempt-{attempt:02d}'
            status('freezing_training_inputs',attempt=attempt)
            run([sys.executable,str(SOURCE/'rebuild_pool.py'),'--evaluation',str(evaluation),'--base',plan['curated_base'],
                 '--output',str(inputs),'--dataset',plan['dataset']],f'pool-attempt-{attempt}.log')
            if policy_hashes()==hashes:break
        else:raise RuntimeError('Scoring rules changed repeatedly during finalization; generation blocked')
        ranking=read(evaluation/'ranking.json')
        save(job/'final-ranking.json',ranking)
        report=read(inputs/'input-manifest.json')
        save(job/'frozen-inputs.json',dict(directory=str(inputs),policy_sha256=hashes,**report))
        generate(job,plan,status)
    except Exception as error:
        status('failed',error=str(error))
        raise
    finally:
        lock.unlink(missing_ok=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--job',type=Path,required=True)
    parser.add_argument('--resume-generation',action='store_true')
    args=parser.parse_args()
    main(args.job.resolve(),args.resume_generation)
