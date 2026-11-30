import hashlib
import json
from pathlib import Path
from scoring import ANSWER_ONLY_VERSION, rescore_answer_only

TASKS=['murder_mysteries','object_placements','team_allocation']


def task_for_index(index):
    if not 0<=index<750:raise ValueError('Unexpected MuSR index')
    return TASKS[index//250]


def read_rows(path):
    return [json.loads(line) for line in path.read_bytes().decode('utf-8').split('\n') if line.strip()]


def payload(row):
    return tuple((row.get(key) or '').encode('utf-8') for key in ['rendered_prompt','reasoning','content'])


def generator_line(row):
    completion=('<|channel>thought\n'+row['reasoning']+'\n<channel|>' if row.get('reasoning') else '')+(row.get('content') or '')
    text=row['rendered_prompt']+completion+'<turn|>'
    return text.replace('\\','\\\\').replace('\n','\\n').replace('\r','\\r').replace('\t','\\t')


def sample_for(row,samples):
    identifier=str(row.get('source_id',row.get('id','')))
    if identifier not in samples and identifier.split(':',1)[0] in samples:identifier=identifier.split(':',1)[0]
    if identifier not in samples:raise ValueError('Unknown source sample: '+identifier)
    sample=samples[identifier]
    if sample.get('task') not in TASKS:raise ValueError('Missing canonical subject metadata')
    return sample


def rank_by_task(runs,cases):
    rankings={task:[] for task in TASKS}
    expected={case['key']:case['sample'] for case in cases}
    for run in runs:
        manifest=json.loads((run/'manifest.json').read_text())
        if manifest['cases']!=cases:raise ValueError('Fixed evaluation cases changed')
        for vector in manifest['vectors']:
            directory=run/f"vector-{vector['number']:02d}"
            summary=directory/'summary.json'
            if not summary.exists() or json.loads(summary.read_text()).get('total')!=len(cases):continue
            rows=[]
            for key,sample in expected.items():
                path=directory/f'response-{key}.json';row=json.loads(path.read_text())
                if row.get('case_key')!=key or row.get('vector')!=vector['number']:raise ValueError('Evaluation row identity changed')
                rows.append((sample,rescore_answer_only(row,sample),str(path)))
            for task in TASKS:
                subset=[(s,r,p) for s,r,p in rows if s['task']==task]
                rankings[task].append(dict(vector=vector,run=str(run),correct=sum(r['correct'] for _,r,_ in subset),total=len(subset),
                    ungradable=sum(not r['answer_gradable'] for _,r,_ in subset),tokens=sum(r.get('raw',{}).get('usage',{}).get('completion_tokens',0) for _,r,_ in subset)))
    for task in TASKS:
        rankings[task].sort(key=lambda row:(-row['correct'],row['tokens'],row['vector']['number']))
        if not rankings[task]:raise ValueError('No completed comparison for '+task)
    return rankings


def winner_seed(vector,supplemental):
    model=Path(vector['path'])
    if hashlib.sha256(model.read_bytes()).hexdigest()!=vector['sha256']:raise ValueError('Winning vector bytes changed')
    command_path=model.parent/'generator-command.json'
    if command_path.exists():command=json.loads(command_path.read_text())
    else:command=json.loads((model.parent/'build-manifest.json').read_text())['generator_command']
    paths=[Path(command[command.index(flag)+1]) for flag in ['--positive-file','--negative-file']]
    candidates=[]
    hashes={str(model):vector['sha256']}
    for path in paths:
        metadata=path.with_suffix('.jsonl')
        hashes[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
        if metadata.exists():candidates.extend(read_rows(metadata));hashes[str(metadata)]=hashlib.sha256(metadata.read_bytes()).hexdigest()
    candidates.extend(supplemental)
    lookup={}
    for row in candidates:
        if not row.get('rendered_prompt'):continue
        lookup.setdefault(generator_line(row),row)
    selected=[]
    for sign,path in zip(['positive','negative'],paths):
        for line in path.read_bytes().decode('utf-8').split('\n'):
            if not line:continue
            if line not in lookup:raise ValueError('Cannot reconstruct an actual winning-vector input: '+str(path))
            selected.append((lookup[line],dict(file=str(path),role='winner_seed',old_sign=sign)))
    for path,digest in hashes.items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=digest:raise ValueError('Winning-vector input changed')
    return selected,hashes


def prepare_subject(task,winner,seed,corpus,samples,output,hashes):
    if output.exists():raise FileExistsError(str(output))
    unique={};excluded=[]
    for row,origin in seed+[(row,origin) for row,origin in corpus if sample_for(row,samples)['task']==task]:
        sample=sample_for(row,samples);updated=rescore_answer_only(row,sample)
        if not updated['answer_gradable']:
            excluded.append(dict(id=sample['id'],origin=origin,reason='ungradable'));continue
        if not row.get('rendered_prompt') or not (row.get('reasoning') or row.get('content')):raise ValueError('Missing actual training text')
        updated.update(source_id=str(sample['id']),task=sample['task'])
        key=payload(updated)
        if key in unique:
            if unique[key]['correct']!=updated['correct']:raise ValueError('Exact training text has conflicting reference labels')
            unique[key]['origins'].append(origin)
        else:
            updated['origins']=[origin];unique[key]=updated
    positive=[r for r in unique.values() if r['correct']];negative=[r for r in unique.values() if not r['correct']]
    if not positive or not negative:raise ValueError('Both graded classes are required for '+task)
    output.mkdir(parents=True)
    pairs=max(len(positive),len(negative))
    for sign,rows in [('positive',positive),('negative',negative)]:
        (output/f'{sign}.jsonl').write_text(''.join(json.dumps(row,ensure_ascii=False)+'\n' for row in rows))
        with (output/f'{sign}.txt').open('w') as stream:
            for index in range(pairs):stream.write(generator_line(rows[index%len(rows)])+'\n')
    (output/'excluded.jsonl').write_text(''.join(json.dumps(row,ensure_ascii=False)+'\n' for row in excluded))
    report=dict(task=task,winner=winner,seed_records=len(seed),positive=len(positive),negative=len(negative),excluded_ungradable=len(excluded),balanced_pairs=pairs,
        grading_policy=ANSWER_ONLY_VERSION,seed_input_sha256=hashes,exact_byte_deduplication=True,source_tasks={t:sum(row['task']==t for row in unique.values()) for t in TASKS},
        input_sha256={name:hashlib.sha256((output/name).read_bytes()).hexdigest() for name in ['positive.jsonl','negative.jsonl','positive.txt','negative.txt']})
    (output/'input-manifest.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    return report


def compare_rows(cases,baseline,champions,experimental):
    details=[];by_task={}
    for case in cases:
        key=case['key'];sample=case['sample'];task=sample['task']
        b=rescore_answer_only(baseline[key],sample);c=rescore_answer_only(champions[task][key],sample);e=rescore_answer_only(experimental[key],sample)
        details.append(dict(key=key,id=sample['id'],task=task,baseline_correct=b['correct'],champion_correct=c['correct'],experimental_correct=e['correct'],
            baseline_tokens=b.get('raw',{}).get('usage',{}).get('completion_tokens',0),experimental_tokens=e.get('raw',{}).get('usage',{}).get('completion_tokens',0),ungradable=not e['answer_gradable']))
    def summarize(rows):
        total=len(rows);before=sum(r['baseline_correct'] for r in rows);after=sum(r['experimental_correct'] for r in rows);champion=sum(r['champion_correct'] for r in rows)
        return dict(total=total,baseline_correct=before,champion_correct=champion,experimental_correct=after,delta_vs_champions=after-champion,improved_vs_champions=after>champion,
            baseline_accuracy=before/total,experimental_accuracy=after/total,delta_correct=after-before,improved=after>before,
            gains=sum(not r['baseline_correct'] and r['experimental_correct'] for r in rows),losses=sum(r['baseline_correct'] and not r['experimental_correct'] for r in rows),
            ungradable=sum(r['ungradable'] for r in rows),baseline_tokens=sum(r['baseline_tokens'] for r in rows),experimental_tokens=sum(r['experimental_tokens'] for r in rows))
    for task in TASKS:by_task[task]=summarize([r for r in details if r['task']==task])
    return dict(overall=summarize(details),by_task=by_task,cases=details,scope='In-sample fixed-150 experiment; selection and training overlap this set, not evidence of held-out generalization')
