import argparse
import hashlib
import json
from pathlib import Path
import sys
from scoring import VERSION, rescore_response


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def build_pool(evaluation,base,output,samples):
    manifest=json.loads((evaluation/'manifest.json').read_text())
    cases=manifest['cases']
    expected={case['key']:case for case in cases}
    if len(expected)!=len(cases):raise ValueError('Duplicate evaluation case key')
    sources=[]
    for vector in manifest['vectors']:
        directory=evaluation/f"vector-{vector['number']:02d}"
        summary=json.loads((directory/'summary.json').read_text())
        if summary['total']!=len(cases):raise ValueError('Incomplete vector summary')
        for key in expected:
            path=directory/f'response-{key}.json'
            row=json.loads(path.read_text())
            if row['case_key']!=key or row['vector']!=vector['number'] or str(row['id'])!=str(expected[key]['sample']['id']):
                raise ValueError('Evaluation response does not match manifest')
            sources.append((path,row))
    base_files=[base/'positive.jsonl',base/'negative.jsonl']
    source_hashes={str(path):file_hash(path) for path in base_files}
    base_rows=[row for path in base_files for row in read_rows(path)]
    templates={str(row.get('source_id',row['id'])):row for row in base_rows if row.get('rendered_prompt')}
    unique={}
    counts=dict(base_records=len(base_rows),evaluation_records=len(sources),duplicates=0)

    def add(row,source):
        source_id=str(row.get('source_id',row['id']))
        sample=samples[source_id]
        updated=rescore_response(row,sample)
        template=templates[source_id]
        updated.update(source_id=source_id,prompt=template['prompt'],rendered_prompt=template['rendered_prompt'],answer=sample['answer'])
        if not updated['rendered_prompt'] or not (updated.get('reasoning') or updated.get('content')):
            raise ValueError('Training response has no completion text')
        fingerprint=hashlib.sha256(json.dumps([updated.get(key,'') for key in ['rendered_prompt','reasoning','content']],ensure_ascii=False).encode()).hexdigest()
        origin=dict(file=str(source),id=row['id'],vector=row.get('vector'),correct=updated['correct'])
        if fingerprint in unique:
            if any(updated.get(key,'').encode('utf-8')!=unique[fingerprint].get(key,'').encode('utf-8') for key in ['rendered_prompt','reasoning','content']):raise ValueError('Fingerprint collision between distinct training text bytes')
            if unique[fingerprint]['correct']!=updated['correct']:raise ValueError('Identical training text has conflicting scores')
            unique[fingerprint]['origins'].append(origin)
            counts['duplicates']+=1
            return
        updated.update(id='post-eval:'+fingerprint,training_text_sha256=fingerprint,origins=[origin])
        unique[fingerprint]=updated

    for row in base_rows:add(row,base)
    for path,row in sources:add(row,path)
    if source_hashes!={str(path):file_hash(path) for path in base_files}:raise RuntimeError('Base data changed during snapshot')
    positive=[row for row in unique.values() if row['correct']]
    negative=[row for row in unique.values() if not row['correct']]
    if not positive or not negative:raise ValueError('Both classes are required')
    output.mkdir(parents=True,exist_ok=False)
    pair_count=max(len(positive),len(negative))
    for name,rows in [('positive',positive),('negative',negative)]:
        (output/f'{name}.jsonl').write_text(''.join(json.dumps(row,ensure_ascii=False)+'\n' for row in rows))
        with (output/f'{name}.txt').open('w') as stream:
            for index in range(pair_count):
                row=rows[index%len(rows)]
                completion=('<|channel>thought\n'+row['reasoning']+'\n<channel|>' if row.get('reasoning') else '')+row.get('content','')
                text=row['rendered_prompt']+completion+'<turn|>'
                stream.write(text.replace('\\','\\\\').replace('\n','\\n').replace('\r','\\r').replace('\t','\\t')+'\n')
    report=dict(deduplication='Exact UTF-8 bytes of prompt, reasoning and response; differing bytes block hash-based removal',**counts,positive=len(positive),negative=len(negative),balanced_pairs=pair_count,scoring_policy=VERSION,
        base_sha256=source_hashes,evaluation_manifest=str(evaluation/'manifest.json'),vectors=len(manifest['vectors']),cases=len(cases),
        input_sha256={name:file_hash(output/name) for name in ['positive.jsonl','negative.jsonl','positive.txt','negative.txt']})
    (output/'input-manifest.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--evaluation',type=Path,required=True)
    parser.add_argument('--base',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--dataset',type=Path,required=True)
    args=parser.parse_args()
    sys.path.insert(0,str(args.dataset.parent))
    from eval_datasets import normalize_row
    samples={}
    for index,line in enumerate(args.dataset.read_text().splitlines()):
        if line.strip():
            row=normalize_row('musr',json.loads(line),index)
            samples[str(row['id'])]=row
    print(json.dumps(build_pool(args.evaluation,args.base,args.output,samples),ensure_ascii=False),flush=True)
