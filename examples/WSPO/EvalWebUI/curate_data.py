import hashlib
import json
from pathlib import Path
from cliche_policy import apply_cliche_policy, find_cliche

ROOT=Path(__file__).resolve().parents[3]
RUN=Path('/mnt/openwebui/AIKAR/Lumen-3.8-Pulsar/WSP-framework/runs/musr-heretic')
OUTPUT=ROOT/'experiments/musr-data-curation-20261123'
EVALUATIONS=['musr-vector-ab-20261122','musr-vector-19-27-20261122','musr-vector35-positive246-20261122','musr-vector-final-val-20261123','musr-wrong150-20261123','musr-priority-vector-20261123','musr-top2-20261124','musr-rebuilt65-20261124']


def fingerprint(row):
    return hashlib.sha256(json.dumps([row.get(key,'') for key in ['rendered_prompt','reasoning','content']],ensure_ascii=False).encode()).hexdigest()


def write_rows(path,rows):
    temporary=path.with_suffix('.jsonl.tmp')
    temporary.write_text(''.join(json.dumps(row,ensure_ascii=False)+'\n' for row in rows))
    temporary.replace(path)


def main():
    OUTPUT.mkdir(exist_ok=True)
    originals=[json.loads(line) for path in sorted(RUN.glob('round-*/rollouts.jsonl')) for line in path.read_text().splitlines() if line.strip()]
    by_id={row['id']:row for row in originals}
    overrides=[]
    positives=[]
    negatives=[]
    for row in originals:
        updated=apply_cliche_policy(row)
        if row['correct'] and not updated['correct']:
            overrides.append(dict(round=row['round'],id=row['id'],quality_rejection=updated['quality_rejection']))
        (positives if updated['correct'] else negatives).append(updated)
    supplementary=[json.loads(line) for line in (OUTPUT/'supplemental-source.jsonl').read_text().splitlines() if line.strip()]
    accepted_supplementary=[]
    history={}
    for name in ['curation-source-history.jsonl','extra-negative.jsonl']:
        path=OUTPUT/name
        if not path.exists():continue
        for line in path.read_text().splitlines():
            if not line.strip():continue
            record=json.loads(line)
            if record.get('source_file'):history[record['source_file']]=record
    write_rows(OUTPUT/'curation-source-history.jsonl',list(history.values()))
    prior_negative_sources=set(history)
    withdrawn=[]
    for row in supplementary:
        updated=apply_cliche_policy(row)
        (positives if updated['correct'] else negatives).append(updated)
        if not updated['correct']:withdrawn.append(updated)
        else:accepted_supplementary.append(updated)
    extras=list(withdrawn)
    seen={fingerprint(row) for row in negatives}
    positive_seen={fingerprint(row) for row in positives}
    recovered_added=[]
    rejected_evaluation=[]
    restored_added=[]
    for folder in EVALUATIONS:
        manifest=json.loads((ROOT/'experiments'/folder/'manifest.json').read_text())
        samples={str(case.get('sample',case)['id']):case.get('sample',case) for case in manifest.get('cases',manifest.get('samples',[]))}
        for path in sorted((ROOT/'experiments'/folder).glob('vector-*/response-*.json')):
            row=json.loads(path.read_text())
            if row.get('vector')==0:continue
            quality=find_cliche(row.get('reasoning',''),samples[str(row['id'])])
            was_positive=row.get('before_quality_review',{}).get('correct',row.get('correct')) is True
            recovery=row.get('reasoning_fallback',{})
            is_restored=str(path) in prior_negative_sources and row.get('correct') and not quality
            if not ((quality and was_positive) or (recovery.get('correct') and not quality) or is_restored):continue
            source_id=str(row['id'])
            original=by_id[source_id]
            training=dict(row,id=f"curation:{folder}:v{row['vector']}:{path.stem}",source_id=source_id,
                source='quality_rejected_evaluation' if quality else 'reasoning_fallback_recovery' if recovery else 'quality_review_restored',
                source_file=str(path),prompt=original['prompt'],rendered_prompt=original['rendered_prompt'])
            training=apply_cliche_policy(training)
            token=fingerprint(training)
            if quality:
                if token not in seen:
                    seen.add(token);negatives.append(training);extras.append(training);rejected_evaluation.append(training['id'])
            elif token not in positive_seen:
                positive_seen.add(token)
                positives.append(training);accepted_supplementary.append(training)
                (recovered_added if recovery else restored_added).append(training)
    assert not any(find_cliche(row.get('reasoning',''),row) for row in positives)
    assert all(row['correct'] for row in positives) and all(not row['correct'] for row in negatives)
    write_rows(OUTPUT/'positive.jsonl',positives)
    write_rows(OUTPUT/'negative.jsonl',negatives)
    write_rows(OUTPUT/'extra-negative.jsonl',extras)
    write_rows(OUTPUT/'recovered-positive.jsonl',recovered_added)
    write_rows(OUTPUT/'restored-positive.jsonl',restored_added)
    write_rows(OUTPUT/'accepted-supplemental-positive.jsonl',accepted_supplementary)
    (OUTPUT/'quality-overrides.json').write_text(json.dumps(overrides,ensure_ascii=False,indent=2))
    status=dict(positive=len(positives),negative=len(negatives),production_positive_to_negative=len(overrides),
        supplemental_positive_to_negative=len(withdrawn),evaluation_positive_to_negative=len(rejected_evaluation),
        recovered_positive_added=len(recovered_added),restored_positive_added=len(restored_added),withdrawn_supplemental_ids=[row['id'] for row in withdrawn],
        criterion='Reject detected unsupported answer-selection claims; allow other reasoning; require source evidence for weapon priority and false-belief templates; recover the last supported period-terminated answer, option verdict, object-location conclusion or user-approved final-review candidate',
        historical_vectors_regenerated=False)
    (OUTPUT/'curation.json').write_text(json.dumps(status,ensure_ascii=False,indent=2))
    print(json.dumps(status,ensure_ascii=False))


if __name__=='__main__':main()
