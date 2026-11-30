import json
from pathlib import Path
from scoring import rescore_response
from cliche_policy import VERSION as QUALITY_VERSION
from context_evidence import source_text

ROOT=Path(__file__).resolve().parents[3]
FOLDERS=['musr-vector-ab-20261122','musr-vector-19-27-20261122','musr-vector35-positive246-20261122','musr-vector-final-val-20261123','musr-wrong150-20261123']


def main():
    changes=[]
    option=[]
    restored=[]
    for folder in FOLDERS:
        root=ROOT/'experiments'/folder
        manifest=json.loads((root/'manifest.json').read_text())
        samples={str(case.get('sample',case)['id']):case.get('sample',case) for case in manifest.get('cases',manifest.get('samples',[]))}
        for path in sorted(root.glob('vector-*/response-*.json')):
            row=json.loads(path.read_text())
            updated=rescore_response(row,samples[str(row['id'])])
            record=dict(path=str(path),id=row['id'],vector=row.get('vector'),before_correct=row['correct'],after_correct=updated['correct'],
                before_rejected=bool(row.get('quality_rejection')),after_rejected=bool(updated.get('quality_rejection')),
                fallback=updated.get('reasoning_fallback'),exemptions=updated.get('quality_exemptions',[]),rejection=updated.get('quality_rejection'))
            if record['before_correct']!=record['after_correct'] or record['before_rejected']!=record['after_rejected']:changes.append(record)
            if record['before_rejected'] and not record['after_rejected']:restored.append(record)
            if updated.get('reasoning_fallback',{}).get('kind')=='option_assessment':option.append(record)
            assert rescore_response(updated,samples[str(row['id'])])==updated
            for exemption in updated.get('quality_exemptions',[]):
                for evidence in [exemption]+exemption.get('supporting_evidence',[]):
                    text=source_text(samples[str(row['id'])]) if evidence.get('source')=='context' else row['reasoning']
                    assert text[evidence['start']:evidence['end']]==evidence['match']
            if updated.get('quality_rejection'):
                finding=updated['quality_rejection']
                assert row['reasoning'][finding['start']:finding['end']]==finding['match']
    report=dict(changes=changes,restored=restored,option_recoveries=option,idempotence_checked=True)
    output=ROOT/'experiments/musr-data-curation-20261123'/f"policy-{QUALITY_VERSION.rsplit('-',1)[-1]}-audit.json"
    output.write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print(json.dumps(dict(changes=len(changes),restored=len(restored),option_recoveries=len(option),idempotence_checked=True)))


if __name__=='__main__':main()
