import importlib.util
import json
from pathlib import Path
import shutil
import tempfile
from curate_data import ROOT, RUN, OUTPUT


def install():
    runner=RUN.parents[1]/'run_musr.py'
    spec=importlib.util.spec_from_file_location('curated_input_validator',runner)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    expected=json.loads((OUTPUT/'curation.json').read_text())
    originals=[json.loads(line) for path in sorted(RUN.glob('round-*/rollouts.jsonl')) for line in path.read_text().splitlines() if line.strip()]
    with tempfile.TemporaryDirectory() as temporary:
        staging=Path(temporary)
        for source,target in [('quality-overrides.json','quality-overrides.json'),('extra-negative.jsonl','curation-extra-negative.jsonl'),('accepted-supplemental-positive.jsonl','supplemental-positive.jsonl')]:
            shutil.copy2(OUTPUT/source,staging/target)
        rows=module.apply_quality_overrides(originals,staging)
        positive=[row for row in rows if row['correct']]+module.load_supplemental_positives(staging)
        negative=[row for row in rows if not row['correct']]+module.load_curated_negatives(staging)
        assert len(positive)==expected['positive'] and len(negative)==expected['negative']
        for name in ['quality-overrides.json','curation-extra-negative.jsonl','supplemental-positive.jsonl']:
            target=RUN/name
            temporary_path=target.with_suffix(target.suffix+'.curation.tmp')
            shutil.copy2(staging/name,temporary_path)
            temporary_path.replace(target)
    destination=RUN/'curated'
    destination.mkdir(exist_ok=True)
    for path in OUTPUT.glob('*.jsonl'):
        if path.name not in ['positive.jsonl','negative.jsonl','extra-negative.jsonl','recovered-positive.jsonl','restored-positive.jsonl','accepted-supplemental-positive.jsonl']:continue
        temp=destination/(path.name+'.tmp')
        shutil.copy2(path,temp)
        temp.replace(destination/path.name)
    for name in ['curation.json','quality-overrides.json']:
        temp=destination/(name+'.tmp')
        shutil.copy2(OUTPUT/name,temp)
        temp.replace(destination/name)
    return dict(positive=len(positive),negative=len(negative),supplemental=len(module.load_supplemental_positives(RUN)))


if __name__=='__main__':print(json.dumps(install()))
