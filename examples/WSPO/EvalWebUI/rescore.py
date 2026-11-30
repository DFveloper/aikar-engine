import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import os
import sys
import json
from pathlib import Path
import time
from scoring import VERSION, ANSWER_ONLY_VERSION, rescore_response, rescore_answer_only


def read(path, default=None):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return default


def save(path, value):
    temporary = path.with_suffix(path.suffix+'.rescore.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2))
    temporary.replace(path)


@contextmanager
def scoring_lock(run):
    with (run/'rescore.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        try:yield
        finally:fcntl.flock(lock,fcntl.LOCK_UN)


def policy_fingerprint():
    source=Path(__file__).resolve().parent
    names=['rescore.py','reasoning_score.py','cliche_policy.py','context_evidence.py','scoring.py','name_aliases.json']
    return tuple(hashlib.sha256((source/name).read_bytes()).hexdigest() for name in names)


class Rescorer:
    def __init__(self, run):
        self.run = run
        self.cache = {}
        with scoring_lock(run):
            manifest = read(run/'manifest.json')
            self.answer_only=manifest.get('grading_mode')=='answer_only'
            self.completion_required=manifest.get('resume_truncated',False)
            self.version=ANSWER_ONLY_VERSION if self.answer_only else VERSION
            self.samples = {str(case.get('sample',case)['id']):case.get('sample',case) for case in manifest.get('cases',manifest.get('samples',[]))}
            manifest['scoring_policy'] = dict(version=self.version, mode='answer_only' if self.answer_only else 'quality_filtered', apply_only_on='final answer parse failure',
                selection='Last period-terminated explicit answer or favorable option assessment; preserve strict score and apply evidence-aware quality exceptions')
            save(run/'manifest.json',manifest)

    def update(self):
        with scoring_lock(self.run):return self._update()

    def _update(self):
        recovered = 0
        recovered_correct = 0
        summaries = []
        for directory in sorted(self.run.glob('vector-*')):
            rows = []
            for path in directory.glob('response-*.json'):
                stamp = path.stat().st_mtime_ns
                cached = self.cache.get(path)
                if cached and cached[0] == stamp:
                    item = cached[1]
                else:
                    row = read(path)
                    if row is None: continue
                    if self.completion_required:row=dict(row,completion_required=True)
                    updated = (rescore_answer_only if self.answer_only else rescore_response)(row,self.samples[str(row['id'])])
                    if updated != row:
                        if path.stat().st_mtime_ns != stamp: continue
                        save(path,updated)
                        stamp = path.stat().st_mtime_ns
                    fallback = updated.get('reasoning_fallback')
                    unfiltered=updated.get('before_quality_review',{}).get('correct',updated.get('label_correct',updated['correct'])) if updated.get('quality_rejection') else updated['correct']
                    item = dict(ungradable=updated.get('answer_gradable') is False,unfiltered_correct=unfiltered is True,id=updated['id'],task=updated['task'],correct=updated['correct'],parse_failed=updated.get('parse_failed',False),
                        strict_correct=updated.get('original_score',{}).get('correct',updated.get('before_quality_review',{}).get('correct',updated['correct'])),
                        recovered=bool(fallback),recovered_correct=bool(fallback and updated['correct']), quality_rejected=bool(updated.get('quality_rejection')))
                    self.cache[path] = (stamp,item)
                rows.append(item)
            recovered += sum(row['recovered'] for row in rows)
            recovered_correct += sum(row['recovered_correct'] for row in rows)
            summary_path = directory/'summary.json'
            summary = read(summary_path)
            if summary and len(rows)==summary['total']:
                corrected = dict(summary,ungradable=sum(row['ungradable'] for row in rows),correct=sum(row['correct'] for row in rows),
                    accuracy=sum(row['correct'] for row in rows)/len(rows),
                    unfiltered_correct=sum(row['unfiltered_correct'] for row in rows),
                    unfiltered_accuracy=sum(row['unfiltered_correct'] for row in rows)/len(rows),
                    quality_rejected_correct=sum(row['quality_rejected'] and row['unfiltered_correct'] for row in rows),
                    strict_correct=sum(row['strict_correct'] for row in rows),
                    parse_failed=sum(row['parse_failed'] for row in rows),
                    reasoning_recovered=sum(row['recovered'] for row in rows),
                    reasoning_recovered_correct=sum(row['recovered_correct'] for row in rows),quality_rejected=sum(row['quality_rejected'] for row in rows),scoring_policy=self.version)
                corrected['by_task'] = {task:sum(row['correct'] for row in rows if row['task']==task) for task in summary.get('by_task',{})}
                unique={row['id']:row for row in rows}
                corrected['unique_correct']=sum(row['correct'] for row in unique.values())
                if corrected != summary: save(summary_path,corrected)
                summaries.append(corrected)
        if summaries:
            ranking=sorted(summaries,key=lambda row:(-row['correct'],row['completion_tokens']))
            for name,value in [('ranking.json',ranking),('best-vector.json',ranking[0])]:
                if read(self.run/name)!=value: save(self.run/name,value)
        run_status=read(self.run/'status.json',{})
        if summaries and run_status.get('status')=='complete' and run_status.get('winner')!=ranking[0]:
            run_status['winner']=ranking[0]
            run_status['scoring_policy']=self.version
            save(self.run/'status.json',run_status)
        status=dict(version=self.version,recovered=recovered,recovered_correct=recovered_correct,completed_vectors=len(summaries),updated_at=time.time())
        save(self.run/'rescore-status.json',status)
        return status


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('run',type=Path)
    parser.add_argument('--watch',action='store_true')
    parser.add_argument('--sync-curation',action='store_true')
    args=parser.parse_args()
    scorer=Rescorer(args.run.resolve())
    finished=0
    fingerprint=policy_fingerprint() if args.watch else None
    while True:
        if args.watch and policy_fingerprint()!=fingerprint:
            os.execv(sys.executable,[sys.executable]+sys.argv)
        result=scorer.update()
        print(json.dumps(result),flush=True)
        if args.sync_curation:
            signature=[VERSION,[[path.parent.name,json.loads(path.read_text()).get('correct')] for path in sorted(args.run.glob('vector-*/summary.json'))]]
            marker=args.run/'curation-sync.json'
            if read(marker,{}).get('signature')!=signature:
                from curate_data import main as curate
                from install_curation import install
                curate()
                installed=install()
                save(marker,dict(signature=signature,installed=installed,updated_at=time.time()))
        finished=finished+1 if read(args.run/'status.json',{}).get('status')=='complete' else 0
        if not args.watch or finished>=2:break
        time.sleep(10)
