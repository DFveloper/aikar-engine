import concurrent.futures
import json
from pathlib import Path
import tempfile
import unittest
from rescore import Rescorer


class LiveRescoreTests(unittest.TestCase):
    def test_concurrent_live_and_final_rescoring_keep_recovery(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            sample=dict(id='600',task='team_allocation',kind='single',choices=['A','B'],labels=['1','2'],answer=1)
            (root/'manifest.json').write_text(json.dumps(dict(cases=[dict(sample=sample)],vectors=[dict(number=64)])))
            directory=root/'vector-64';directory.mkdir()
            path=directory/'response-r0051-q600.json'
            path.write_text(json.dumps(dict(id='600',task='team_allocation',correct=False,prediction=None,parse_failed=True,reasoning='Final decision: Option 2.',content='')))
            def update(_):return Rescorer(root).update()
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:results=list(pool.map(update,range(4)))
            row=json.loads(path.read_text())
            self.assertTrue(row['correct'])
            self.assertEqual(row['prediction'],1)
            self.assertEqual(row['reasoning_fallback']['match'],'Final decision: Option 2.')
            self.assertTrue(all(result['recovered_correct']==1 for result in results))
            self.assertTrue(row['original_score']['parse_failed'])

    def test_manifest_answer_only_mode_does_not_apply_quality_rejection(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            sample=dict(id='1',task='murder_mysteries',kind='single',choices=['A','B'],labels=['1','2'],answer=1)
            (root/'manifest.json').write_text(json.dumps(dict(cases=[dict(sample=sample)],vectors=[dict(number=1)],grading_mode='answer_only')))
            directory=root/'vector-01';directory.mkdir()
            path=directory/'response-1.json'
            path.write_text(json.dumps(dict(id='1',task='murder_mysteries',correct=False,prediction=None,parse_failed=True,reasoning='In mystery logic, a perfect citizen = a red herring. Final answer: 2.',content='')))
            Rescorer(root).update()
            row=json.loads(path.read_text())
            self.assertTrue(row['correct'])
            self.assertTrue(row['answer_gradable'])
            self.assertNotIn('quality_rejection',row)
            self.assertIn('answer-only',row['scoring_policy_version'])
