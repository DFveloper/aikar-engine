import json
import hashlib
import shutil
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from rebuild_pool import build_pool
from post_eval_rebuild import complete, validate_vector
from priority_rebuild import snapshot
from top2_rebuild import merge_completed_runs, validate_candidates


class RebuildTests(unittest.TestCase):
    def setup_case(self,root,correct=True):
        evaluation=root/'evaluation';evaluation.mkdir()
        sample=dict(id='1',kind='single',question='Question',choices=['A','B'],labels=['1','2'],answer=0)
        manifest=dict(cases=[dict(key='r1-q1',sample=sample)],vectors=[dict(number=27)],data_sha256='dataset')
        (evaluation/'manifest.json').write_text(json.dumps(manifest))
        directory=evaluation/'vector-27';directory.mkdir()
        (directory/'summary.json').write_text(json.dumps(dict(total=1,correct=99)))
        row=dict(id='1',case_key='r1-q1',vector=27,correct=correct,prediction=0,parse_failed=False,reasoning='Concrete reasoning.',content='Answer: 1.')
        (directory/'response-r1-q1.json').write_text(json.dumps(row))
        base=root/'base';base.mkdir()
        positive=dict(id='1',correct=True,prediction=0,parse_failed=False,prompt='Question',rendered_prompt='<bos>Question\n',reasoning='Concrete reasoning.',content='Answer: 1.')
        negative=dict(id='2',correct=False,prediction=1,parse_failed=False,prompt='Question two',rendered_prompt='<bos>Other\n',reasoning='Other reasoning.',content='Answer: 2.')
        (base/'positive.jsonl').write_text(json.dumps(positive)+'\n')
        (base/'negative.jsonl').write_text(json.dumps(negative)+'\n')
        return evaluation,base,dict(sample=sample),{'1':sample,'2':dict(sample,id='2')}

    def test_all_eval_responses_are_included_and_duplicates_removed(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);evaluation,base,_,samples=self.setup_case(root)
            report=build_pool(evaluation,base,root/'output',samples)
            self.assertEqual(report['evaluation_records'],1)
            self.assertEqual(report['duplicates'],1)
            self.assertEqual((report['positive'],report['negative']),(1,1))
            self.assertEqual(len((root/'output/positive.txt').read_text().splitlines()),1)
            self.assertNotIn('\n', (root/'output/positive.txt').read_text().splitlines()[0])

    def test_hash_collision_never_removes_different_bytes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);evaluation,base,_,samples=self.setup_case(root)
            with patch('rebuild_pool.hashlib.sha256') as digest:
                digest.return_value.hexdigest.return_value='same-hash'
                with self.assertRaisesRegex(ValueError,'distinct training text bytes'):build_pool(evaluation,base,root/'output',samples)
            self.assertFalse((root/'output').exists())

    def test_missing_response_blocks_the_build(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);evaluation,base,_,samples=self.setup_case(root)
            (evaluation/'vector-27/response-r1-q1.json').unlink()
            with self.assertRaises(FileNotFoundError):build_pool(evaluation,base,root/'output',samples)
            self.assertFalse((root/'output').exists())

    def test_conflicting_duplicate_scores_are_not_silently_selected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);evaluation,base,_,samples=self.setup_case(root,False)
            with self.assertRaisesRegex(ValueError,'conflicting'):build_pool(evaluation,base,root/'output',samples)

    def test_complete_status_alone_cannot_start_generation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);evaluation,_,_,_=self.setup_case(root)
            plan=dict(vectors=[27],case_keys=['r1-q1'],dataset_sha256='dataset')
            self.assertFalse(complete(evaluation,plan))
            (evaluation/'status.json').write_text(json.dumps(dict(status='complete')))
            self.assertTrue(complete(evaluation,plan))
            (evaluation/'vector-27/response-r1-q1.json').unlink()
            self.assertFalse(complete(evaluation,plan))

    def test_boundary_snapshot_keeps_completed_prefix_and_exact_cases(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);evaluation,_,_,_=self.setup_case(root)
            manifest=json.loads((evaluation/'manifest.json').read_text())
            manifest['vectors'].append(dict(number=35))
            (evaluation/'manifest.json').write_text(json.dumps(manifest))
            result=snapshot(evaluation,root/'snapshot',27)
            self.assertEqual([v['number'] for v in result['vectors']],[27])
            self.assertEqual(result['cases'],manifest['cases'])
            self.assertEqual(json.loads((evaluation/'manifest.json').read_text()),manifest)
            self.assertEqual((root/'snapshot/vector-27/response-r1-q1.json').read_bytes(),(evaluation/'vector-27/response-r1-q1.json').read_bytes())
            self.assertFalse((root/'snapshot/vector-35').exists())

    def test_incomplete_boundary_or_mismatched_response_blocks_snapshot(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);evaluation,_,_,_=self.setup_case(root)
            path=evaluation/'vector-27/response-r1-q1.json'
            row=json.loads(path.read_text());row['vector']=35;path.write_text(json.dumps(row))
            with self.assertRaisesRegex(ValueError,'mismatched'):snapshot(evaluation,root/'snapshot',27)
            self.assertFalse((root/'snapshot').exists())
            (evaluation/'vector-27/summary.json').unlink()
            with self.assertRaisesRegex(ValueError,'incomplete'):snapshot(evaluation,root/'snapshot',27)

    def test_combined_snapshot_contains_all_completed_vectors(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);evaluation,_,_,_=self.setup_case(root)
            model=root/'vector.gguf';model.write_bytes(b'vector')
            manifest=json.loads((evaluation/'manifest.json').read_text())
            manifest['vectors']=[dict(number=27,path=str(model),sha256=hashlib.sha256(model.read_bytes()).hexdigest())]
            (evaluation/'manifest.json').write_text(json.dumps(manifest))
            second=root/'second';shutil.copytree(evaluation,second)
            changed=dict(manifest,vectors=[dict(manifest['vectors'][0],number=35)])
            (second/'manifest.json').write_text(json.dumps(changed))
            (second/'vector-27').rename(second/'vector-35')
            response=second/'vector-35/response-r1-q1.json'
            row=json.loads(response.read_text());row['vector']=35;response.write_text(json.dumps(row))
            merged=merge_completed_runs([evaluation,second],root/'combined')
            self.assertEqual([v['number'] for v in merged['vectors']],[27,35])
            self.assertEqual(merged['cases'],manifest['cases'])
            self.assertTrue((root/'combined/vector-35/response-r1-q1.json').exists())
            response.unlink()
            with self.assertRaisesRegex(ValueError,'Missing'):merge_completed_runs([evaluation,second],root/'blocked')
            self.assertFalse((root/'blocked').exists())

    def test_exact_two_candidate_and_case_guards(self):
        manifest=dict(vectors=[dict(number=19),dict(number=43)],cases=[dict(key='one')])
        config=dict(selected_vectors=[19,43],cases_sha256=hashlib.sha256(json.dumps(manifest['cases'],sort_keys=True,ensure_ascii=False).encode()).hexdigest())
        validate_candidates(manifest,config)
        with self.assertRaises(ValueError):validate_candidates(dict(manifest,vectors=manifest['vectors']+[dict(number=59)]),config)
        with self.assertRaises(ValueError):validate_candidates(dict(manifest,cases=[]),config)

    def test_empty_vector_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            p=Path(temporary)/'empty.gguf';p.write_bytes(b'')
            with self.assertRaises(ValueError):validate_vector(p,p)


if __name__=='__main__':unittest.main()
