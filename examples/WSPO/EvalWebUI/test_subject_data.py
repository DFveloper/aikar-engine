import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from subject_data import TASKS, generator_line, prepare_subject, rank_by_task, winner_seed, task_for_index, sample_for, compare_rows


class SubjectDataTests(unittest.TestCase):
    def samples(self):
        return {str(i):dict(id=str(i),task=task,kind='single',choices=['A','B'],labels=['1','2'],answer=0) for i,task in enumerate(TASKS)}

    def row(self,i,prediction=0,parse_failed=False):
        return dict(id=str(i),rendered_prompt=f'Question {i}\n',reasoning='Evidence.',content='Answer: 1.' if prediction==0 else 'Answer: 2.',prediction=prediction,parse_failed=parse_failed,correct=False)

    def test_canonical_subject_boundaries_and_missing_metadata(self):
        self.assertEqual([task_for_index(i) for i in [0,249,250,499,500,749]],[TASKS[0],TASKS[0],TASKS[1],TASKS[1],TASKS[2],TASKS[2]])
        with self.assertRaises(ValueError):sample_for(dict(id='0'),{'0':dict(id='0',task='musr')})

    def test_subject_pool_keeps_seed_excludes_ungradable_and_deduplicates_bytes(self):
        with tempfile.TemporaryDirectory() as temporary:
            samples=self.samples();seed=[(self.row(1),dict(role='winner_seed'))]
            bad=dict(self.row(2),prediction=None,parse_failed=True,reasoning='No decision.',content='')
            corpus=[(self.row(2),dict(role='subject_pool')),(self.row(2,1),dict(role='subject_pool')),(bad,dict(role='subject_pool')),(self.row(0),dict(role='subject_pool'))]
            output=Path(temporary)/'inputs'
            report=prepare_subject(TASKS[2],{},seed,corpus,samples,output,{})
            self.assertEqual((report['positive'],report['negative'],report['excluded_ungradable']),(2,1,1))
            self.assertEqual(report['source_tasks'][TASKS[1]],1)
            self.assertEqual(report['source_tasks'][TASKS[0]],0)
            self.assertEqual(len((output/'positive.txt').read_text().splitlines()),2)
            different=dict(self.row(2),reasoning='Evidence. ')
            output2=Path(temporary)/'inputs2'
            report2=prepare_subject(TASKS[2],{},seed,corpus+[(different,{})],samples,output2,{})
            self.assertEqual(report2['positive'],3)

    def test_actual_generator_input_membership_is_required(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);model=root/'control_vector.gguf';model.write_bytes(b'vector')
            row=self.row(0)
            for sign in ['positive','negative']:
                (root/f'{sign}.jsonl').write_text(json.dumps(row)+'\n')
                (root/f'{sign}.txt').write_text(generator_line(row)+'\n')
            (root/'generator-command.json').write_text(json.dumps(['generator','--positive-file',str(root/'positive.txt'),'--negative-file',str(root/'negative.txt')]))
            vector=dict(path=str(model),sha256=hashlib.sha256(model.read_bytes()).hexdigest())
            selected,_=winner_seed(vector,[])
            self.assertEqual(len(selected),2)
            (root/'negative.txt').write_text('unrecognized training text\n')
            with self.assertRaisesRegex(ValueError,'reconstruct'):winner_seed(vector,[])

    def test_overall_improvement_counts_gains_and_losses(self):
        samples=self.samples();cases=[dict(key=i,sample=s) for i,s in samples.items()]
        baseline={i:self.row(i,0 if i!='2' else 1) for i in samples}
        experimental={i:self.row(i,1 if i=='0' else 0) for i in samples}
        champions={task:{str(i):self.row(i)} for i,task in enumerate(TASKS)}
        result=compare_rows(cases,baseline,champions,experimental)
        self.assertEqual((result['overall']['baseline_correct'],result['overall']['experimental_correct']),(2,2))
        self.assertEqual((result['overall']['gains'],result['overall']['losses']),(1,1))
        self.assertFalse(result['overall']['improved'])
        self.assertEqual(result['overall']['delta_vs_champions'],-1)
        self.assertFalse(result['overall']['improved_vs_champions'])

    def test_task_winner_uses_correctness_then_task_tokens(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);samples=self.samples();cases=[dict(key='q'+i,sample=sample) for i,sample in samples.items()]
            (root/'manifest.json').write_text(json.dumps(dict(cases=cases,vectors=[dict(number=1),dict(number=2)])))
            for number in [1,2]:
                directory=root/f'vector-{number:02d}';directory.mkdir()
                (directory/'summary.json').write_text(json.dumps(dict(total=3)))
                for identifier,sample in samples.items():
                    row=self.row(identifier);row.update(case_key='q'+identifier,vector=number,raw=dict(usage=dict(completion_tokens=number*100)))
                    (directory/f'response-q{identifier}.json').write_text(json.dumps(row))
            ranked=rank_by_task([root],cases)
            self.assertTrue(all(ranked[task][0]['vector']['number']==1 for task in TASKS))
