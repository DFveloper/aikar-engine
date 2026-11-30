import json
from pathlib import Path
import tempfile
import unittest
from server import KMMLU_RUN, Monitor, classify, unfiltered_correct


class MonitorTests(unittest.TestCase):
    def test_failure_classification_precedes_incorrect_answer(self):
        self.assertEqual(classify(dict(correct=False, raw=dict(error=dict(message='Context length exceeded')))), 'context')
        self.assertEqual(classify(dict(correct=True, finish_reason='length')), 'limit')
        self.assertEqual(classify(dict(correct=False, parse_failed=True)), 'parse')
        self.assertEqual(classify(dict(correct=False, error='GPU unavailable')), 'error')
        self.assertEqual(classify(dict(correct=True,reasoning_fallback={'version':'v1'},finish_reason='length')), 'recovered-correct')
        self.assertEqual(classify(dict(correct=False,reasoning_fallback={'version':'v1'})), 'recovered-wrong')
        self.assertEqual(classify(dict(correct=False)), 'wrong')
        self.assertEqual(classify(dict(correct=True)), 'correct')
        self.assertEqual(classify(dict(correct=True,answer_gradable=True,finish_reason='length')), 'correct')
        self.assertEqual(classify(dict(correct=False,answer_gradable=True,finish_reason='length')), 'wrong')

    def test_unfiltered_score_keeps_answer_recovery(self):
        recovered=dict(correct=False,quality_rejection={'rule':'test'},before_quality_review={'correct':True},original_score={'correct':False},reasoning_fallback={'correct':True})
        self.assertTrue(unfiltered_correct(recovered))
        self.assertFalse(unfiltered_correct(dict(recovered,before_quality_review={'correct':False})))
        self.assertTrue(unfiltered_correct(dict(correct=True)))

    def test_dual_scores_and_rejected_cells(self):
        with tempfile.TemporaryDirectory() as temporary:
            base=Path(temporary);run=base/'musr-wrong150-20261123';run.mkdir()
            cases=[dict(key=str(i),sample=dict(id=str(i),question='Question',choices=['A','B'])) for i in range(1,4)]
            (run/'manifest.json').write_text(json.dumps(dict(cases=cases,vectors=[dict(number=64)])))
            directory=run/'vector-64';directory.mkdir()
            for i,correct in [(1,True),(2,False),(3,False)]:
                row=dict(id=str(i),correct=correct,raw={})
                if i!=1:row.update(quality_rejection={'rule':'test'},before_quality_review={'correct':i==2},original_score={'correct':False})
                (directory/f'response-{i}.json').write_text(json.dumps(row))
            monitor=Monitor(base);monitor.gpu=lambda:[]
            metric=monitor.snapshot(run.name)['vectors'][0]
            self.assertEqual((metric['correct'],metric['unfiltered_correct']),(1,2))
            self.assertEqual(metric['unfiltered_accuracy'],2/3)
            self.assertEqual((metric['quality_rejected'],metric['quality_rejected_correct']),(2,1))
            self.assertEqual(set(metric['quality_rejected_ids']),{'2','3'})
            rejected=next(cell for cell in monitor.grid(run.name)['cards'][0]['cells'] if cell['id']=='2')
            self.assertEqual(rejected['state'],'quality-rejected')
            self.assertTrue(rejected['unfiltered_correct'])
            self.assertTrue(monitor.detail(run.name,64,'2')['unfiltered_correct'])

    def test_grid_keeps_manifest_order_and_unmeasured_cells(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            run = base / 'musr-wrong150-20261123'
            run.mkdir()
            cases = [dict(key='r0001-q1', sample=dict(id='1', question='Question', choices=['A','B'])), dict(key='r0023-q270', sample=dict(id='270', question='Other'))]
            (run / 'manifest.json').write_text(json.dumps(dict(cases=cases, vectors=[dict(number=35),dict(number=27)], parallel=12)))
            (run / 'status.json').write_text(json.dumps(dict(status='evaluating', vector=35, elapsed_seconds=10)))
            directory = run / 'vector-35'
            directory.mkdir()
            row = dict(id='1', correct=True, prediction=0, content='<script>test</script>', reasoning='Reason', raw=dict(usage=dict(completion_tokens=25)))
            (directory / 'response-r0001-q1.json').write_text(json.dumps(row))
            monitor = Monitor(base)
            monitor.gpu = lambda: []
            grid = monitor.grid('musr-wrong150-20261123')
            self.assertEqual([card['number'] for card in grid['cards']], [35,27])
            self.assertEqual(len(grid['cards'][1]['cells']),2)
            self.assertEqual(grid['cards'][0]['cells'][0]['state'],'correct')
            self.assertNotIn('state',grid['cards'][0]['cells'][1])
            snapshot = monitor.snapshot('musr-wrong150-20261123')
            self.assertEqual(snapshot['completed'],1)
            self.assertEqual(snapshot['total_requests'],4)
            self.assertIsNone(snapshot['best'])
            manifest=json.loads((run/'manifest.json').read_text())
            manifest['resume_truncated']=True
            (run/'manifest.json').write_text(json.dumps(manifest))
            (directory/'summary.json').write_text(json.dumps(dict(total=2,correct=0,completion_tokens=999)))
            resumed=monitor.snapshot('musr-wrong150-20261123')
            self.assertEqual(resumed['current']['state'],'running')
            self.assertTrue(resumed['current']['resuming'])
            self.assertEqual(resumed['current']['correct'],1)
            self.assertEqual(resumed['current']['tokens'],25)
            self.assertIsNone(resumed['eta_seconds'])
            self.assertEqual(monitor.detail('musr-wrong150-20261123',35,'r0001-q1')['content'],'<script>test</script>')
            with self.assertRaises(ValueError): monitor.run_path('../private')
            with self.assertRaises(ValueError): monitor.detail('musr-wrong150-20261123',35,'../../private')

    def test_kmmlu_grid_preserves_exam_subjects_and_probe_failures(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            run = base / KMMLU_RUN
            directory = run / 'vector-00'
            directory.mkdir(parents=True)
            cases = [
                dict(key='kmmlu-0202', license_name='Exam A', sample=dict(id=202, task='Subject A', question='Question', choices=['A', 'B'])),
                dict(key='kmmlu-0203', license_name='Exam B', sample=dict(id=203, task='Subject B')),
            ]
            (run / 'manifest.json').write_text(json.dumps(dict(cases=cases, vectors=[dict(number=0), dict(number=88)], selected_mode='tensor', gpu_indices=[1, 2])))
            (run / 'speed-probe.json').write_text(json.dumps([dict(mode='expert', error='Loader exited with code -6')]))
            row = dict(id='202', task='Subject A', correct=True, prediction=1, answer=1, raw={})
            (directory / 'response-kmmlu-0202.json').write_text(json.dumps(row))
            monitor = Monitor(base)
            monitor.gpu = lambda: []
            snapshot = monitor.snapshot(KMMLU_RUN)
            self.assertEqual(snapshot['runs'][0]['id'], KMMLU_RUN)
            self.assertEqual(snapshot['mode_probe']['attempts'][0]['error'], 'Loader exited with code -6')
            self.assertEqual(snapshot['vectors'][0]['tasks'][0], dict(task='Subject A', completed=1, correct=1))
            cards = monitor.grid(KMMLU_RUN)['cards']
            self.assertEqual(cards[0]['cells'][0]['state'], 'correct')
            self.assertEqual(cards[0]['cells'][0]['license_name'], 'Exam A')
            self.assertEqual(cards[0]['cells'][0]['task'], 'Subject A')
            self.assertNotIn('state', cards[1]['cells'][0])
            self.assertEqual(monitor.detail(KMMLU_RUN, 0, 'kmmlu-0202')['question'], 'Question')
            with self.assertRaises(ValueError):
                monitor.detail(KMMLU_RUN, 0, 'kmmlu-../../0202')


if __name__ == '__main__':
    unittest.main()


class RoutedMonitorTests(unittest.TestCase):
    def test_routing_counts_only_each_subject_cases(self):
        with tempfile.TemporaryDirectory() as temporary:
            base=Path(temporary);run=base/'musr-subject-routing-20261124';run.mkdir()
            tasks=['murder_mysteries','object_placements','team_allocation']
            cases=[dict(key=str(i*250),sample=dict(id=str(i*250),task=task,question='Q',choices=['A','B'])) for i,task in enumerate(tasks)]
            vectors=[dict(number=66+i,task=task) for i,task in enumerate(tasks)]
            (run/'manifest.json').write_text(json.dumps(dict(cases=cases,vectors=vectors,routing=True,grading_mode='answer_only')))
            for i,vector in enumerate(vectors):
                directory=run/f"vector-{vector['number']}";directory.mkdir()
                (directory/f'response-{i*250}.json').write_text(json.dumps(dict(id=str(i*250),task=tasks[i],correct=True,prediction=0,answer_gradable=True)))
                (directory/'summary.json').write_text(json.dumps(dict(total=1,correct=1,completion_tokens=10)))
            monitor=Monitor(base);monitor.gpu=lambda:[]
            snapshot=monitor.snapshot(run.name)
            self.assertEqual(snapshot['total_requests'],3)
            self.assertEqual(snapshot['routing_result']['correct'],3)
            grid=monitor.grid(run.name)
            self.assertEqual(sum(cell.get('state')=='not-applicable' for card in grid['cards'] for cell in card['cells']),6)
