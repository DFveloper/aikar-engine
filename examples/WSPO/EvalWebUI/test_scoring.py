import unittest
from scoring import rescore_response


class ScoringMigrationTests(unittest.TestCase):
    sample=dict(kind='single',choices=['A','B'],labels=['1','2'],answer=1)

    def test_previous_false_positive_quality_rejection_is_reversible(self):
        row=dict(prediction=1,correct=False,parse_failed=False,metric='accuracy',reasoning='In a standard mystery, these six facts collectively make him the prime suspect.',
            quality_rejection=dict(version='thinking-genre-heuristic-v1'),before_quality_review=dict(prediction=1,correct=True,parse_failed=False))
        updated=rescore_response(row,self.sample)
        self.assertTrue(updated['correct'])
        self.assertNotIn('quality_rejection',updated)
        self.assertEqual(rescore_response(updated,self.sample),updated)

    def test_old_recovered_prediction_is_recomputed_in_new_last_statement_order(self):
        row=dict(prediction=1,correct=True,parse_failed=False,reasoning='Answer is 2. Option 1 looks logical.',
            reasoning_fallback=dict(version='reasoning-period-v1'),original_score=dict(prediction=None,correct=False,parse_failed=True,metric='accuracy'))
        updated=rescore_response(row,self.sample)
        self.assertEqual(updated['prediction'],0)
        self.assertFalse(updated['correct'])
        self.assertEqual(rescore_response(updated,self.sample),updated)

    def test_recovered_answer_with_exception_is_positive(self):
        row=dict(prediction=None,correct=False,parse_failed=True,reasoning='In a standard mystery, those facts together make him the prime suspect. Option 2 looks solid.')
        self.assertTrue(rescore_response(row,self.sample)['correct'])

    def test_recovered_answer_with_shortcut_stays_negative(self):
        row=dict(prediction=None,correct=False,parse_failed=True,reasoning='In most detective riddles the weapon match is usually the culprit clue. Option 2 is solid.')
        self.assertFalse(rescore_response(row,self.sample)['correct'])


if __name__=='__main__':unittest.main()


class AnswerOnlyTests(unittest.TestCase):
    def test_answer_only_ignores_quality_and_keeps_recovery(self):
        from scoring import rescore_answer_only
        sample=dict(kind='single',choices=['A','B'],labels=['1','2'],answer=1)
        row=dict(correct=False,prediction=None,parse_failed=True,reasoning='In mystery logic, a perfect citizen = a red herring. Final answer: 2.',content='')
        updated=rescore_answer_only(row,sample)
        self.assertTrue(updated['correct'])
        self.assertTrue(updated['answer_gradable'])
        self.assertNotIn('quality_rejection',updated)
        self.assertEqual(rescore_answer_only(updated,sample),updated)
        unknown=rescore_answer_only(dict(correct=False,prediction=None,parse_failed=True,reasoning='No decision.',content=''),sample)
        self.assertFalse(unknown['answer_gradable'])
        wrong=rescore_answer_only(dict(correct=False,prediction=0,parse_failed=False),sample)
        self.assertTrue(wrong['answer_gradable'])
        self.assertFalse(wrong['correct'])
