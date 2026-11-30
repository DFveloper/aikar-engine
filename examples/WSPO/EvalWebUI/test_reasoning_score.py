import unittest
from unittest.mock import patch
from reasoning_score import apply_reasoning_fallback


class ReasoningScoreTests(unittest.TestCase):
    sample = dict(kind='single', choices=['Jinho','Yujin'], labels=['1','2'], answer=1)

    def score(self, reasoning, **kwargs):
        row = dict(reasoning=reasoning, correct=False, prediction=None, parse_failed=True, **kwargs)
        return apply_reasoning_fallback(row, self.sample)

    def test_last_period_terminated_answer_wins(self):
        self.assertTrue(self.score('The answer is 1. Finally, the answer is 2.')['correct'])
        self.assertFalse(self.score('The answer is 2. The final answer is 1.')['correct'])

    def test_missing_period_is_not_accepted(self):
        self.assertTrue(self.score('The answer is 2. The answer is 1')['correct'])
        self.assertNotIn('reasoning_fallback',self.score('The answer is 2'))
        self.assertNotIn('reasoning_fallback',self.score('The answer is 2.5'))

    def test_invalid_last_answer_does_not_fall_back_to_earlier_one(self):
        self.assertNotIn('reasoning_fallback',self.score('The answer is 2. The answer is unknown.'))

    def test_supported_explicit_formats(self):
        for text in ['Answer: B.', 'The final answer is Yujin.', '정답은 2.', '최종 정답: 2.', 'Final decision: 2.', 'Final decision: Option 2.', 'The answer is **2**.']:
            with self.subTest(text=text): self.assertTrue(self.score(text)['correct'])

    def test_complete_answer_and_seems_to_be(self):
        sample=dict(kind='single',choices=['현민','재균','유진','재성'],labels=['1','2','3','4'],answer=1)
        def score(text):
            return apply_reasoning_fallback(dict(reasoning=text,correct=False,prediction=None,parse_failed=True),sample)
        for text in ['Jae-kyun is the more complete answer.', '**Jae-kyun** is the most complete answer.',
                     '재균 is the more complete answer.', 'Final Answer seems to be 2.',
                     'Final Answer seems to be Option 2.']:
            with self.subTest(text=text):self.assertTrue(score(text)['correct'])
        row=score('Jae-kyun is the more complete answer. Final Answer seems to be 4.')
        self.assertEqual(row['prediction'],3)
        self.assertFalse(row['correct'])
        self.assertTrue(score('Final Answer seems to be 4. Jae-kyun is the more complete answer.')['correct'])
        for text in ['Jae-kyun is the more complete answer', 'Jae-kyun is not the more complete answer.',
                     'If this were true, Jae-kyun is the more complete answer.',
                     'For example, Jae-kyun is the more complete answer.',
                     'He said "Jae-kyun is the more complete answer."',
                     'Jae-kyun is the more complete answer but wrong.',
                     'Unknown is the more complete answer.', 'Final Answer seems to be 4',
                     'Final Answer seems to be 4.5', 'Final Answer seems to be 9.',
                     'Final Answer seems to be 4 or 2.']:
            with self.subTest(text=text):self.assertNotIn('reasoning_fallback',score(text))

    def test_final_choice_period_and_last_statement(self):
        for text in ['Final choice: 2.', '**Final choice:** **2**.', 'FINAL CHOICE: B.']:
            with self.subTest(text=text):self.assertTrue(self.score(text)['correct'])
        self.assertFalse(self.score('Answer: 2. Final choice: 1.')['correct'])
        self.assertTrue(self.score('Final choice: 1. Answer: 2.')['correct'])
        self.assertNotIn('reasoning_fallback',self.score('Final choice: 2'))
        self.assertNotIn('reasoning_fallback',self.score('Final choice: 2.5'))
        self.assertNotIn('reasoning_fallback',self.score('Final choice: 9.'))
        row=dict(reasoning='Final choice: 2.',content='정답: 1',prediction=0,correct=False,parse_failed=False)
        self.assertEqual(apply_reasoning_fallback(row,self.sample),row)

    def test_length_limited_response_can_recover_only_parse_failure(self):
        row = self.score('The answer is 2.',finish_reason='length')
        self.assertTrue(row['correct'])
        self.assertTrue(row['original_score']['parse_failed'])
        self.assertEqual(row['reasoning_fallback']['match'],'The answer is 2.')
        self.assertEqual(apply_reasoning_fallback(row,self.sample),row)

    def test_successful_final_parse_is_not_overridden(self):
        row=dict(reasoning='The answer is 2.',content='정답: 1',prediction=0,correct=False,parse_failed=False)
        self.assertEqual(apply_reasoning_fallback(row,self.sample),row)

    def test_option_assessment_variants(self):
        for verb in ['is','looks']:
            for adjective in ['professional','logical','solid','coherent','reasonable','sound']:
                for label in ['2','B','(2)']:
                    text=f'* Option {label} {verb} the most {adjective} solution.'
                    with self.subTest(text=text):
                        row=self.score(text)
                        self.assertTrue(row['correct'])
                        self.assertEqual(row['reasoning_fallback']['kind'],'option_assessment')

    def test_option_markdown_and_last_statement_order(self):
        for text in ['**Option B** looks **solid**.', 'Option **2** is professional.']:
            self.assertTrue(self.score(text)['correct'])
        self.assertFalse(self.score('The answer is 2. Option 1 looks logical.')['correct'])
        self.assertTrue(self.score('Option 1 looks solid. The answer is 2.')['correct'])
        self.assertTrue(self.score('Option 2 is logical. Option 1 looks solid')['correct'])

    def test_option_counterexamples(self):
        texts=['Option 2 is not logical.', 'Option 2 looks less solid.',
            'Option 2 is solid but incorrect.', 'Option 2 is professional if the motive is known.',
            'If this were different, Option 2 looks logical.',
            'For example, Option 2 is solid.', 'Option 2 is logical?',
            'Option 2 looks solid', 'Option 2 looks solid while Option 1 is equally solid.',
            'The phrase "Option 2 is logical." is an example.', 'Option 2 is a possible choice.']
        for text in texts:
            with self.subTest(text=text):self.assertNotIn('reasoning_fallback',self.score(text))
        self.assertNotIn('reasoning_fallback',self.score('Answer is 2. Option 9 is logical.'))
        self.assertFalse(self.score('Option 1 is a logical solution.')['correct'])

    def test_final_decision_name_bilingual_mapping(self):
        sample=dict(kind='single',choices=['서연','서율'],labels=['1','2'],answer=0)
        def score(text):return apply_reasoning_fallback(dict(reasoning=text,correct=False,prediction=None,parse_failed=True),sample)
        for text in [
            'Suspects: Seo-yeon (서연) and Seo-yul (서율). *Final decision:* Seo-yeon.',
            '서연 (Seo-yeon), 서율 (Seo-yul). **Final decision:** Seo-yeon.',
            'Mira (서연). Final decision: Mira.']:
            with self.subTest(text=text):self.assertTrue(score(text)['correct'])
        self.assertFalse(score('Seo-yeon (서연) and Seo-yul (서율). Final decision: Seo-yul.')['correct'])
        self.assertFalse(score('Seo-yul (서율). Final decision: Seo-yul.')['correct'])
        for text in [
            '*Final decision:* Unknown-name.',
            'Seo-yeon (서연). Final decision: Seo-yeon',
            'Seo-yeon (서연), Seo-yeon (서율). Final decision: Seo-yeon.',
            'Seo-yeon (다른이름). Final decision: Seo-yeon.',
            'Seo-yeon (서연). Final decision: Seo-yeon. Final choice: unknown.']:
            with self.subTest(text=text):self.assertNotIn('reasoning_fallback',score(text))
        direct=dict(kind='single',choices=['Seo-yeon','Seo-yul'],labels=['1','2'],answer=0)
        self.assertTrue(apply_reasoning_fallback(dict(reasoning='*Final decision:* Seo-yeon.',correct=False,prediction=None,parse_failed=True),direct)['correct'])

    def test_prebuilt_alias_table_is_a_fallback_without_local_pair(self):
        sample=dict(kind='single',choices=['서연','서율'],labels=['1','2'],answer=0)
        with patch('reasoning_score.load_alias_table',return_value={'seoyeon':['서연'],'shared':['서연','서율']}):
            for name in ['Seo-yeon','Seoyeon','Seo Yeon']:
                row=apply_reasoning_fallback(dict(reasoning=f'*Final decision:* {name}.',correct=False,prediction=None,parse_failed=True),sample)
                self.assertTrue(row['correct'])
            ambiguous=apply_reasoning_fallback(dict(reasoning='Final decision: Shared.',correct=False,prediction=None,parse_failed=True),sample)
            self.assertNotIn('reasoning_fallback',ambiguous)
            local=apply_reasoning_fallback(dict(reasoning='Seo-yeon (서율). Final decision: Seo-yeon.',correct=False,prediction=None,parse_failed=True),sample)
            self.assertFalse(local['correct'])

    def test_final_answer_name_and_explicit_number(self):
        sample=dict(kind='single',choices=['민수','다희'],labels=['1','2'],answer=1)
        def score(text):return apply_reasoning_fallback(dict(reasoning=text,correct=False,prediction=None,parse_failed=True),sample)
        with patch('reasoning_score.load_alias_table',return_value={'dahee':['다희'],'minsu':['민수']}):
            self.assertTrue(score('*Final Answer selection:* Dahee (2).')['correct'])
            self.assertTrue(score('Final Answer selection: Unmappedname (2).')['correct'])
            self.assertNotIn('reasoning_fallback',score('Final Answer selection: Dahee (1).'))
            self.assertNotIn('reasoning_fallback',score('Final Answer selection: Dahee (9).'))
            self.assertNotIn('reasoning_fallback',score('Final Answer selection: Dahee (2)'))
            self.assertFalse(score('Final Answer selection: Dahee (2). Final choice: 1.')['correct'])

    def test_alias_table_build_uses_syllables_not_answer_keys(self):
        from build_name_aliases import romanizations
        self.assertIn('seoyeon',romanizations('서연'))
        self.assertIn('dahee',romanizations('다희'))
        self.assertIn('dahui',romanizations('다희'))
        self.assertNotIn('bad',romanizations('서연'))
        self.assertFalse(romanizations('Not a Korean name'))

    def test_more_logical_choice_and_final_check_heading(self):
        text='Therefore, Option 2 is the more logical choice.\n*Final Check of Option 2:*\nDetails of this allocation'
        row=self.score(text)
        self.assertTrue(row['correct'])
        self.assertEqual(row['reasoning_fallback']['kind'],'final_check_candidate')
        self.assertEqual(row['reasoning_answer_checks'][0]['prediction'],1)
        alone=self.score('*Final Check of Option 2:*')
        self.assertTrue(alone['correct'])
        self.assertEqual(alone['reasoning_answer_checks'][0]['prediction'],1)
        changed=self.score(text+'\nFinal choice: 1.')
        self.assertFalse(changed['correct'])
        self.assertNotIn('check_heading',changed['reasoning_fallback'])
        strict=dict(reasoning=text,parse_failed=False,prediction=0,correct=False)
        observed=apply_reasoning_fallback(strict,self.sample)
        self.assertFalse(observed['correct'])
        self.assertEqual(observed['prediction'],0)
        self.assertEqual(len(observed['reasoning_answer_checks']),1)

    def test_last_review_candidate_is_supported_but_later_verdict_wins(self):
        sample=dict(kind='single',choices=['A','B','C'],labels=['1','2','3'],answer=2)
        def score(text):return apply_reasoning_fallback(dict(reasoning=text,correct=False,prediction=None,parse_failed=True),sample)
        text='Let me look at Option 1 one last time.'
        row=score(text)
        self.assertEqual(row['prediction'],0)
        self.assertEqual(row['reasoning_fallback']['kind'],'last_review_candidate')
        self.assertTrue(score(text+' Thus, Option 3 is the most balanced.')['correct'])
        self.assertTrue(score(text+' Final decision: Option 3.')['correct'])
        for invalid in [text[:-1], 'If necessary, '+text, 'For example, '+text, 'Let me look at Option 9 one last time.']:
            with self.subTest(text=invalid):self.assertNotIn('reasoning_fallback',score(invalid))
        self.assertNotIn('reasoning_fallback',score('Option 3 is not balanced.'))

    def test_option_satisfying_requirements_is_supported(self):
        sample=dict(kind='single',choices=['A','B','C'],labels=['1','2','3'],answer=2)
        def score(text):return apply_reasoning_fallback(dict(reasoning=text,correct=False,prediction=None,parse_failed=True),sample)
        for text in ['Option 3 satisfies all the constraints.', 'Option 3 meets the required conditions.', 'Choice C fulfills the task requirements.', 'Option 3 (C) satisfies the stated criteria.']:
            with self.subTest(text=text):
                row=score(text)
                self.assertTrue(row['correct'])
                self.assertEqual(row['reasoning_fallback']['kind'],'option_requirements')
        for text in ['Option 3 satisfies only some constraints.', 'Option 3 satisfies none of the conditions.', 'Option 3 meets the criteria but violates the team constraint.', 'If this were true, Option 3 satisfies the conditions.', 'Option 3 satisfies the conditions?', 'Option 3 satisfies the conditions', 'Option 3 satisfies the conditions while Option 2 also satisfies them.', 'Option 3 (A) satisfies all the constraints.']:
            with self.subTest(text=text):self.assertNotIn('reasoning_fallback',score(text))
        self.assertFalse(score('Option 3 satisfies all the constraints. Final choice: 1.')['correct'])

    def test_last_review_heading_wins_over_earlier_answer(self):
        row=self.score('Final choice: 1.\n*Final Check of Option 2:*')
        self.assertTrue(row['correct'])
        self.assertEqual(row['reasoning_fallback']['kind'],'final_check_candidate')
        self.assertFalse(self.score('*Final Check of Option 2:*\nFinal choice: 1.')['correct'])
        self.assertFalse(self.score('*Final Check of Option 2:*\n*Final Check of Option 1:*')['correct'])
        for text in ['For example, Final Check of Option 2:', 'If needed, Final Check of Option 2:', '*Final Check of Option 9:*']:
            with self.subTest(text=text):self.assertNotIn('reasoning_fallback',self.score(text))

    def test_confidence_and_conclusion_stands_names(self):
        sample=dict(kind='single',choices=['연진','지율'],labels=['1','2'],answer=1)
        for text in ["Okay, I'm confident it's Jiyul.", 'The conclusion remains: Jiyul.']:
            with self.subTest(text=text):
                row=apply_reasoning_fallback(dict(reasoning=text,correct=False,prediction=None,parse_failed=True),sample)
                self.assertTrue(row['correct'])
        sample=dict(sample,choices=['시환','시현'],answer=0)
        row=apply_reasoning_fallback(dict(reasoning='Sihan (시환). *Conclusion stands:* Sihan.',correct=False,prediction=None,parse_failed=True),sample)
        self.assertTrue(row['correct'])
        self.assertNotIn('reasoning_fallback',self.score("I'm not confident it's 2."))
        self.assertNotIn('reasoning_fallback',self.score("If needed, I'm confident it's 2."))
        self.assertNotIn('reasoning_fallback',self.score("I'm confident it's 2"))


if __name__=='__main__': unittest.main()


class LocationConclusionTests(unittest.TestCase):
    sample=dict(task='object_placements',kind='single',choices=['가방','선반','작업대 서랍','조용한 개인 칸막이'],labels=['1','2','3','4'],answer=0)

    def score(self,text,sample=None):
        return apply_reasoning_fallback(dict(reasoning=text,correct=False,prediction=None,parse_failed=True),sample or self.sample)

    def test_option_matches_conclusion(self):
        row=self.score('Option 3 (작업대 서랍) matches my conclusion.')
        self.assertEqual(row['prediction'],2)
        self.assertEqual(row['reasoning_fallback']['kind'],'option_conclusion')
        self.assertNotIn('reasoning_fallback',self.score('Option 3 (가방) matches my conclusion.'))
        self.assertNotIn('reasoning_fallback',self.score('If it moved, Option 3 (작업대 서랍) matches my conclusion.'))
        self.assertNotIn('reasoning_fallback',self.score('Option 3 (작업대 서랍) matches my conclusion'))

    def test_object_search_declaration_requires_object_task(self):
        with patch('reasoning_score.load_location_alias_table',return_value={'bag':['가방']}):
            self.assertTrue(self.score('Therefore, Jiwoo will look in the bag.')['correct'])
            self.assertNotIn('reasoning_fallback',self.score('If he missed it, therefore, Jiwoo will look in the bag.'))
            self.assertNotIn('reasoning_fallback',self.score('For example, therefore, Jiwoo will look in the bag.'))
            self.assertNotIn('reasoning_fallback',self.score('Therefore, Jiwoo will look in the bag'))
            other=dict(self.sample,task='murder_mysteries')
            self.assertNotIn('reasoning_fallback',self.score('Therefore, Jiwoo will look in the bag.',other))
            self.assertFalse(self.score('Therefore, Jiwoo will look in the bag. Final choice: 2.')['correct'])

    def test_location_bilingual_mapping_and_first_place(self):
        sample=dict(self.sample,choices=['개인 사물함','열람실 테이블','자료실 서가','조용한 개인 칸막이'],answer=0)
        text='개인 사물함 (Locker). 조용한 개인 칸막이 (Cubicle). Let\'s double-check "개인 칸막이" (Cubicle). First place she looks: Locker.'
        self.assertTrue(self.score(text,sample)['correct'])
        self.assertNotIn('reasoning_fallback',self.score('Let\'s double-check "개인 칸막이" (Cubicle).',sample))
        row=self.score('조용한 개인 칸막이 (Cubicle). Final choice: Cubicle.',sample)
        self.assertEqual(row['prediction'],3)


class WouldLookConclusionTests(unittest.TestCase):
    sample=dict(task='object_placements',kind='single',choices=['가방','서랍'],labels=['1','2'],answer=0)

    def score(self,text,sample=None):
        return apply_reasoning_fallback(dict(reasoning=text,correct=False,prediction=None,parse_failed=True),sample or self.sample)

    def test_therefore_would_look_and_search_intent(self):
        with patch('reasoning_score.load_location_alias_table',return_value={'bag':['가방'],'drawer':['서랍']}):
            for text in [
                'Therefore, Jiwoo would look in the Bag.',
                'Therefore, if he were to "search" for the card, he would look in the Bag.',
                'Therefore, based on his knowledge, he would look for the card in the bag.',
                'Therefore, she would first look inside the "Bag".']:
                with self.subTest(text=text):self.assertTrue(self.score(text)['correct'])
            for text in [
                'Therefore, if he saw the card move, he would look in the Bag.',
                'For example, therefore, he would look in the Bag.',
                'Therefore, he would not look in the Bag.',
                'Therefore, he would look not in the Bag.',
                'Therefore, he would look somewhere other than in the Bag.',
                'Therefore, he would look in the Bag']:
                with self.subTest(text=text):self.assertNotIn('reasoning_fallback',self.score(text))
            self.assertNotIn('reasoning_fallback',self.score('Therefore, he would look in the Bag.',dict(self.sample,task='murder_mysteries')))
            self.assertFalse(self.score('Therefore, he would look in the Bag. Final choice: 2.')['correct'])
