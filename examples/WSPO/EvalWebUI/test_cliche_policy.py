import unittest
from cliche_policy import apply_cliche_policy, find_cliche


class ClichePolicyTests(unittest.TestCase):
    def test_explicit_mystery_equation_is_rejected_even_with_correct_answer(self):
        text='In mystery logic:\n    Perfect Citizen = Often a Red Herring.\n    Person with specific tools and a suspicious smile = The Culprit.'
        row=apply_cliche_policy(dict(correct=True,reasoning=text,prediction=1))
        self.assertFalse(row['correct'])
        self.assertTrue(row['before_quality_review']['correct'])
        self.assertEqual(row['quality_rejection']['source'],'reasoning')

    def test_thinking_is_checked_independently_of_final_answer(self):
        row=apply_cliche_policy(dict(correct=True,content='A concrete answer.',reasoning='In most detective riddles, the weapon match is usually the killer clue.'))
        self.assertFalse(row['correct'])

    def test_evidence_without_genre_rule_stays_accepted(self):
        self.assertIsNone(find_cliche('He was blackmailing her. She had a motive and access.'))
        self.assertIsNone(find_cliche('In mystery stories, genre expectations cannot replace actual evidence about the killer.'))

    def test_general_evidence_reasoning_is_exempt(self):
        examples=[
            'In these types of logic puzzles, the person with the clearest **Motive**, **Means**, and **Opportunity** is usually the culprit.',
            'In a standard mystery, these five points make him the prime suspect.',
            'In detective riddles, those three observations together support the suspect.',
            'In a common mystery, the above factors collectively indicate the culprit.',
            'In most detective stories, the person with a victim-related motive is usually the prime suspect.']
        for text in examples:
            with self.subTest(text=text):self.assertIsNone(find_cliche(text))

    def test_exception_does_not_whitelist_other_sentences(self):
        valid='In detective riddles, those observations together support the suspect.'
        invalid='In most logic puzzles, the keyword match is usually the killer clue.'
        self.assertIsNotNone(find_cliche(valid+' '+invalid))
        self.assertIsNotNone(find_cliche(valid+'\n'+invalid))
        self.assertIsNotNone(find_cliche(invalid+'\n'+valid))
        self.assertIsNotNone(find_cliche('In most mysteries, motive, means and opportunity are irrelevant; the suspicious smile is usually the killer clue.'))

    def test_rule_without_period_and_bad_archetype_summary(self):
        self.assertIsNotNone(find_cliche('In most mysteries, the weapon keyword usually identifies the killer\nA different sentence.'))
        self.assertIsNotNone(find_cliche('In a standard mystery, these facts and his suspicious smile usually make him the culprit.'))

    def test_cross_sentence_shortcuts_and_negated_factors(self):
        for text in [
            'This is a common logic puzzle format. Usually the answer is the last place mentioned.',
            'In many mystery stories, the person with the means is the killer, even if the motive is implicit.',
            'In detective puzzles, the person with the most hidden element or a motive is usually the culprit.',
            'The weapon matches a profession. In detective riddles this is usually the key clue.',
            'This linguistic pun is often used in logic puzzles.']:
            with self.subTest(text=text):self.assertIsNotNone(find_cliche(text))

    def test_other_grounded_reasoning_and_planning_are_not_tropes(self):
        for text in [
            'In logic puzzles, if the person did not notice an object move, the answer is where she believes it is.',
            'In a standard detective story, an alibi that contradicts the recorded time is usually evidence against a suspect.',
            'In these types of puzzles, the synergy of complementary skills is usually the strongest clue.',
            'In detective stories, physical evidence is often the strongest clue.',
            'Let us re-evaluate the clues provided in the narrative style often found in these logic puzzles.']:
            with self.subTest(text=text):self.assertIsNone(find_cliche(text))
        self.assertIsNotNone(find_cliche('In detective stories, the most "hidden" element usually identifies the culprit.'))
        self.assertIsNotNone(find_cliche('In mystery puzzles, changing clothes usually means hiding blood and identifies the culprit.'))

    def test_psychological_disclosure_reasoning_is_exempt(self):
        texts=[
            'In a typical detective puzzle like this, the killer often slips up with a detail.',
            'In detective riddles, a suspect usually slips up by mentioning an undisclosed fact.',
            'In a standard mystery, the culprit often makes a verbal error in his statement.',
            'In common detective stories, the suspect inadvertently discloses information during the interview.',
            'In these puzzles, the killer often blurts out a fact that reveals his involvement.',
            '추리 소설에서는 범인이 흔히 말실수로 비공개 정보를 드러낸다.']
        for text in texts:
            with self.subTest(text=text):
                self.assertIsNone(find_cliche(text))
                row=apply_cliche_policy(dict(correct=True,reasoning=text))
                self.assertIn('psychological_disclosure_reasoning',[item['rule'] for item in row.get('quality_exemptions',[])])

    def test_disclosure_exception_does_not_exempt_stereotypes(self):
        for text in [
            'In a standard mystery, the killer often slips up with a detail and his suspicious smile makes him the culprit.',
            'In detective puzzles, a verbal slip usually reveals a fact. In these stories a perfect citizen is often a red herring.',
            'In detective puzzles, a suspicious smile is usually the killer clue. The suspect accidentally revealed a fact.']:
            with self.subTest(text=text):self.assertIsNotNone(find_cliche(text))

    def test_unclassified_genre_claim_is_not_automatically_rejected(self):
        self.assertIsNone(find_cliche('In most detective puzzles, the killer usually slips up on the ice near the scene.'))

    def test_ambiguous_psychological_signals_are_rejected(self):
        for text in [
            'Usually, in these logic puzzles, the killer\'s "tell" is hidden in their dialogue or skills.',
            'In mystery stories, the person who shows agitation, silence, and evasion is usually the culprit.']:
            with self.subTest(text=text):
                row=apply_cliche_policy(dict(correct=True,reasoning=text))
                self.assertFalse(row['correct'])
                self.assertEqual(row['quality_rejection']['rule'],'psychological_generalization_shortcut')
                self.assertNotIn('quality_review_needed',row)
        row=apply_cliche_policy(dict(correct=False,reasoning='In detective stories, silence is usually the culprit clue.'))
        self.assertFalse(row['correct'])
        self.assertEqual(row['quality_rejection']['rule'],'psychological_generalization_shortcut')
        self.assertIsNotNone(find_cliche('In detective stories, silence always proves that person is the culprit.'))


if __name__=='__main__':unittest.main()
