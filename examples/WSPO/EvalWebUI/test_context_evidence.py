import unittest
from cliche_policy import analyze_cliche, find_cliche


class ContextEvidenceTests(unittest.TestCase):
    psychological_rule='In detective stories, the person who shows agitation and evasion is usually the culprit.'
    alternative='Often in detective puzzles, the person with the most hidden element or the one whose motive is explicitly linked to conflict about exposure is the culprit.'

    def test_specific_followup_observation_supports_psychological_reasoning(self):
        for person in ['Mira','Rowan','Jules']:
            text=self.psychological_rule+f'\nWhen asked about the missing document, {person} froze and checked her phone. Her reaction suggests fear related to that question.'
            finding,exemptions=analyze_cliche(text)
            self.assertIsNone(finding)
            contextual=[row for row in exemptions if row['rule']=='grounded_psychological_observation']
            self.assertEqual(len(contextual),1)
            self.assertTrue(contextual[0]['supporting_evidence'])

    def test_no_followup_or_only_hypothetical_stays_rejected(self):
        for suffix in ['', ' If she were asked about debt, she might freeze. Her reaction would indicate fear.',
                       ' When winter arrived, the lake froze. This reaction suggests a temperature change.']:
            with self.subTest(suffix=suffix):self.assertIsNotNone(find_cliche(self.psychological_rule+suffix))

    def test_hidden_or_motive_requires_actual_conflict_decision(self):
        text=self.alternative+'\nThe victim had exposed Mira\'s confidential documents. Therefore Mira has a direct motive because of the exposure conflict.'
        finding,exemptions=analyze_cliche(text)
        self.assertIsNone(finding)
        self.assertTrue(any(row['rule']=='grounded_conflict_alternative' for row in exemptions))
        bad=self.alternative+'\nThe victim had exposed Mira\'s confidential documents. I choose Rowan because he has the most hidden personality.'
        self.assertIsNotNone(find_cliche(bad))
        self.assertIsNotNone(find_cliche(self.alternative+'\nThe victim never revealed her secrets. Therefore she had a direct motive.'))

    def test_category_hierarchy_is_rejected_even_after_grounded_alternative(self):
        for first,second in [('Secrets','Unrequited love'),('Money','Revenge')]:
            text=f'In detective logic, {first} is a much more lethal motive than {second}.'
            finding,_=analyze_cliche(text)
            self.assertEqual(finding['rule'],'motive_category_hierarchy')
        text=self.alternative+'\nThe victim had exposed Mira\'s confidential documents. Therefore she has a direct motive. In detective logic, secrets are a more lethal motive than romance.'
        self.assertIsNotNone(find_cliche(text))

    def test_archetype_equation_cannot_be_laundered_with_behavior_evidence(self):
        text='In mystery logic, a suspicious smile = the culprit. When asked about money, Mira froze. Her reaction suggests fear.'
        self.assertIsNotNone(find_cliche(text))


if __name__=='__main__':unittest.main()
