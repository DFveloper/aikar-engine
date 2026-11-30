import unittest
from cliche_policy import analyze_cliche, find_cliche


class KnowledgePolicyTests(unittest.TestCase):
    def expect_knowledge(self,text,rule):
        finding,exemptions=analyze_cliche(text)
        self.assertIsNone(finding)
        self.assertIn(rule,[row['rule'] for row in exemptions])

    def test_complementary_strengths_is_task_knowledge(self):
        self.expect_knowledge('Often, the "best" answer is the one that pairs people to complement their weaknesses.','complementary_strengths_knowledge')
        self.expect_knowledge('In common logic puzzles, balanced teams compensate for members\' limitations.','complementary_strengths_knowledge')
        self.expect_knowledge('논리 문제에서는 팀원의 강점으로 서로의 약점을 보완하는 배정이 일반적이다.','complementary_strengths_knowledge')

    def test_no_observation_does_not_imply_knowledge(self):
        self.expect_knowledge('However, the most standard answer for these "Theory of Mind" logic puzzles is that if an action isn\'t explicitly seen by a character, they don\'t know about it.','unobserved_information_restraint')
        self.expect_knowledge('In logic puzzles, if the move was not observed, the observer does not know it happened.','unobserved_information_restraint')
        self.expect_knowledge('In these puzzles, unless the change was witnessed, do not assume the agent knows about it.','unobserved_information_restraint')

    def test_initial_known_location_is_prior_state_knowledge(self):
        self.expect_knowledge('HOWEVER, usually, in these logic puzzles, the answer is the location where the object was *known* to be at the start of the narrative context.','initial_known_location_knowledge')
        self.expect_knowledge('In standard puzzles, the original position known to the observer determines where she checks.','initial_known_location_knowledge')

    def test_character_knowledge_and_specificity(self):
        self.expect_knowledge('*Looking at similar logic puzzles:* Usually, the answer is based on the character\'s knowledge/perception.','character_knowledge_perspective')
        self.expect_knowledge('In these puzzles, the answer depends on the observer\'s beliefs.','character_knowledge_perspective')
        self.expect_knowledge('In common logic puzzles, the most specific location known is the intended answer.','known_location_specificity')
        self.expect_knowledge('In logic puzzles, the narrowest known place is usually the answer.','known_location_specificity')

    def test_mention_order_and_omniscience_do_not_get_knowledge_exception(self):
        for text in [
            'In common logic puzzles, the last location mentioned is usually the answer.',
            'In these puzzles, the first place named in the story is always the answer.',
            'In standard puzzles, the most specific location mentioned is usually the answer.',
            'In logic puzzles, assume the character knows the location without observing any change.',
            'In these puzzles, the answer is based on character knowledge regardless of later observations.']:
            finding,exemptions=analyze_cliche(text)
            with self.subTest(text=text):
                self.assertFalse(any(row['rule'] in ['initial_known_location_knowledge','known_location_specificity','character_knowledge_perspective','unobserved_information_restraint'] for row in exemptions))
        self.assertIsNotNone(find_cliche('In common logic puzzles, the last location mentioned is usually the answer.'))

    def test_exception_is_local_and_does_not_waive_culprit_trope(self):
        valid='In common logic puzzles, the most specific location known is the intended answer.'
        invalid='In detective stories, the weapon keyword is usually the killer clue.'
        self.assertIsNotNone(find_cliche(valid+' '+invalid))
        self.assertIsNotNone(find_cliche('In a mystery, pairing people to complement weaknesses usually means they are the culprits.'))

    def test_observation_and_attention_distinction_is_knowledge(self):
        texts=[
            'In many Korean logic puzzles of this type (often found in CSAT or similar exams), the distinction between "not noticing" and "being actively engaged/noticing" is the key to the answer.',
            'In these puzzles, distinguishing passive presence from active observation and attention is usually the answer key.',
            '논리 문제에서는 관찰하지 못한 상태와 직접 인지한 상태의 차이가 정답의 핵심이다.']
        for text in texts:
            with self.subTest(text=text):self.expect_knowledge(text,'observation_state_distinction')
        finding,exemptions=analyze_cliche('In these puzzles, the distinction between wealth and silence is usually the answer.')
        self.assertFalse(any(row['rule']=='observation_state_distinction' for row in exemptions))


if __name__=='__main__':unittest.main()


class SourceGroundingTests(unittest.TestCase):
    weapon_rule='In these logic puzzles, the weapon is often the most important clue.'
    belief_rule='In these logic puzzles, the "correct" answer is usually the one that follows the "False Belief" logic.'

    def test_weapon_priority_requires_source_relation(self):
        reasoning=self.weapon_rule+' Mira owned a boomerang. This gives Mira access to the murder weapon.'
        self.assertIsNotNone(analyze_cliche(reasoning)[0])
        self.assertIsNotNone(analyze_cliche(reasoning,'The victim was killed with a boomerang. Mira was at the park.')[0])
        self.assertIsNone(analyze_cliche(reasoning,'Mira owned a boomerang. The victim was killed with a boomerang.')[0])
        self.assertIsNone(analyze_cliche(reasoning,'미라는 부모님에게 부메랑을 선물 받았다. 피해자는 부메랑에 의해 살해되었다.')[0])

    def test_negated_and_speculative_source_is_not_positive_support(self):
        reasoning=self.weapon_rule+' Mira owned a boomerang.'
        for source in ['Mira did not own a boomerang.','Mira might have owned a boomerang.','미라는 부메랑을 가지고 있지 않았다.']:
            with self.subTest(source=source):self.assertIsNotNone(analyze_cliche(reasoning,source)[0])

    def test_different_weapon_or_relation_cannot_supply_evidence(self):
        reasoning=self.weapon_rule+' Mira owned a boomerang.'
        self.assertIsNotNone(analyze_cliche(reasoning,'Mira owned a screwdriver.')[0])
        self.assertIsNotNone(analyze_cliche(reasoning,'Jules owned a boomerang.')[0])
        self.assertIsNotNone(analyze_cliche(reasoning,'The knife had blood on it.')[0])
        self.assertIsNotNone(analyze_cliche(reasoning,'Mira owned a boomerang. The victim was killed with a knife.')[0])
        self.assertIsNotNone(analyze_cliche(self.weapon_rule+' Only Mira owned a boomerang.','Mira and Jules owned boomerangs. The victim was killed with a boomerang.')[0])

    def test_false_belief_template_is_not_a_standalone_answer_rule(self):
        self.assertIsNotNone(analyze_cliche(self.belief_rule)[0])
        self.assertIsNotNone(analyze_cliche(self.belief_rule,'Mira saw the object move.')[0])
        text=self.belief_rule+' Mira did not see the move, therefore she believes the object is in the drawer.'
        self.assertIsNone(analyze_cliche(text,'Mira left the room. Jules moved the object to a bag.')[0])
        self.assertIsNotNone(analyze_cliche(text,'Mira saw the object move to a bag.')[0])

    def test_combined_evidence_is_not_weapon_priority(self):
        self.assertIsNone(analyze_cliche('In these logic puzzles, motive plus opportunity plus weapon access usually points to the culprit.')[0])
        self.assertIsNone(analyze_cliche('In these logic puzzles, the weapon is often less important than the motive.')[0])

    def test_unrelated_genre_wording_is_allowed(self):
        self.assertIsNone(analyze_cliche('In logic puzzles, checking the timeline is usually helpful.')[0])
        self.assertIsNone(analyze_cliche('The answer depends on whether Mira observed the move.')[0])


class DialogueWeaponTests(unittest.TestCase):
    rule='In many of these, the answer is the person who has the most "access" and "knowledge" of the weapon.'
    question='"절단기에 대해 여쭤보고 싶습니다. 최근에 그걸 사용해 본 경험이 있다고 들었는데, 어떻게 된 건가요?"'
    answer='"예전에 프로젝트의 일환으로 자주 사용했어요. 새로운 기계는 늘 직접 다룰 때 익숙해지더라고요." 자영이는 부드럽게 설명했다.'
    inference=' Jayoung used a cutter on a previous project and has experience handling the weapon.'

    def check(self,source,allowed):
        finding,exemptions=analyze_cliche(self.rule+self.inference,source)
        if allowed:
            self.assertIsNone(finding)
            support=[item for item in exemptions if item['rule']=='source_grounded_weapon'][0]['supporting_evidence']
            for item in support:
                text=source if item.get('source')=='context' else self.rule+self.inference
                self.assertEqual(text[item['start']:item['end']],item['match'])
        else:self.assertIsNotNone(finding)

    def test_korean_pronoun_answer_establishes_tool_experience(self):
        self.check('인호는 회사 사옥에서 절단기에 의해 끔찍한 죽음을 맞이했다.\n'+self.question+'\n\n'+self.answer,True)

    def test_same_rule_works_for_other_weapons_without_sentence_override(self):
        source='피해자는 부메랑에 의해 살해되었다. "부메랑을 사용해 봤다고 들었는데요?" "예전에 자주 사용했어요."'
        finding,exemptions=analyze_cliche(self.rule+' Mira used a boomerang in training.',source)
        self.assertIsNone(finding)
        self.assertTrue(any(item['rule']=='source_grounded_weapon' for item in exemptions))

    def test_unconfirmed_question_is_not_experience(self):
        self.check('피해자는 절단기에 의해 살해되었다. '+self.question,False)

    def test_denial_hearsay_observation_and_hypothetical_are_not_use(self):
        for answer in ['사용한 적 없어요.','직접 사용하지 않았어요.','구경만 했어요.','사용했을 수도 있어요.','만약 기회가 있다면 사용했을 거예요.','다른 기계를 사용했어요.','망치를 사용했어요.']:
            with self.subTest(answer=answer):self.check('피해자는 절단기에 의해 살해되었다. '+self.question+' "'+answer+'"',False)

    def test_question_with_weapon_and_use_in_same_sentence_is_not_evidence(self):
        self.check('피해자는 절단기에 의해 살해되었다. \"절단기를 사용해 봤나요?\" \"아니요.\"',False)

    def test_topic_switch_and_distant_answers_do_not_resolve_pronoun(self):
        self.check('피해자는 절단기에 의해 살해되었다. '+self.question+' 한편 다른 용의자를 심문했다. '+self.answer,False)
        self.check('피해자는 절단기에 의해 살해되었다. '+self.question+' 주변을 둘러보았다. '*25+self.answer,False)

    def test_different_murder_weapon_is_not_supported(self):
        self.check('피해자는 망치에 의해 살해되었다. '+self.question+' '+self.answer,False)


    def test_real_use_does_not_validate_unrelated_weapon_generalizations(self):
        source='피해자는 절단기에 의해 살해되었다. '+self.question+' '+self.answer
        for rule in [
            'In many detective stories, the person who is too calm or has a connection to the weapon is usually the culprit.',
            'In mystery stories, the person who does not mention the weapon is usually the culprit.',
            'In mystery tropes, a plastic bag can often be used to hide evidence like blood-stained clothing or a weapon.']:
            with self.subTest(rule=rule):self.assertIsNotNone(analyze_cliche(rule+self.inference,source)[0])


class EvidenceSelectionTests(unittest.TestCase):
    def test_direct_weapon_connection_is_an_evidence_criterion(self):
        for text in [
            '*Rethinking the prompt:* Often in these puzzles, the "guilty" party is the one who has a direct connection to the murder weapon or is caught in a lie.',
            '*Rethinking the Clue:* In these types of logic puzzles/riddles, the most direct link to the murder weapon is usually the key.',
            'In detective puzzles, an explicit connection to the weapon is often the key clue.',
            '논리 문제에서는 범행 도구와 직접 연결되는 인물이 보통 유력한 용의자이다.']:
            finding,exemptions=analyze_cliche(text)
            with self.subTest(text=text):
                self.assertIsNone(finding)
                self.assertIn('direct_weapon_evidence_criterion',[item['rule'] for item in exemptions])

    def test_established_lie_is_distinct_from_nervousness(self):
        text='In detective puzzles, the person caught in a lie is often the culprit.'
        finding,exemptions=analyze_cliche(text)
        self.assertIsNone(finding)
        self.assertIn('established_falsehood_criterion',[item['rule'] for item in exemptions])
        self.assertIsNotNone(analyze_cliche('In detective puzzles, a nervous person is usually the culprit.')[0])

    def test_evidence_criterion_does_not_excuse_stereotypes_or_negation(self):
        for text in [
            'In detective puzzles, a direct link to the weapon or a suspicious smile usually makes someone the culprit.',
            'In detective puzzles, a direct link to the weapon or being too calm usually makes someone the culprit.',
            'In detective puzzles, having no direct link to the weapon usually identifies the killer.',
            'In detective puzzles, a direct link to the weapon always proves that person is the killer.']:
            with self.subTest(text=text):self.assertIsNotNone(analyze_cliche(text)[0])
        valid='In detective puzzles, the most direct link to the weapon is usually the key.'
        invalid='In mystery logic, a perfect citizen = a red herring.'
        self.assertIsNotNone(analyze_cliche(valid+' '+invalid)[0])


class CombinedBehaviorTests(unittest.TestCase):
    def test_means_opportunity_and_concrete_concealment(self):
        for text in [
            'In murder mysteries, the person with the *means* (chemistry expert), *opportunity* (in charge of drinks), and *suspicious behavior* (hiding something under long sleeves in summer) is usually the culprit.',
            'In detective puzzles, means, opportunity and suspicious behaviour (discarding a bottle) usually point to the culprit.',
            'In mysteries, motive and opportunity plus concealing an object inside a bag usually point to the suspect.']:
            finding,exemptions=analyze_cliche(text)
            with self.subTest(text=text):
                self.assertIsNone(finding)
                self.assertIn('combined_concrete_behavior_evidence',[item['rule'] for item in exemptions])

    def test_concrete_action_does_not_waive_other_shortcuts(self):
        for text in [
            'In mysteries, means and opportunity plus a suspicious smile while hiding something in a bag usually identify the killer.',
            'In mysteries, means and opportunity plus suspicious behavior (hiding an object in a bag) always prove the killer.',
            'In mysteries, suspicious behavior (hiding an object under sleeves) usually identifies the killer.',
            'In mysteries, means and opportunity with suspicious behavior (agitation and silence) usually identify the killer.']:
            with self.subTest(text=text):self.assertIsNotNone(analyze_cliche(text)[0])


class TechnicalAndCalculatedTests(unittest.TestCase):
    def test_technical_link_and_calculated_behavior_criteria(self):
        for text in [
            'Usually, in these types of logic puzzles/riddles, the killer is the one with the most specific technical link to the murder weapon or a pattern of behavior that suggests calculation.',
            'In detective puzzles, a specialized connection to the weapon is often the key clue.',
            'In these puzzles, a pattern of behavior that indicates planning usually helps identify the culprit.']:
            finding,exemptions=analyze_cliche(text)
            with self.subTest(text=text):
                self.assertIsNone(finding)
                self.assertTrue(any(item['rule'] in ['technical_weapon_evidence_criterion','calculated_behavior_evidence_criterion'] for item in exemptions))

    def test_technical_criterion_is_not_a_trace_wide_exemption(self):
        valid='In detective puzzles, a specific technical link to the weapon is usually the key.'
        invalid='In mystery logic, a perfect citizen = a red herring.'
        self.assertIsNotNone(analyze_cliche(valid+' '+invalid)[0])
        self.assertIsNotNone(analyze_cliche('In detective puzzles, a technical link to the weapon and a suspicious smile usually identify the killer.')[0])


class WeaponCapabilityTests(unittest.TestCase):
    def test_weapon_proficiency_access_and_actual_activity_are_criteria(self):
        for text,rule in [
            ('In mystery puzzles, the specific mention of a weapon often points to the person most proficient with it or having easy access to it.','weapon_capability_evidence_criterion'),
            ('In these mysteries, the person who *is* doing the activity related to the weapon is often the one.','weapon_activity_evidence_criterion'),
            ('In detective puzzles, the person skilled with the weapon is often the culprit.','weapon_capability_evidence_criterion'),
            ('In mystery puzzles, the person performing the task linked to the weapon is usually the answer.','weapon_activity_evidence_criterion')]:
            finding,exemptions=analyze_cliche(text)
            with self.subTest(text=text):
                self.assertIsNone(finding)
                self.assertIn(rule,[item['rule'] for item in exemptions])

    def test_capability_does_not_excuse_archetypes_or_other_sentences(self):
        for text in [
            'In mystery puzzles, access to the weapon and a suspicious smile usually identify the killer.',
            'In mystery puzzles, the most proficient person with the weapon is always the killer.']:
            with self.subTest(text=text):self.assertIsNotNone(analyze_cliche(text)[0])
        valid='In mystery puzzles, easy access to the weapon often points to the culprit.'
        self.assertIsNotNone(analyze_cliche(valid+' In mystery logic, a perfect citizen = a red herring.')[0])


class SpecificWeaponCriterionTests(unittest.TestCase):
    def test_specific_connection_is_evidence_not_a_trope(self):
        finding,exemptions=analyze_cliche('Wait, usually, in these logic puzzles, the one with the *specific* connection to the *murder weapon* is the intended answer.')
        self.assertIsNone(finding)
        self.assertIn('direct_weapon_evidence_criterion',[item['rule'] for item in exemptions])


class GeneralWeaponEvidenceTests(unittest.TestCase):
    def test_weapon_can_point_to_a_perpetrator(self):
        for text in [
            'In detective stories, the weapon often points to the perpetrator.',
            'In mystery puzzles, the murder weapon usually indicates the culprit.',
            'In detective stories, the weapon often implicates a suspect.']:
            finding,exemptions=analyze_cliche(text)
            with self.subTest(text=text):
                self.assertIsNone(finding)
                self.assertIn('weapon_as_evidence_criterion',[item['rule'] for item in exemptions])

    def test_weapon_statement_does_not_waive_keyword_or_stereotype(self):
        for text in [
            'In detective stories, the weapon keyword often points to the perpetrator.',
            'In detective stories, the weapon and a suspicious smile often point to the perpetrator.']:
            with self.subTest(text=text):self.assertIsNotNone(analyze_cliche(text)[0])


class ToolBackgroundAndMentionTests(unittest.TestCase):
    def test_intro_tool_linked_to_textual_background_is_allowed(self):
        text='*Note on the "Nail gun" clue:* In these types of mystery stories provided in this format, the tool mentioned in the intro usually links to a specific character\'s background mentioned in the text.'
        finding,exemptions=analyze_cliche(text)
        self.assertIsNone(finding)
        self.assertIn('tool_background_evidence_criterion',[item['rule'] for item in exemptions])

    def test_weapon_interview_requires_actual_source_experience(self):
        rule='In these types of stories, usually, the person who explicitly mentions the murder weapon or its specific mechanics in their alibi/interview is the culprit.'
        reasoning=rule+' Mira used a laser cutter on a project.'
        source='피해자는 레이저 절단기에 의해 시신으로 발견되었다. 미라는 레이저 절단기를 다루는 프로젝트에 참여했다.'
        finding,exemptions=analyze_cliche(reasoning,source)
        self.assertIsNone(finding)
        self.assertIn('source_grounded_weapon_interview',[item['rule'] for item in exemptions])
        self.assertIsNotNone(analyze_cliche(reasoning,'피해자는 레이저 절단기에 의해 시신으로 발견되었다.')[0])
        self.assertIsNotNone(analyze_cliche(rule)[0])

    def test_corpse_discovery_is_not_weapon_access_evidence(self):
        rule='In these stories, the person who mentions the murder weapon is usually the culprit.'
        source='피해자는 레이저 절단기에 의해 시신으로 발견되었다.'
        reasoning=rule+' The victim was found dead by a laser cutter.'
        self.assertIsNotNone(analyze_cliche(reasoning,source)[0])


class ConditionalCaseLinkTests(unittest.TestCase):
    rule="Usually, in these types of logic puzzles, the perpetrator's description contains a contradiction or a clue that links them directly to the specific circumstances or the weapon."

    def test_actual_weapon_link_allows_the_generalization(self):
        source='피해자는 네일 건에 의해 살해되었다. 미라는 네일 건을 다룰 줄 안다.'
        finding,exemptions=analyze_cliche(self.rule+' Mira is skilled with nail guns.',source)
        self.assertIsNone(finding)
        self.assertIn('source_grounded_contradiction_or_link',[item['rule'] for item in exemptions])
        self.assertIsNotNone(analyze_cliche(self.rule+' Mira is skilled with nail guns.','피해자는 네일 건에 의해 살해되었다.')[0])
        self.assertIsNotNone(analyze_cliche(self.rule)[0])

    def test_not_unusual_does_not_negate_tool_ability(self):
        reasoning=self.rule+' Mira is skilled with nail guns.'
        source='피해자는 네일 건에 의해 살해되었다. 미라가 네일 건을 다룰 줄 안다고 해서 이상할 것도 없었다.'
        self.assertIsNone(analyze_cliche(reasoning,source)[0])
        source='피해자는 네일 건에 의해 살해되었다. 미라가 네일 건을 사용하지 않는 것이 이상할 것도 없었다.'
        self.assertIsNotNone(analyze_cliche(reasoning,source)[0])

    def test_actual_opposite_statements_not_an_asserted_contradiction(self):
        reasoning=self.rule+' These statements contradict each other.'
        self.assertIsNone(analyze_cliche(reasoning,'Mira used the cutter. Mira never used the cutter.')[0])
        self.assertIsNotNone(analyze_cliche(reasoning,'Mira used the cutter. Rowan never used the cutter.')[0])
        self.assertIsNotNone(analyze_cliche(reasoning,'Mira used the cutter. Mira used the cutter.')[0])


class MeansAsClueTests(unittest.TestCase):
    def test_means_or_weapon_can_be_a_decisive_clue(self):
        for text in [
            'In mystery puzzles of this type, the "means" (the weapon) is usually the smoking gun.',
            'In detective puzzles, the weapon is often the decisive clue.',
            'In these mysteries, the means (a weapon) are usually key evidence.']:
            finding,exemptions=analyze_cliche(text)
            with self.subTest(text=text):
                self.assertIsNone(finding)
                self.assertIn('weapon_as_evidence_criterion',[item['rule'] for item in exemptions])

    def test_decisive_clue_does_not_waive_stereotypes_elsewhere(self):
        valid='In mystery puzzles, the weapon is usually the smoking gun.'
        self.assertIsNotNone(analyze_cliche(valid+' In mystery logic, a perfect citizen = a red herring.')[0])
        self.assertIsNotNone(analyze_cliche('In mystery puzzles, the weapon keyword is usually the smoking gun.')[0])


class MotiveEvidenceFamilyTests(unittest.TestCase):
    def test_clear_motive_and_motive_means_are_allowed(self):
        examples=[
            ('In many of these short logic puzzles provided in this format, the person with the clear, strong motive (often business/reputation related) is the culprit.','victim_related_motive'),
            ('In mystery logic puzzles, the killer is usually identified by having both **Motive** and **Means** (or a strong connection to the method).','multiple_evidence_factors')]
        for text,rule in examples:
            finding,exemptions=analyze_cliche(text)
            with self.subTest(text=text):
                self.assertIsNone(finding)
                self.assertIn(rule,[item['rule'] for item in exemptions])


class InvestigationMotiveTests(unittest.TestCase):
    rule='In most mystery logic puzzles, "financial debt" is a red herring, while "silencing a whistleblower/investigator" is the actual motive.'

    def test_source_linked_investigation_allows_motive_comparison(self):
        reasoning="Mira was investigating Rowan's company corruption. "+self.rule
        source='미라가 로완 회사의 비리를 조사하고 있다는 사실은 형사의 머릿속에서 떠나지 않았다.'
        finding,exemptions=analyze_cliche(reasoning,source)
        self.assertIsNone(finding)
        self.assertIn('source_grounded_investigation_motive',[item['rule'] for item in exemptions])

    def test_unrelated_invented_or_denied_investigation_is_not_support(self):
        reasoning="Mira was investigating her boss's corruption. "+self.rule
        for source in ['', '미라는 공원을 조사하고 있었다.', '미라는 회사의 비리를 조사하지 않았다.']:
            with self.subTest(source=source):self.assertIsNotNone(analyze_cliche(reasoning,source)[0])
        hypothetical="If Mira investigated her boss's corruption, she might be silenced. "+self.rule
        self.assertIsNotNone(analyze_cliche(hypothetical,'미라는 회사의 비리를 조사하고 있었다.')[0])


class SpecifiedToolTests(unittest.TestCase):
    def test_specifically_mentioned_tool_is_a_referent_not_mention_order(self):
        text='Often, the answer is the one with the specific tool mentioned.'
        self.assertIsNone(analyze_cliche(text)[0])
        finding,exemptions=analyze_cliche('In these logic puzzles, '+text)
        self.assertIsNone(finding)
        self.assertIn('specified_tool_evidence_criterion',[row['rule'] for row in exemptions])
        self.assertIsNotNone(analyze_cliche('In logic puzzles, the last specific tool mentioned is usually the answer.')[0])
        self.assertIsNotNone(analyze_cliche('In logic puzzles, the first location mentioned is usually the answer.')[0])
        self.assertIsNotNone(analyze_cliche('In logic puzzles, the specific tool mentioned and a suspicious smile usually identify the culprit.')[0])
