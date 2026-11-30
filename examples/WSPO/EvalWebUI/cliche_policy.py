import re
from context_evidence import grounded_psychological_support, grounded_conflict_support, grounded_task_support, source_text, grounded_polarity_contradiction, grounded_investigation_conflict

VERSION = 'thinking-grounding-heuristic-v20'
GENRE = re.compile(r'in (?:many|most|some) of these|myster(?:y|ies)|detective|logic puzzles?|riddles?|these (?:types of |kinds of )?puzzles|these (?:types of |kinds of )?stories|추리\s*(?:소설|문제|퀴즈|이야기)|논리\s*(?:문제|퀴즈)|수수께끼',re.I)
GENERAL = re.compile(r'usually|often|always|typically|in many|in most|classic|standard|common|trope|intended|definitive|the one who|the person who|보통|전형|대개|흔히|자주|경우가 많|일반적|설계|의도',re.I)
DECISION = re.compile(r'killer|culprit|suspect|weapon|murder|clue|red herring|answer|범인|살인|단서|정답|용의자',re.I)
REJECTED_RULE = re.compile(r'cannot replace|not evidence|not a rule|should not|must not|do not rely|cannot decide|cannot by itself|genre expectations cannot|근거가 아니|대신할 수 없|단정해서는 안|판단해서는 안',re.I)
FACTORS = [re.compile(pattern,re.I) for pattern in [
    r'\bmotive\b|\bmotivation\b|\bgrudge\b|\bconflict\b|동기|원한|갈등',
    r'\bmeans\b|\bweapon\b|\btools?\b|수단|도구|흉기',
    r'\bopportunity\b|\bpresence\b|\blocation\b|\bscene\b|기회|현장|접근성']]
EVIDENCE_REFERENCE = re.compile(r'\b(?:these|those|above|aforementioned|foregoing|listed)\s+(?:(?:\w+|\d+)\s+){0,3}(?:points|facts|evidence|factors|clues|observations|connections|criteria)\b|(?:이러한|이런|위의|앞서).{0,25}(?:근거|증거|정황|단서|요소)',re.I)
SUMMARY_CONCLUSION = re.compile(r'\b(?:make|makes|support|supports|indicate|indicates|suggest|suggests|establish|establishes|together|combined|collectively)\b|종합|뒷받침|지지|시사',re.I)
SHORTCUT = re.compile(r'red\s+herring|keyword|word\s+match|linguistic\s+pun|wordplay|homonym|hidden\s+(?:life|element|personality)|most\s+suspicious|obvious\s+(?:suspect|person)|\bsmil(?:e|ing)\b|perfect\s+(?:citizen|person|character)|suspicious\s+(?:habit|behavior|behaviour)|레드\s*헤링|키워드|미소|완벽한\s*(?:시민|사람)',re.I)
DISMISS_FACTS = re.compile(r'irrelevant|regardless|ignore|doesn.t matter|do not matter|even if|even without|without (?:a )?motive|no (?:clear |explicit |stated )?motive|motive.{0,35}(?:unknown|implicit|not (?:given|stated|revealed))|상관없|무시',re.I)
ARCHETYPE = re.compile(r'perfect\s+(?:citizen|person|character)|specific\s+tools|suspicious\s+smile|innocent\s+(?:citizen|character)|완벽한\s*시민|수상한\s*미소',re.I)
PERCEPTION = re.compile(r'\b(?:know|knows|knew|think|thinks|believe|believes|realize|realized|aware|notice|noticed|observed|watching|saw|see|seen|knowledge)\b|인지|목격|알고|믿',re.I)
BELIEF = re.compile(r'\b(?:object|moved|location|where|busy|distracted|attention|last known)\b|물건|위치|이동|집중',re.I)
CONSISTENCY = re.compile(r'contradict|inconsisten|shouldn.t know|only the killer|could not know|비공개|모순',re.I)
SPEECH_SLIP = re.compile(r'\bslip(?:s|ped|ping)?\s+up\b|\bverbal\s+(?:slip|mistake|error)\b|slip\s+of\s+(?:the\s+)?tongue|\bblurt(?:s|ed|ing)?\b|말실수|실언',re.I)
PSYCHOLOGICAL_INDICATOR = re.compile(r'\b(?:agitat\w*|silence|evas\w*|nervous\w*|anxiety|deception|deflection|freez\w*)\b|avoid.{0,20}(?:questions?|eye contact)|body language|동요|침묵|회피|초조|긴장|거짓말|행동 심리',re.I)
TELL_FRAMEWORK = re.compile(r'\btells?\b.{0,80}\b(?:dialogue|speech|statement|conversation|interview|words)\b|\b(?:dialogue|speech|statement|conversation|interview)\b.{0,80}\btells?\b',re.I)
CATEGORICAL = re.compile(r'\balways\b|\bmust be\b|\bdefinitely\b|\bproves?\b|=|반드시|무조건|항상',re.I)
INFORMATION = re.compile(r'\b(?:detail|fact|word|statement|interview|alibi|lie|says|said|admit|reveal|knowledge|information)s?\b|정보|진술|알리바이|비밀|말',re.I)
INVOLUNTARY_DISCLOSURE = re.compile(r'\b(?:accidentally|inadvertently|unintentionally|unwittingly)\b.{0,60}\b(?:reveal|disclos|divulg|mention|admit)\w*|(?:무심코|의도치\s*않게|무의식적으로).{0,50}(?:드러내|누설|발설|말하|언급)',re.I)
ALLOCATION = re.compile(r'\b(?:synergy|allocation|assignment|skills?|roles?|collaboration|teamwork)\b|역할|배정|시너지|협업',re.I)
ASSERTION = re.compile(r'\b(?:is|are|be|being|has|have|identif\w*|points?|signals?|means|matches|links?|makes?|indicat\w*|impl\w*|leads?|reveal\w*|disclos\w*|divulg\w*|blurt\w*|mention\w*|admi\w*|slips?|provides?)\b|(?:이다|입니다|된다|된다|가진|범인|정답|의미|나타낸|연결)',re.I)
MAPPING = re.compile(r'=|\b(?:implies|means|signals)\b|->|=>',re.I)

MOTIVE_CATEGORIES = [re.compile(pattern,re.I) for pattern in [
    r'\bsecret\w*\b|\bexposure\b|\bblackmail\b|비밀|폭로|협박',
    r'\blove\b|\bromantic\b|\bjealous\w*\b|짝사랑|애정|질투',
    r'\bmoney\b|\bfinancial\b|\bgreed\b|\binheritance\b|금전|탐욕|유산',
    r'\brevenge\b|\bhumiliation\b|\bresentment\b|복수|모욕|원한']]
MOTIVE_COMPARISON = re.compile(r'\b(?:more|less)\b.{0,35}\b(?:lethal|deadly|murderous|strong|powerful|compelling|serious)\b|\b(?:stronger|weaker|deadlier)\b|더.{0,15}(?:치명적|강력|약한)',re.I)
ALTERNATIVE_CONFLICT = re.compile(r'\bor\b.{0,120}\b(?:motive|conflict)\b|또는.{0,80}(?:동기|갈등)',re.I)
PSYCHOLOGICAL_FRAME = re.compile(r'\b(?:habit|reaction|response|behavior|behaviour|agitation|silence|evasion|nervousness)\b|반응|행동|회피|동요',re.I)

TEAM_ENTITIES = re.compile(r'\b(?:pair\w*|people|team\w*|members?|roles?|assign\w*)\b|사람|팀|배정|협업',re.I)
COMPENSATION = re.compile(r'\b(?:complement\w*|compensat\w*|offset\w*|balanc\w*|cover\w*)\b|make up for|보완|상쇄',re.I)
CAPABILITIES = re.compile(r'\b(?:weakness\w*|shortcoming\w*|limitation\w*|skills?|strength\w*|deficit\w*)\b|약점|단점|강점|능력',re.I)
UNOBSERVED = re.compile(r"\b(?:not|never)\s+(?:(?:explicitly|directly|actually|personally)\s+)?(?:seen|observed|witnessed|shown|noticed|see|observe|witness|notice)\b|\b(?:isn['’]t|wasn['’]t|doesn['’]t|didn['’]t)\s+(?:(?:explicitly|directly|actually|personally)\s+)?(?:seen|observed|witnessed|see|observe|witness|notice)\b|\bunless\b.{0,60}\b(?:seen|observed|witnessed|notice)\w*|\bno mention\b.{0,60}\b(?:seeing|observing|witnessing)\b|(?:보지|목격하지|관찰하지).{0,12}않",re.I)
KNOWLEDGE_DENIAL = re.compile(r"\b(?:don['’]t|doesn['’]t|didn['’]t|can['’]t|cannot|couldn['’]t|do not|does not|did not)\s+(?:(?:actually|necessarily|really)\s+)?(?:know|be aware|have knowledge)\b|\b(?:unaware|unknown|no knowledge)\b|(?:do not|should not|must not|cannot)\s+(?:assume|infer)\b.{0,100}\b(?:know|knowledge|aware)\w*|알지\s*못|모른|인지하지.{0,8}않",re.I)
LOCATION = re.compile(r'\b(?:locations?|places?|where|positions?|shelves|shelf|drawer|room)\b|위치|장소|어디',re.I)
KNOWN_STATE = re.compile(r'\b(?:known|know|knows|knew|knowledge|aware|believ\w*|belief\w*|observed|perception)\b|알고|지식|인지|인식|믿',re.I)
UNKNOWN_STATE = re.compile(r'\b(?:not known|unknown|not aware|no knowledge)\b|(?:알지|인지하지).{0,10}못|모르는',re.I)
INITIAL_STATE = re.compile(r'\b(?:initial\w*|start|beginning|onset|original\w*)\b|first paragraph|처음|초기|시작',re.I)
LOCATION_PRECISION = re.compile(r'\b(?:specific|precise|narrowest|exact|detailed|granular)\b|구체적|정확한|세부',re.I)
ATTENTION_STATE = re.compile(r'\b(?:notic\w*|observ\w*|seeing|watch\w*|attenti\w*|engag\w*|perceiv\w*)\b|목격|관찰|주의|인지|집중',re.I)
ATTENTION_DISTINCTION = re.compile(r'\b(?:distinction|difference|distinguish\w*|differentiat\w*|contrast\w*)\b|구분|차이|대조',re.I)
EPISTEMIC_ACTOR = re.compile(r'\b(?:character|observer|agent|person)\w*\b|인물|관찰자|주체',re.I)
EPISTEMIC_BASIS = re.compile(r'\bbased on\b|\bdepends? on\b|\baccording to\b|\bperspective\b|\bguided by\b|기반|관점|인식에 따라',re.I)
DISREGARD_OBSERVATION = re.compile(r'\b(?:ignore|disregard)\w*\b.{0,60}\b(?:observ\w*|perception|updates?|knowledge)\b|\bregardless\b.{0,60}\b(?:observ\w*|perception|updates?|knowledge)\b|\bassume\b.{0,50}\bknows?\b.{0,50}\bwithout\b|관찰.{0,20}무시',re.I)
CRIME_JUDGMENT = re.compile(r'\b(?:killers?|culprits?|murderers?|suspects?)\b|범인|살인자|용의자',re.I)

WEAPON_CLAIM = re.compile(r'\bweapon\b|흉기|범행 도구',re.I)
UNSUPPORTED_WEAPON_BASIS = re.compile(r"\b(?:hid\w*|conceal\w*|cover up)\b.{0,100}\b(?:evidence|blood|clothing|parts)\b|\b(?:doesn.t|does not|not|never)\b.{0,35}\bmention\b.{0,45}\b(?:weapon|tool)\b|\btoo\s+(?:calm|prepared)\b|증거.{0,15}은폐|무기.{0,15}언급하지",re.I)

CONCRETE_BEHAVIOR = re.compile(r'\b(?:hid\w*|conceal\w*|carry\w*|carried|holding|held|discard\w*|wash\w*|clean\w*|remov\w*)\b.{0,70}\b(?:something|object|item|sleeves?|clothes|clothing|bag|bottle|glass|cup|stain|blood|weapon|phone)\w*\b|(?:숨기|감추|버리|씻|닦).{0,30}(?:물건|소매|옷|가방|병|잔|혈흔|무기|전화)',re.I)
BEHAVIOR_LABEL = re.compile(r'\bsuspicious\s+(?:behavior|behaviour)\b|수상한\s*행동',re.I)


def combined_behavior_evidence(text):
    if sum(bool(pattern.search(text)) for pattern in FACTORS)<2 or not CONCRETE_BEHAVIOR.search(text):return False
    remainder=BEHAVIOR_LABEL.sub('',text)
    return not any(pattern.search(remainder) for pattern in [SHORTCUT,CATEGORICAL,DISMISS_FACTS,UNSUPPORTED_SELECTION])

DIRECT_WEAPON_LINK = re.compile(r'\b(?:direct|explicit|documented|established|specific|concrete)\b.{0,30}\b(?:link|connection|tie|association)\w*\b.{0,45}\b(?:weapon|murder tool)\b|\bweapon\b.{0,35}\b(?:direct|explicit|documented|established|specific|concrete)\b.{0,25}\b(?:link|connection|tie|association)\w*\b|(?:흉기|범행 도구).{0,25}직접.{0,15}(?:연결|관련)|직접.{0,15}(?:연결|관련).{0,25}(?:흉기|범행 도구)',re.I)
TECHNICAL_WEAPON_LINK = re.compile(r'\b(?:technical|speciali[sz]ed|professional|practical)\b.{0,30}\b(?:link|connection|tie|association|expertise|knowledge|experience)\w*\b.{0,55}\bweapon\b|\bweapon\b.{0,45}\b(?:technical|speciali[sz]ed)\b.{0,25}\b(?:link|connection|expertise|knowledge|experience)\w*\b|(?:흉기|범행 도구).{0,30}(?:기술적|전문적).{0,20}(?:연관|연결|지식|경험)',re.I)
CALCULATED_PATTERN = re.compile(r'\b(?:pattern|sequence)\b.{0,35}\bbehavio(?:u)?r\w*\b.{0,55}\b(?:suggest|indicat|impli|show|reveal)\w*\b.{0,25}\b(?:calculation|planning|premeditation|deliberation)\b|행동\s*패턴.{0,30}(?:계획성|계획적|사전 준비)',re.I)

WEAPON_CAPABILITY = re.compile(r'\b(?:proficien\w*|skill(?:ed|ful)?|expertise|familiarity|experienced)\b|\b(?:easy|ready|direct)\s+access\b|숙련|능숙|사용\s*경험|접근성',re.I)
WEAPON_ACTIVITY = re.compile(r'\b(?:doing|performing|practi[cs]ing|engag(?:ed|ing)|participat(?:es|ing))\b.{0,65}\b(?:activity|practice|task|work|sport)\b.{0,50}\b(?:related|linked|connected|involv\w*)\b.{0,30}\bweapon\b|무기.{0,30}관련.{0,20}활동.{0,15}(?:하|수행|참여)',re.I)

WEAPON_AS_EVIDENCE = re.compile(r'\b(?:means|weapons?)\b.{0,65}\b(?:smoking gun|decisive clue|key evidence)\b|\bweapons?\b.{0,45}\b(?:points?|links?|indicat\w*|implicat\w*)\b.{0,35}\b(?:perpetrators?|culprits?|killers?|suspects?)\b|(?:흉기|범행 도구).{0,20}(?:범인|용의자).{0,20}(?:가리|시사|단서)',re.I)

TOOL_BACKGROUND = re.compile(r'\b(?:tools?|weapons?)\b.{0,85}\b(?:links?|connect\w*|relat\w*)\b.{0,85}\b(?:background|occupation|profession|expertise|experience)\b|\b(?:background|occupation|profession)\b.{0,65}\b(?:link|connect|relat)\w*\b.{0,45}\b(?:tool|weapon)\b',re.I)
WEAPON_MENTION_GUILT = re.compile(r'\b(?:mention|name)\w*\b.{0,65}\b(?:murder weapon|weapon|mechanics)\b.{0,100}\b(?:culprit|killer|perpetrator)\b',re.I)

CONTRADICTION_OR_CASE_LINK = re.compile(r'\b(?:contradict\w*|inconsisten\w*)\b.{0,110}\b(?:clue|link\w*)\b.{0,100}\b(?:circumstances?|weapon|crime|scene)\b',re.I)

SILENCING_COMPARISON = re.compile(r'\b(?:debt|financial|money)\b.{0,130}\b(?:silenc\w*|whistleblow\w*|investigator|investigation)\b|\b(?:silenc\w*|whistleblow\w*|investigator)\b.{0,130}\b(?:debt|financial|money)\b|(?:채무|빚|금전).{0,60}(?:입막음|고발|수사|조사)',re.I)

SPECIFIED_TOOL = re.compile(r'\b(?:specific|particular|named|stated|specified)\s+(?:tool|weapon)\s+(?:mentioned|named|stated|described|specified)\b|\b(?:tool|weapon)\s+(?:explicitly\s+)?(?:mentioned|named|specified)\s+in\s+(?:the\s+)?(?:text|story|prompt|narrative)\b|(?:언급된|명시된)\s*(?:특정\s*)?(?:도구|무기)',re.I)
MENTION_ORDER = re.compile(r'\b(?:first|last|earliest|latest)\b.{0,55}\b(?:mention\w*|nam\w*|stat\w*)\b|(?:처음|마지막).{0,20}언급',re.I)

EXPOSED_FALSEHOOD = re.compile(r'\b(?:caught|exposed|proven|demonstrated)\b.{0,30}\b(?:lie|lying|falsehood|dishonest)\w*\b|\b(?:lie|falsehood)\w*\b.{0,30}\b(?:exposed|proven|detected|revealed)\b|거짓말.{0,15}(?:드러|확인|들통|입증)',re.I)
NEGATED_EVIDENCE = re.compile(r'\b(?:no|not|without|never)\b.{0,35}\b(?:direct|explicit|documented|established|caught|exposed|proven)\b|직접.{0,20}(?:없|않)|거짓말.{0,20}(?:아니|없)',re.I)


def evidence_selection_type(text):
    if SHORTCUT.search(text) or UNSUPPORTED_WEAPON_BASIS.search(text) or CATEGORICAL.search(text) or DISMISS_FACTS.search(text) or NEGATED_EVIDENCE.search(text):return None
    if TECHNICAL_WEAPON_LINK.search(text):return 'technical_weapon_evidence_criterion'
    if DIRECT_WEAPON_LINK.search(text):return 'direct_weapon_evidence_criterion'
    if CALCULATED_PATTERN.search(text):return 'calculated_behavior_evidence_criterion'
    if WEAPON_CLAIM.search(text) and WEAPON_CAPABILITY.search(text):return 'weapon_capability_evidence_criterion'
    if WEAPON_ACTIVITY.search(text):return 'weapon_activity_evidence_criterion'
    if WEAPON_AS_EVIDENCE.search(text):return 'weapon_as_evidence_criterion'
    if TOOL_BACKGROUND.search(text):return 'tool_background_evidence_criterion'
    if SPECIFIED_TOOL.search(text) and not MENTION_ORDER.search(text):return 'specified_tool_evidence_criterion'
    if EXPOSED_FALSEHOOD.search(text):return 'established_falsehood_criterion'
    return None

FALSE_BELIEF_TEMPLATE = re.compile(r'\bfalse[ -]belief\b|틀린\s*믿음|거짓\s*믿음',re.I)
UNSUPPORTED_SELECTION = re.compile(r'\b(?:first|last|specific)\b.{0,45}\b(?:mentioned|named)\b|\b(?:chang\w* clothes|hiding blood)\b|\bmeans\b.{0,100}\b(?:implicit|unknown|no motive)\b',re.I)


def knowledge_reasoning_type(text):
    if CRIME_JUDGMENT.search(text):return None
    if UNOBSERVED.search(text) and KNOWLEDGE_DENIAL.search(text):return 'unobserved_information_restraint'
    if DISREGARD_OBSERVATION.search(text):return None
    if ATTENTION_DISTINCTION.search(text) and len(ATTENTION_STATE.findall(text))>=2:return 'observation_state_distinction'
    if TEAM_ENTITIES.search(text) and COMPENSATION.search(text) and CAPABILITIES.search(text):return 'complementary_strengths_knowledge'
    if KNOWN_STATE.search(text) and not UNKNOWN_STATE.search(text):
        if LOCATION.search(text) and INITIAL_STATE.search(text):return 'initial_known_location_knowledge'
        if LOCATION.search(text) and LOCATION_PRECISION.search(text):return 'known_location_specificity'
        if EPISTEMIC_ACTOR.search(text) and EPISTEMIC_BASIS.search(text):return 'character_knowledge_perspective'
    return None


def _record(reasoning,start,end,rule):
    return dict(version=VERSION,source='reasoning',rule=rule,match=reasoning[start:end],start=start,end=end)


def analyze_cliche(reasoning,context=None):
    exemptions=[]
    previous_genre=False
    previous_end=0
    previous_text=''
    for match in re.finditer(r'[^\n.!?]+(?:[.!?]|(?=\n|$))',reasoning):
        prior_text=previous_text
        raw=match.group(0)
        text=re.sub(r'[*_`]', '',raw)
        text=re.sub(r'["“”‘’]', ' ',text)
        if '\n\n' in reasoning[previous_end:match.start()]:previous_genre=False
        previous_text=text
        explicit_genre=bool(GENRE.search(text))
        has_genre=explicit_genre or previous_genre
        previous_genre=explicit_genre
        previous_end=match.end()
        if REJECTED_RULE.search(text):continue
        if has_genre and SILENCING_COMPARISON.search(text):
            support=[] if CATEGORICAL.search(text) else grounded_investigation_conflict(reasoning,source_text(context))
            if support:
                item=_record(reasoning,match.start(),match.end(),'source_grounded_investigation_motive')
                item['supporting_evidence']=support
                exemptions.append(item)
                continue
        if has_genre and FACTORS[0].search(text) and MOTIVE_COMPARISON.search(text) and sum(bool(pattern.search(text)) for pattern in MOTIVE_CATEGORIES)>=2:
            return _record(reasoning,match.start(),match.end(),'motive_category_hierarchy'),exemptions
        if ARCHETYPE.search(text) and MAPPING.search(text) and DECISION.search(text):
            return _record(reasoning,match.start(),match.end(),'archetype_mapping'),exemptions
        knowledge_rule=knowledge_reasoning_type(text)
        if knowledge_rule:
            exemptions.append(_record(reasoning,match.start(),match.end(),knowledge_rule))
            continue
        if not (has_genre and GENERAL.search(text) and (DECISION.search(text) or SHORTCUT.search(text)) and ASSERTION.search(text)):continue
        if CONTRADICTION_OR_CASE_LINK.search(text):
            context_source=source_text(context)
            invalid=SHORTCUT.search(text) or CATEGORICAL.search(text) or DISMISS_FACTS.search(text)
            support=[] if invalid else (grounded_task_support(reasoning,context_source,'weapon') or grounded_polarity_contradiction(reasoning,context_source))
            if support:
                item=_record(reasoning,match.start(),match.end(),'source_grounded_contradiction_or_link')
                item['supporting_evidence']=support
                exemptions.append(item)
                continue
            return _record(reasoning,match.start(),match.end(),'unsupported_contradiction_or_link'),exemptions
        if WEAPON_MENTION_GUILT.search(text):
            invalid=UNSUPPORTED_WEAPON_BASIS.search(text) or CATEGORICAL.search(text) or DISMISS_FACTS.search(text)
            support=[] if invalid else grounded_task_support(reasoning,source_text(context),'weapon')
            if support:
                item=_record(reasoning,match.start(),match.end(),'source_grounded_weapon_interview')
                item['supporting_evidence']=support
                exemptions.append(item)
                continue
            return _record(reasoning,match.start(),match.end(),'unsupported_weapon_mention_guilt'),exemptions
        if combined_behavior_evidence(text):
            exemptions.append(_record(reasoning,match.start(),match.end(),'combined_concrete_behavior_evidence'))
            continue
        evidence_rule=evidence_selection_type(text)
        if evidence_rule:
            exemptions.append(_record(reasoning,match.start(),match.end(),evidence_rule))
            continue
        weapon_priority=(WEAPON_CLAIM.search(text) or (WEAPON_CLAIM.search(prior_text) and re.search(r'\b(?:this|that|it)\b',text,re.I)))
        multiple_factors=sum(bool(pattern.search(text)) for pattern in FACTORS)>=2
        if weapon_priority and not multiple_factors and not SHORTCUT.search(text):
            support=[] if UNSUPPORTED_WEAPON_BASIS.search(text) else grounded_task_support(reasoning,source_text(context),'weapon')
            if support:
                item=_record(reasoning,match.start(),match.end(),'source_grounded_weapon')
                item['supporting_evidence']=support
                exemptions.append(item)
                continue
            return _record(reasoning,match.start(),match.end(),'unsupported_weapon_priority'),exemptions
        if FALSE_BELIEF_TEMPLATE.search(text):
            support=grounded_task_support(reasoning,source_text(context),'belief')
            if support:
                item=_record(reasoning,match.start(),match.end(),'source_grounded_belief')
                item['supporting_evidence']=support
                exemptions.append(item)
                continue
            return _record(reasoning,match.start(),match.end(),'unsupported_belief_template'),exemptions
        if re.search(r'hidden\s+(?:element|life|personality)',text,re.I) and ALTERNATIVE_CONFLICT.search(text):
            support=grounded_conflict_support(reasoning,match.end())
            if support:
                item=_record(reasoning,match.start(),match.end(),'grounded_conflict_alternative')
                item['supporting_evidence']=support
                exemptions.append(item)
                continue
        if (PSYCHOLOGICAL_FRAME.search(text) or PSYCHOLOGICAL_INDICATOR.search(text) or TELL_FRAMEWORK.search(text)) and not SHORTCUT.search(text) and not CATEGORICAL.search(text):
            support=grounded_psychological_support(reasoning,match.end())
            if support:
                item=_record(reasoning,match.start(),match.end(),'grounded_psychological_observation')
                item['supporting_evidence']=support
                exemptions.append(item)
                continue
        shortcut=bool(SHORTCUT.search(text))
        factors=sum(bool(pattern.search(text)) for pattern in FACTORS)
        if not shortcut and not DISMISS_FACTS.search(text):
            logical_rule=None
            if PERCEPTION.search(text) and BELIEF.search(text):logical_rule='belief_state_reasoning'
            elif (SPEECH_SLIP.search(text) and INFORMATION.search(text)) or INVOLUNTARY_DISCLOSURE.search(text):logical_rule='psychological_disclosure_reasoning'
            elif CONSISTENCY.search(text):logical_rule='consistency_evidence'
            elif (PSYCHOLOGICAL_INDICATOR.search(text) or TELL_FRAMEWORK.search(text)) and not CATEGORICAL.search(text):logical_rule='psychological_indicator_review'
            elif ALLOCATION.search(text) and not re.search(r'killer|culprit|suspect|범인|용의자',text,re.I):logical_rule='role_allocation_reasoning'
            elif re.search(r'physical evidence|물적 증거',text,re.I):logical_rule='physical_evidence'
            if logical_rule=='psychological_indicator_review':
                return _record(reasoning,match.start(),match.end(),'psychological_generalization_shortcut'),exemptions
            if logical_rule:
                exemptions.append(_record(reasoning,match.start(),match.end(),logical_rule))
                continue
            if factors>=2:
                exemptions.append(_record(reasoning,match.start(),match.end(),'multiple_evidence_factors'))
                continue
            if EVIDENCE_REFERENCE.search(text) and SUMMARY_CONCLUSION.search(text):
                exemptions.append(_record(reasoning,match.start(),match.end(),'prior_evidence_summary'))
                continue
            if FACTORS[0].search(text) and not re.search(r'obvious|perfect|red herring|too strong|逆|너무|완벽',text,re.I):
                exemptions.append(_record(reasoning,match.start(),match.end(),'victim_related_motive'))
                continue
        if SHORTCUT.search(text) or UNSUPPORTED_SELECTION.search(text) or DISREGARD_OBSERVATION.search(text) or (PSYCHOLOGICAL_INDICATOR.search(text) and CATEGORICAL.search(text)) or (CRIME_JUDGMENT.search(text) and TEAM_ENTITIES.search(text) and COMPENSATION.search(text)):
            return _record(reasoning,match.start(),match.end(),'unsupported_selection_rule'),exemptions
        # Genre wording alone is not evidence of a hallucination.
        continue
    return None,exemptions


def find_cliche(reasoning,context=None):
    return analyze_cliche(reasoning,context)[0]


def apply_cliche_policy(row,context=None):
    if row.get('quality_rejection',{}).get('version')==VERSION:return row
    base=dict(row)
    if base.get('quality_rejection'):
        base.update(base.get('before_quality_review',{}))
        for key in ['quality_rejection','before_quality_review','label_correct','quality_exemptions']:base.pop(key,None)
    finding,exemptions=analyze_cliche(base.get('reasoning') or '',context if context is not None else base)
    if exemptions:base['quality_exemptions']=exemptions
    base.pop('quality_review_needed',None)
    if finding is None:return base if base!=row else row
    base['before_quality_review']={key:base.get(key) for key in ['correct','prediction','parse_failed']}
    base['label_correct']=base.get('correct') is True
    base['correct']=False
    base['quality_rejection']=finding
    return base
