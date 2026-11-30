import re


SENTENCE = re.compile(r'[^\n.!?]+(?:[.!?]|(?=\n|$))')
TRIGGER = re.compile(r'\b(?:when|after|upon|asked|question(?:ed|s)?|hearing)\b|in response to|묻자|질문|말을 들|대답',re.I)
BEHAVIOR = re.compile(r'\b(?:froze|freeze|freezes|freezing|silent|silence|evas\w*|nervous\w*|flinch\w*)\b|avoid.{0,25}(?:eye contact|question)|chang\w*.{0,20}(?:subject|topic)|bit\w*.{0,15}nails|check\w*.{0,15}phone|얼어붙|회피|눈을? 피|손톱.{0,10}물어|전화를? 확인',re.I)
INTERPRETATION = re.compile(r'\b(?:suggest\w*|indicat\w*|impli\w*|confirm\w*|link\w*|because|therefore|evidence|clue|decept\w*|deflection)\b|sign of|시사|의미|단서|동요|거짓말',re.I)
HYPOTHETICAL = re.compile(r'^\W*(?:if|unless|suppose|imagine|hypothetically)\b|\b(?:might|would|could)\s+(?:freeze|react|avoid|reveal)|만약|가정',re.I)
RELATIONAL_EVENT = re.compile(r'\b(?:revealed|disclosed|exposed|leaked|shared|threatened|blackmailed|coerced|pressured|betrayed|rejected|owed|stole|accused)\b|(?:비밀|기밀).{0,30}(?:발설|누설|공개|밝혔)|협박|배신|압박',re.I)
CONFLICT_TOPIC = re.compile(r'\b(?:secret\w*|expos\w*|disclos\w*|leak\w*|private|confidential|scandal|reputation|business|debt|money|loss|investigation|corruption|shameful|humiliation)\b|비밀|기밀|금전|빚|손실|비리|폭로|갈등',re.I)
NEGATED_EVENT = re.compile(r'\b(?:did not|never|had not|not actually)\b.{0,45}\b(?:reveal|disclos|expos|threaten|blackmail|leak)\w*|(?:발설|누설|공개).{0,10}(?:않|없)',re.I)
PERSON = re.compile(r'\b(?:he|she|his|her|suspect|witness|interviewee)\b|그녀|그는|용의자|표정|손톱',re.I)
DECISIVE_CONFLICT = re.compile(r'\b(?:because|therefore|thus|hence|choose|select|prefer|conclusion|cause|stronger|clearer|more\s+(?:direct|specific|concrete)|reason)\b|due to|most likely|결론|때문|원인|직접적|갈등',re.I)
HIDDEN_BASIS = re.compile(r'\b(?:choose|select|answer|culprit|killer|conclusion|because|due to)\b.{0,100}\b(?:most hidden|most secretive|mysterious|hidden (?:element|life|personality))\b|\b(?:most hidden|most secretive|hidden (?:element|life|personality))\b.{0,80}\b(?:culprit|killer|answer)\b',re.I)


def sentences(reasoning,after=0):
    result=[]
    for match in SENTENCE.finditer(reasoning,after):
        text=re.sub(r'[*_`"“”‘’]', '',match.group(0))
        result.append(dict(text=text,match=match.group(0),start=match.start(),end=match.end()))
    return result


def evidence(item):
    return {key:item[key] for key in ['match','start','end']}


def has_person(text):
    if PERSON.search(text):return True
    return any(match.group(0) not in {'When','After','Upon','If','The','This','That','One','However','Therefore','It'} for match in re.finditer(r'\b[A-Z][a-z]+(?:-[A-Z]?[a-z]+)?\b',text))


def grounded_psychological_support(reasoning,after):
    following=sentences(reasoning,after)
    observed=[item for item in following if has_person(item['text']) and TRIGGER.search(item['text']) and BEHAVIOR.search(item['text']) and not HYPOTHETICAL.search(item['text']) and not re.search(r'\b(?:usually|always|typically|often)\b',item['text'],re.I)]
    interpreted=[item for item in following if INTERPRETATION.search(item['text']) and (BEHAVIOR.search(item['text']) or re.search(r'\b(?:reaction|behavior|behaviour|response|psychological)\b|반응|행동|심리',item['text'],re.I))]
    if not observed or not interpreted:return []
    return [evidence(observed[0]),evidence(interpreted[-1])]


def grounded_conflict_support(reasoning,after):
    following=sentences(reasoning,after)
    events=[item for item in following if RELATIONAL_EVENT.search(item['text']) and CONFLICT_TOPIC.search(item['text']) and not NEGATED_EVENT.search(item['text']) and not HYPOTHETICAL.search(item['text'])]
    if not events:return []
    conclusion=following[-24:]
    text=' '.join(item['text'] for item in conclusion)
    if HIDDEN_BASIS.search(text):return []
    used=[item for item in conclusion if CONFLICT_TOPIC.search(item['text']) and DECISIVE_CONFLICT.search(item['text']) and (RELATIONAL_EVENT.search(item['text']) or re.search(r'\bmotive\b|\bconflict\b|\btension\b|\breason\b|동기|갈등',item['text'],re.I))]
    if not used:return []
    return [evidence(events[0]),evidence(used[-1])]


# Match concepts across the Korean source and English reasoning.
WEAPON_TYPES = [re.compile(pattern,re.I) for pattern in [
    r'\b(?:knife|knives|dagger|blade|sword)\b|칼|도검|단검',
    r'\b(?:gun|pistol|rifle|firearm)\w*\b|권총|소총|총기',
    r'\bnail[ -]?guns?\b|네일\s*건|못총|타정기',
    r'\b(?:baton|truncheon)\w*\b|경봉|진압봉',
    r'\bboomerang\w*\b|부메랑',r'\bscrewdriver\w*\b|드라이버',
    r'\b(?:hammer|mallet)\w*\b|망치',r'\b(?:axe|ax|hatchet)\b|도끼',
    r'\b(?:poison|toxin)\w*\b|독극물|독약',r'\b(?:rope|cord)\b|밧줄|로프',
    r'\b(?:cutter|cutting machine|cut-off machine|guillotine)\w*\b|절단기|절삭기',
    r'\b(?:scissors|shears)\b|가위',r'\b(?:bow|arrow|crossbow)\w*\b|화살|석궁']]
WEAPON_RELATIONS = [re.compile(pattern,re.I) for pattern in [
    r'\b(?:own\w*|possess\w*|carr\w*|bought|purchased|received|gift\w*|kept|had|has)\b|소지|보유|가지고|갖고|구입|구매|선물|받았',
    r'\b(?:access|handled|handling|skilled|familiar|expertise|trained|training|learn\w*|studied|participat\w*|worked|practic\w*|class\w*|used|uses|using)\b|접근|다루|다룰|다뤘|훈련|연습|수업|사용',
    r'\b(?:fingerprint\w*|blood\w*|dna|matched|recovered|found)\b|지문|혈흔|혈액|발견|검출']]
FACT_NEGATION = re.compile(r"\b(?:no|not|never|without|neither|cannot|can't|didn't|doesn't|hadn't)\b|없|않|아니|못했",re.I)
SPECULATION = re.compile(r'\b(?:might|may|could|would|probably|presumably|perhaps|assum\w*)\b|가능성|추측|가정|아마|했을\s*수|했을지도|한다고\s*들|했다고\s*들',re.I)
EXCLUSIVITY = re.compile(r'\b(?:only|sole|exclusive|unique)\b|유일|오직',re.I)
MURDER_EVENT = re.compile(r'\b(?:kill\w*|murder\w*|stab\w*|shot|struck|cause of death)\b|살해|피살|사인|죽음|사망|시신|사체|찔려|맞아.{0,10}사망',re.I)
MOVE = re.compile(r'\b(?:mov\w*|transfer\w*|relocat\w*|put|hid|hidden|placed)\b|옮|이동|숨겼|넣었',re.I)
MISSED = re.compile(r"\b(?:absent|away|left|unaware|unseen|did not see|didn't see|not see|not notice|did not witness)\b|자리.{0,10}비|떠났|나갔|보지 못|알지 못|모르|못했",re.I)
BELIEF_LINK = re.compile(r'\b(?:believ\w*|thinks?|expects?|search\w*|look\w*|because|therefore)\b|믿|생각|찾|때문|따라서',re.I)


DIALOGUE_QUOTE = re.compile(r'"([^"\n]+)"|“([^”\n]+)”')
TOOL_QUESTION = re.compile(r'\?|여쭤|물었|묻|들었|\b(?:ask|asked|heard)\b',re.I)
PAST_TOOL_USE = re.compile(r'사용(?:했|해\s*봤|한\s*적)|다뤘|다루었|써\s*봤|\b(?:used|operated|handled|trained|practiced)\b',re.I)
TOOL_REFERENCE = re.compile(r'그걸|그것|그거|이걸|그\s*(?:도구|기계|장비)|사용|다루|\b(?:it|that|used|operated|handled)\b',re.I)
OTHER_TOOL = re.compile(r'다른\s*(?:도구|기계|장비)|\b(?:another|different)\s+(?:tool|machine|weapon)\b',re.I)
TOPIC_RESET = re.compile(r'한편|다른\s*용의자|다음\s*용의자|\b(?:meanwhile|another suspect|next suspect)\b',re.I)


def dialogue_tool_facts(source,weapon):
    quotes=list(DIALOGUE_QUOTE.finditer(source))
    facts=[]
    for question,answer in zip(quotes,quotes[1:]):
        question_text=question.group(1) or question.group(2)
        answer_text=answer.group(1) or answer.group(2)
        gap=source[question.end():answer.start()]
        if len(gap)>160 or TOPIC_RESET.search(gap):continue
        if not weapon.search(question_text) or not TOOL_QUESTION.search(question_text):continue
        if TOOL_QUESTION.search(answer_text) or not PAST_TOOL_USE.search(answer_text):continue
        if FACT_NEGATION.search(answer_text) or SPECULATION.search(answer_text) or HYPOTHETICAL.search(answer_text) or OTHER_TOOL.search(answer_text):continue
        if not (weapon.search(answer_text) or TOOL_REFERENCE.search(answer_text)):continue
        other_types=[kind for kind in WEAPON_TYPES if kind is not weapon and kind.search(answer_text)]
        if other_types:continue
        # Keep the exact source span, including the question that resolves the pronoun.
        start,end=question.start(),answer.end()
        facts.append(dict(text=source[start:end],match=source[start:end],start=start,end=end))
    return facts


def source_text(context):
    if isinstance(context,str):return context
    if not context:return ''
    return '\n'.join(str(context.get(key) or '') for key in ['narrative','question','prompt'])



def compatible_actors(source,trace):
    ignored={'The','This','That','A','An','When','After','Before','Therefore','However','Only','Victim','Suspect','Detective','Kim','Chul','Soo'}
    def names(text):
        return {name.casefold() for name in re.findall(r'\b[A-Z][a-z]+(?:-[A-Z]?[a-z]+)?\b',text) if name not in ignored and not any(pattern.fullmatch(name) for pattern in WEAPON_TYPES)}
    first,second=names(source),names(trace)
    return not first or not second or bool(first & second)



def negated_fact(text):
    text=re.sub(r'\bnot (?:unusual|surprising|unexpected)\b|\bno surprise\b|이상할\s*(?:것도|것이|게)?\s*없\w*|이상하지\s*않\w*', '',text,flags=re.I)
    return bool(FACT_NEGATION.search(text))


def grounded_task_support(reasoning,source,kind):
    if not source:return []
    original=sentences(source)
    trace=sentences(reasoning)
    if kind=='belief':
        # A template name needs an actual missed update and a knowledge-state inference.
        updates=[item for item in original if MOVE.search(item['text'])]
        missed=[item for item in original if MISSED.search(item['text'])]
        inferences=[item for item in trace if MISSED.search(item['text']) and BELIEF_LINK.search(item['text']) and not HYPOTHETICAL.search(item['text'])]
        missed=[item for item in missed if any(compatible_actors(item['text'],inference['text']) for inference in inferences)]
        if updates and missed and inferences:
            return [dict(evidence(updates[0]),source='context'),dict(evidence(missed[0]),source='context'),evidence(inferences[-1])]
        return []
    for weapon in WEAPON_TYPES:
        if not any(weapon.search(item['text']) and MURDER_EVENT.search(item['text']) and not negated_fact(item['text']) for item in original):continue
        for relation in WEAPON_RELATIONS:
            grounded=[item for item in original if weapon.search(item['text']) and relation.search(item['text']) and not negated_fact(item['text']) and not SPECULATION.search(item['text']) and not TOOL_QUESTION.search(item['text'])]
            if relation is WEAPON_RELATIONS[2]:
                trace_pattern=re.compile(r'\b(?:fingerprint\w*|blood\w*|dna)\b|지문|혈흔|혈액',re.I)
                grounded=[item for item in grounded if not MURDER_EVENT.search(item['text']) or trace_pattern.search(item['text'])]
            if relation is WEAPON_RELATIONS[1]:grounded+=dialogue_tool_facts(source,weapon)
            used=[item for item in trace if weapon.search(item['text']) and relation.search(item['text']) and not negated_fact(item['text']) and not SPECULATION.search(item['text']) and not HYPOTHETICAL.search(item['text'])]
            if relation is WEAPON_RELATIONS[2]:used=[item for item in used if not MURDER_EVENT.search(item['text']) or trace_pattern.search(item['text'])]
            pairs=[(fact,claim) for fact in grounded for claim in used if compatible_actors(fact['text'],claim['text'])]
            if pairs:
                if any(EXCLUSIVITY.search(item['text']) for item in used) and not any(EXCLUSIVITY.search(item['text']) for item in grounded):continue
                fact,claim=pairs[-1]
                return [dict(evidence(fact),source='context'),evidence(claim)]
    return []


CONTRADICTION_MARKER = re.compile(r'\b(?:contradict\w*|inconsisten\w*)\b|모순',re.I)


def grounded_polarity_contradiction(reasoning,source):
    interpretations=[item for item in sentences(reasoning) if CONTRADICTION_MARKER.search(item['text']) and not re.search(r'\b(?:usually|often|typically|if|might|could)\b',item['text'],re.I)]
    if not interpretations:return []
    facts=[]
    for item in sentences(source):
        text=item['text'].casefold()
        words=re.findall(r'[a-z]+',text)
        if len(words)<3 or re.search(r'\b(?:if|might|could|would)\b',text):continue
        negated=any(word in {'not','never'} for word in words)
        key=tuple(word for word in words if word not in {'not','never','did','does','do'})
        facts.append((key,negated,item))
    for index,(key,negated,first) in enumerate(facts):
        for other_key,other_negated,second in facts[index+1:]:
            if key==other_key and negated!=other_negated:
                return [dict(evidence(first),source='context'),dict(evidence(second),source='context'),evidence(interpretations[-1])]
    return []


INVESTIGATIVE_ACTION = re.compile(r'\b(?:investigat\w*|expos\w*|whistleblow\w*|report\w*|uncover\w*|audit\w*)\b|조사|폭로|고발|밝히|밝혀',re.I)
WRONGDOING = re.compile(r'\b(?:corrupt\w*|fraud\w*|scandal\w*|wrongdoing|misconduct|illegal|embezzl\w*)\b|비리|부패|횡령|불법|비위',re.I)
INVESTIGATION_DENIAL = re.compile(r'\b(?:not|never|no longer)\b.{0,25}\b(?:investigat\w*|expos\w*|report\w*|audit\w*)\b|(?:조사|폭로|고발)(?:하지|한 적|할 계획이).{0,8}(?:않|없)',re.I)
SUSPECT_INTEREST = re.compile(r'\b(?:boss|employer|company|business|reputation|his|her|their)\b|상사|회사|사업|평판|그의|그녀|자신',re.I)


def grounded_investigation_conflict(reasoning,source):
    if not source:return []
    def grounded(items):
        return [item for item in items if INVESTIGATIVE_ACTION.search(item['text']) and WRONGDOING.search(item['text']) and SUSPECT_INTEREST.search(item['text']) and not INVESTIGATION_DENIAL.search(item['text']) and not SPECULATION.search(item['text']) and not HYPOTHETICAL.search(item['text']) and not re.search(r'\b(?:usually|often|typically|mystery|puzzles?)\b',item['text'],re.I)]
    facts=grounded(sentences(source))
    used=grounded(sentences(reasoning))
    if not facts or not used:return []
    return [dict(evidence(facts[0]),source='context'),evidence(used[-1])]
