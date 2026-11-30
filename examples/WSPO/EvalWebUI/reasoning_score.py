import re
import json
from functools import lru_cache
from pathlib import Path
import unicodedata


VERSION = 'reasoning-period-v11'
PATTERN = re.compile(
    r'(?:(?<!\w)(?:(?:the|my)\s+)?(?:(?:final|correct)\s+)?answer(?:\s+selection)?\s*(?:(?:is|seems\s+to\s+be)\s+|[:：]\s*)'
    r'|(?<!\w)final\s+(?:decision|choice)\s*[:：]\s*'
    r'|(?:최종\s*)?(?:정답|답변|답)\s*(?:(?:은|는|이|가)\s*|[:：]\s*))'
    r'(?P<answer>[^\n.!?]{1,240})\.(?=$|[\s\"\'\u201d\u2019*`)\]])', re.IGNORECASE)
CONFIDENCE = re.compile(r"\bI(?:['’]m| am)\s+(?:confident|certain|sure|convinced)\s+(?:that\s+)?(?:it(?:['’]s| is)|(?:the\s+)?answer\s+is)\s+(?P<answer>[^\n.!?]{1,160})\.(?=$|[\s\"\u201d*`)\]])",re.I)
CONCLUSION_STANDS = re.compile(r'\b(?:(?:my|the)\s+)?conclusion\s+(?:stands|remains)\s*[:：]?\s*(?P<answer>[^\n.!?]{1,160})\.(?=$|[\s"\u201d*`)\]])',re.I)

OPTION = re.compile(r'\b(?:option|choice)\s+(?P<answer>\(?[A-Za-z0-9]+\)?)\s+(?:is|looks)\b(?P<body>[^\n.!?]{1,300})\.(?=$|[\s\"\'\u201d\u2019)\]])',re.I)
OPTION_CONCLUSION = re.compile(r'\b(?:option|choice)\s+(?P<answer>\(?[A-Za-z0-9]+\)?)(?:\s*\((?P<description>[^()\n.]{1,140})\))?\s+(?:matches|supports|aligns with|agrees with|is consistent with)\s+(?:my|the|our)\s+(?:conclusion|answer|analysis|reasoning)\.(?=$|[\s"\u201d*`)\]])',re.I)
OBJECT_CONCLUSION = re.compile(r'\b(?:therefore|thus|hence|so),?\s+(?P<context>[^\n.!?]{1,220}?)\b(?:will|would)\s+(?:first\s+)?(?:look|search|check)\b(?P<route>[^\n.!?]{0,80}?)\b(?:in|at|inside|on)\s+(?P<answer>[^\n.!?]{1,120})\.(?=$|[\s"\u201d*`)\]])',re.I)
SEARCH_INTENT = re.compile(r'^\s*if\s+[A-Za-z가-힣][A-Za-z가-힣 -]{0,45}?\s+were\s+to\s+(?:search|look|check)\s+for\s+(?P<object>[^,\n.!?]{1,80}),\s+[A-Za-z가-힣][A-Za-z가-힣 -]{0,45}\s*$',re.I)

OBJECT_FIRST_PLACE = re.compile(r'\bfirst\s+(?:place|location)\s+(?:[A-Za-z가-힣-]+\s+){0,3}(?:looks?|checks?|search(?:es)?)\s*:\s*(?P<answer>[^\n.!?]{1,120})\.(?=$|[\s"\u201d*`)\]])',re.I)

OPTION_REQUIREMENTS = re.compile(r'\b(?:option|choice)\s+(?P<answer>\(?[A-Za-z0-9]+\)?)(?:\s*\((?P<description>[^()\n.]{1,140})\))?\s+(?:satisfies|satisfy|meets?|fulfills?|fulfils?|conforms to)\b(?P<body>[^\n.!?]{1,300})\.(?=$|[\s"\u201d*`)\]])',re.I)
PARTIAL_REQUIREMENTS = re.compile(r'\b(?:only|some|none|one of|partly|partially|except|fails?|violat\w*|insufficient)\b',re.I)

LAST_REVIEW = re.compile(r"\b(?:let me|let us|let['’]s)\s+(?:look at|review|recheck|re-examine|check)\s+(?:option|choice)\s+(?P<answer>\(?[A-Za-z0-9]+\)?)\s+(?:one last time|once more|one more time)\.(?=$|[\s\"\u201d*`)\]])",re.I)

FINAL_CHECK = re.compile(r'\bfinal\s+(?:check|review|verification)\s+(?:of\s+)?(?:option|choice)\s+(?P<answer>\(?[A-Za-z0-9]+\)?)\s*:',re.I)

FAVORABLE = re.compile(r'\b(?:professional|logical|solid|sound|coherent|consistent|reasonable|sensible|rational|convincing|defensible|appropriate|plausible|robust|valid|optimal|best|strongest|balanced)\b',re.I)
DISQUALIFIER = re.compile(r'\b(?:not|never|hardly|less|least|unprofessional|illogical|unsound|invalid|wrong|incorrect|impossible|unlikely|if|unless|hypothetically)\b|\b(?:doesn.t|isn.t|wouldn.t)\b',re.I)
CONTRAST = re.compile(r'\b(?:but|however|although|despite|yet|whereas)\b',re.I)


def normalize(text):
    return ' '.join(unicodedata.normalize('NFC', str(text)).casefold().split())


def parse_candidate(text, sample, reasoning=''):
    text = text.strip().strip('`*').strip()
    text = re.sub(r'^\\boxed\{(.*)\}$', r'\1', text)
    text = re.sub(r'^(?:option|choice)\s+', '', text, flags=re.IGNORECASE)
    named_number=re.fullmatch(r'(?P<name>[^()]+?)\s*\((?P<label>[A-Za-z0-9]+)\)',text)
    if named_number:
        number=parse_candidate(named_number['label'],sample)
        name=parse_candidate(named_number['name'],sample,reasoning)
        return number if number is not None and (name is None or name==number) else None
    if text.startswith(('(', '[')) and text.endswith((')', ']')):
        text = text[1:-1].strip()
    choices = sample.get('choices', [])
    labels = sample.get('labels') or [str(index+1) for index in range(len(choices))]
    candidate = text.upper()
    if candidate in labels:
        return labels.index(candidate)
    if candidate.isdigit() and 1 <= int(candidate) <= len(choices):
        return int(candidate)-1
    if len(candidate) == 1 and 'A' <= candidate <= 'Z' and ord(candidate)-ord('A') < len(choices):
        return ord(candidate)-ord('A')
    if sample.get('task')=='object_placements':
        text=text.strip('\"\'“”‘’').strip()
        text=re.sub(r'^(?:the|a|an|his|her|their)\s+', '',text,flags=re.I).strip('\"\'“”‘’').strip()
    matches = [index for index, choice in enumerate(choices) if normalize(choice) == normalize(text)]
    if len(matches)==1:return matches[0]
    if matches:return None
    return bilingual_name_candidate(text,sample,reasoning)


LATIN_NAME = r'(?!(?:and|or)\b)[A-Za-z]+(?:[- ][A-Za-z]+){0,3}'
HANGUL_NAME = r'[가-힣]+(?: [가-힣]+){0,2}'
COMPLETE_ANSWER = re.compile(r'(?<![\w-])(?P<answer>'+LATIN_NAME+'|'+HANGUL_NAME+r')\s+is\s+(?:the\s+)?(?:more|most)\s+complete\s+answer\.(?=$|[\s"\u201d*`)\]])',re.I)
NAME_PAIRS = [
    re.compile(r'(?<![A-Za-z-])(?P<latin>'+LATIN_NAME+r')\s*\(\s*(?P<hangul>'+HANGUL_NAME+r')\s*\)'),
    re.compile(r'(?P<hangul>'+HANGUL_NAME+r')\s*\(\s*(?P<latin>'+LATIN_NAME+r')\s*\)')]


def alias_key(text):
    return re.sub(r'[-\s]', '',normalize(text))


@lru_cache(maxsize=1)
def load_alias_table():
    path=Path(__file__).with_name('name_aliases.json')
    if not path.exists():return {}
    return json.loads(path.read_text())['aliases']


@lru_cache(maxsize=1)
def load_location_alias_table():
    path=Path(__file__).with_name('name_aliases.json')
    if not path.exists():return {}
    return json.loads(path.read_text()).get('location_aliases',{})


def bilingual_name_candidate(text,sample,reasoning):
    plain=re.sub(r'[*_`"“”]', '',reasoning)
    candidate=alias_key(text)
    names=set()
    for pattern in NAME_PAIRS:
        for pair in pattern.finditer(plain):
            if alias_key(pair['latin'])==candidate:names.add(normalize(pair['hangul']))
    table=load_location_alias_table() if sample.get('task')=='object_placements' else load_alias_table()
    if not names:names={normalize(name) for name in table.get(candidate,[])}
    matches=[index for index,choice in enumerate(sample.get('choices',[])) if normalize(choice) in names]
    return matches[0] if len(matches)==1 else None


def plain_with_offsets(text):
    pairs=[(char,index) for index,char in enumerate(text) if char not in '*_`']
    return ''.join(char for char,index in pairs),[index for char,index in pairs]


def answer_statements(reasoning,sample=None):
    plain,offsets=plain_with_offsets(reasoning)
    statements=[]
    patterns=[(PATTERN,'explicit_answer'),(CONFIDENCE,'confidence_declaration'),(CONCLUSION_STANDS,'conclusion_stands'),(COMPLETE_ANSWER,'complete_answer_assessment'),(OPTION,'option_assessment'),(OPTION_CONCLUSION,'option_conclusion'),(LAST_REVIEW,'last_review_candidate'),(OPTION_REQUIREMENTS,'option_requirements')]
    if sample and sample.get('task')=='object_placements':patterns += [(OBJECT_CONCLUSION,'object_location_conclusion'),(OBJECT_FIRST_PLACE,'object_location_conclusion')]
    for pattern,kind in patterns:
        for match in pattern.finditer(plain):
            if kind!='explicit_answer':
                prefix=plain[max(plain.rfind('.',0,match.start()),plain.rfind('\n',0,match.start()))+1:match.start()]
                if re.search(r'\b(?:if|unless|suppose|assuming|hypothetically|example)\b',prefix,re.I):continue
                if prefix.rstrip().endswith(('"',"'",'“','‘')):continue
                if DISQUALIFIER.search(prefix) or CONTRAST.search(prefix):continue
            if kind in ['option_assessment','option_requirements']:
                body=match.group('body')
                if DISQUALIFIER.search(body) or CONTRAST.search(body):continue
                if kind=='option_assessment' and not FAVORABLE.search(body):continue
                if kind=='option_requirements' and PARTIAL_REQUIREMENTS.search(body):continue
                if re.search(r'\b(?:option|choice)\s+\(?[A-Za-z0-9]+',body,re.I):continue
            if kind=='object_location_conclusion':
                if DISQUALIFIER.search(match['answer']) or CONTRAST.search(match['answer']):continue
                route=match.groupdict().get('route') or ''
                if DISQUALIFIER.search(route) or CONTRAST.search(route) or re.search(r'\b(?:without|rather than|instead of|other than)\b',route,re.I):continue
                context=match.groupdict().get('context')
                if context:
                    context=re.sub(r'[\"\'“”‘’]', '',context)
                    if re.search(r'\bif\b',context,re.I):
                        intent=SEARCH_INTENT.fullmatch(context)
                        if not intent or DISQUALIFIER.search(intent['object']):continue
                    elif DISQUALIFIER.search(context):continue
            start,end=offsets[match.start()],offsets[match.end()-1]+1
            item=dict(start=start,end=end,answer=match.group('answer'),match=reasoning[start:end],kind=kind)
            if kind in ['option_conclusion','option_requirements']:item['description']=match.group('description')
            statements.append(item)
    return sorted(statements,key=lambda item:(item['start'],item['end']))


def final_check_headings(reasoning,sample):
    plain,offsets=plain_with_offsets(reasoning)
    checks=[]
    for match in FINAL_CHECK.finditer(plain):
        start,end=offsets[match.start()],offsets[match.end()-1]+1
        prefix=plain[max(plain.rfind('.',0,match.start()),plain.rfind('\n',0,match.start()))+1:match.start()]
        eligible=not (re.search(r'\b(?:if|unless|suppose|assuming|hypothetically|example)\b',prefix,re.I) or DISQUALIFIER.search(prefix) or prefix.rstrip().endswith(('\"',"'",'“','‘')))
        checks.append(dict(match=reasoning[start:end],start=start,end=end,answer=match['answer'],prediction=parse_candidate(match['answer'],sample),role='verification_heading',eligible=eligible))
    return checks


def apply_reasoning_fallback(row, sample):
    if row.get('reasoning_fallback', {}).get('version') == VERSION:
        return row
    if sample.get('kind', 'single') != 'single':return row
    checks=final_check_headings(row.get('reasoning') or '',sample)
    if checks:row=dict(row,reasoning_answer_checks=checks)
    if not row.get('parse_failed'):return row
    matches=answer_statements(row.get('reasoning') or '',sample)
    matches += [dict(start=check['start'],end=check['end'],answer=check['answer'],match=check['match'],kind='final_check_candidate') for check in checks if check['eligible']]
    matches.sort(key=lambda item:(item['start'],item['end']))
    if not matches:return row
    match=matches[-1]
    prediction = parse_candidate(match['answer'], sample,row.get('reasoning') or '')
    if prediction is None:return row
    if match.get('description'):
        described=parse_candidate(match['description'],sample,row.get('reasoning') or '')
        if described is not None and described!=prediction:return row
    result=dict(row)
    result.setdefault('original_score',{key:row.get(key) for key in ['prediction','correct','parse_failed','metric']})
    result.update(prediction=prediction,correct=prediction==sample['answer'],parse_failed=False,
        reasoning_fallback=dict(version=VERSION,source='reasoning',match=match['match'],start=match['start'],end=match['end'],
            kind=match['kind'],prediction=prediction,correct=prediction==sample['answer']))
    confirmations=[check for check in checks if check['prediction']==prediction and check['start']>=match['end']]
    if confirmations:result['reasoning_fallback']['check_heading']=confirmations[-1]
    return result
