import json
from pathlib import Path
import re
from itertools import product
from reasoning_score import NAME_PAIRS, alias_key

ROOT=Path(__file__).resolve().parents[3]
SOURCE=Path(__file__).resolve().parent


ONSETS=['g','kk','n','d','tt','r','m','b','pp','s','ss','','j','jj','ch','k','t','p','h']
VOWELS=['a','ae','ya','yae','eo','e','yeo','ye','o','wa','wae','oe','yo','u','wo','we','wi','yu','eu','ui','i']
CODAS=['','k','k','k','n','n','n','t','l','k','m','p','l','l','p','l','m','p','p','t','t','ng','t','t','k','t','p','t']
SYLLABLE_VARIANTS={'희':['hui','hee'],'현':['hyeon','hyun'],'영':['yeong','young'],'정':['jeong','jung'],
    '경':['gyeong','kyung','kyeong'],'규':['gyu','kyu'],'균':['gyun','kyun'],'우':['u','woo'],'윤':['yun','yoon'],
    '준':['jun','joon'],'욱':['uk','wook'],'성':['seong','sung'],'훈':['hun','hoon'],'지':['ji','jee'],
    '진':['jin','jean'],'혁':['hyeok','hyuk'],'병':['byeong','byung'],'승':['seung','sung']}


def romanizations(name):
    syllables=[]
    for char in name:
        code=ord(char)-0xac00
        if not 0<=code<11172:return set()
        onset,remainder=divmod(code,588);vowel,coda=divmod(remainder,28)
        base=ONSETS[onset]+VOWELS[vowel]+CODAS[coda]
        syllables.append(SYLLABLE_VARIANTS.get(char,[base]))
    return {''.join(parts) for parts in product(*syllables)}


def build():
    aliases={}
    evidence={}
    choices=set()
    locations=set()
    location_aliases={}
    location_evidence={}
    folders=[ROOT/'experiments'/name for name in [
        'musr-vector-ab-20261122','musr-vector-19-27-20261122',
        'musr-vector35-positive246-20261122','musr-vector-final-val-20261123',
        'musr-wrong150-20261123','musr-priority-vector-20261123']]
    for folder in folders:
        manifest=json.loads((folder/'manifest.json').read_text())
        for case in manifest.get('cases',manifest.get('samples',[])):
            sample=case.get('sample',case)
            if sample.get('task')=='object_placements':locations.update(choice for choice in sample.get('choices',[]) if isinstance(choice,str))
            if sample.get('task')!='murder_mysteries':continue
            for choice in sample.get('choices',[]):
                if isinstance(choice,str) and re.fullmatch(r'[가-힣]{2,5}',choice):choices.add(choice)
    dataset=Path(json.loads((ROOT/'experiments/musr-post-eval-rebuild-20261123/plan.json').read_text())['dataset'])
    for line in dataset.read_text().splitlines():
        if not line.strip():continue
        row=json.loads(line);options=row.get('options',[])
        if len(options)==4:locations.update(choice for choice in options if isinstance(choice,str))
        if len(options)==2 and re.search(r'살인자|살인범|범인',row.get('question','')):
            choices.update(choice for choice in options if isinstance(choice,str) and re.fullmatch(r'[가-힣]{2,5}',choice))
    valid={name:romanizations(name) for name in choices}
    for name,variants in valid.items():
        for key in variants:
            aliases.setdefault(key,set()).add(name)
            evidence.setdefault(key,{})[name]=dict(source='syllable_romanization',name=name)
    for folder in folders:
        for path in sorted(folder.glob('vector-*/response-*.json')):
            row=json.loads(path.read_text());plain=re.sub(r'[*_`"“”]', '',row.get('reasoning') or '')
            for pattern in NAME_PAIRS:
                for pair in pattern.finditer(plain):
                    name=pair['hangul']
                    key=alias_key(pair['latin'])
                    words=pair['latin'].lower().replace('-',' ').split()
                    location_nouns={'bag','backpack','drawer','desk','table','cabinet','locker','cubicle','shelf','shelves','bookshelf','bookcase','cupboard','pocket','bench','workbench','counter','box','chest','sofa','chair','lectern','podium','lounge','room','refrigerator','fridge','wallet','safe','partition','stacks','trunk'}
                    modifiers={'the','a','an','in','at','on','inside','by','beside','under','near','of','personal','private','individual','quiet','reading','reference','lab','laboratory','work','dining','kitchen','living','stage','side','bedside','waiting','dressing','bridal','equipment','storage','car','front','door','entrance','entryway','library','practice','window','information','info','large','big','medical','medicine','security','vanity','bookshelves'}
                    forbidden={'is','are','was','were','from','to','into','where','initial','original','known','moved','it','look','looked','check','no','not','correct','wrong'}
                    if name in locations and location_nouns.intersection(words) and set(words).issubset(location_nouns|modifiers) and not forbidden.intersection(words):
                        location_aliases.setdefault(key,set()).add(name)
                        location_evidence.setdefault(key,{})[name]=dict(file=str(path),declaration=pair.group(0))
                    if name not in choices:continue
                    if key not in valid[name]:continue
                    aliases.setdefault(key,set()).add(name)
                    evidence.setdefault(key,{})[name]=dict(file=str(path),declaration=pair.group(0))
    result=dict(version='choice-name-romanizations-v1',source='Murder-choice names with deterministic syllable romanizations and compatible explicit bilingual declarations; no reference answers or predictions used',
        aliases={key:sorted(value) for key,value in sorted(aliases.items())},evidence=evidence,location_aliases={key:sorted(value) for key,value in sorted(location_aliases.items())},location_evidence=location_evidence)
    temporary=SOURCE/'name_aliases.json.tmp';temporary.write_text(json.dumps(result,ensure_ascii=False,indent=2));temporary.replace(SOURCE/'name_aliases.json')
    print(json.dumps(dict(location_aliases=len(location_aliases),aliases=len(aliases),covered_names=len(set().union(*aliases.values())) if aliases else 0,choice_names=len(choices),ambiguous_aliases=sum(len(value)>1 for value in aliases.values()))))


if __name__=='__main__':build()
