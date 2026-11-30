from reasoning_score import VERSION as RECOVERY_VERSION, apply_reasoning_fallback
from cliche_policy import VERSION as QUALITY_VERSION, apply_cliche_policy

VERSION = RECOVERY_VERSION+'+'+QUALITY_VERSION
ANSWER_ONLY_VERSION = RECOVERY_VERSION+'+answer-only-v2'
SCORE_KEYS = ['prediction','correct','parse_failed','metric']


def restore_strict_score(row):
    base=dict(row)
    for key in SCORE_KEYS:base.setdefault(key,None)
    strict=row.get('original_score') or row.get('before_quality_review')
    if strict:
        base.update(strict)
        base['original_score']={key:base.get(key) for key in SCORE_KEYS}
    base.setdefault('original_score',{key:base.get(key) for key in SCORE_KEYS})
    for key in ['answer_gradable','reasoning_fallback','reasoning_answer_checks','quality_rejection','before_quality_review','label_correct','quality_exemptions','quality_review_needed']:
        base.pop(key,None)
    return base


def rescore_response(row,sample):
    base=restore_strict_score(row)
    updated=apply_cliche_policy(apply_reasoning_fallback(base,sample),sample)
    updated['scoring_policy_version']=VERSION
    return updated


def rescore_answer_only(row,sample):
    base=restore_strict_score(row)
    base.pop('answer_gradable',None)
    base.pop('completion_pending',None)
    if base.get('completion_required') and base.get('finish_reason')=='length':
        return dict(base,prediction=None,correct=False,parse_failed=True,answer_gradable=False,
                    completion_pending=True,scoring_policy_version=ANSWER_ONLY_VERSION)
    updated=apply_reasoning_fallback(base,sample)
    prediction=updated.get('prediction')
    error=updated.get('error') or (updated.get('raw') or {}).get('error')
    gradable=not error and not updated.get('parse_failed') and type(prediction) is int and 0<=prediction<len(sample.get('choices',[]))
    updated=dict(updated,answer_gradable=bool(gradable),correct=bool(gradable and prediction==sample['answer']),scoring_policy_version=ANSWER_ONLY_VERSION)
    return updated
