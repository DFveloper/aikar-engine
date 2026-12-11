import copy
import hashlib
import json

from scoring import rescore_answer_only


LIMIT = 16384
CONTEXT = 24576
THOUGHT_HEADER = '<|channel>thought'
THOUGHT = THOUGHT_HEADER + '\n'
FINAL = '<channel|>'
TERMINATORS = ('<turn|>', '<eos>', '<|endoftext|>')


def strip_terminator(text):
    for stop in TERMINATORS:
        text = text.split(stop, 1)[0]
    return text


def split_output(text):
    text = strip_terminator(text).lstrip()
    if text.startswith(THOUGHT_HEADER):
        reasoning, separator, content = text[len(THOUGHT_HEADER):].partition(FINAL)
        return reasoning.removeprefix('\n'), content.strip() if separator else ''
    return '', text.removeprefix(FINAL).strip()


def run_case(case, vector, api, build_prompt, score_response, checkpoint, previous=None, first_chunk_only=False, segment_tokens=8192, grade=rescore_answer_only):
    if not 1 <= segment_tokens <= LIMIT:
        raise ValueError('Invalid generation segment limit')
    sample = case['sample']
    row = copy.deepcopy(previous) if previous else None
    if row and row['finish_reason'] != 'length':
        row['completion_required'] = True
        return grade(row, sample)
    if row and first_chunk_only:
        row['completion_required'] = True
        return grade(row, sample)
    if row and row['raw']['usage']['completion_tokens'] >= LIMIT:
        row['completion_required'] = True
        return grade(row, sample)

    if row and row.get('generation_trace'):
        trace = row['generation_trace']
        prompt_tokens = trace['prompt_tokens']
        generated_tokens = trace['generated_tokens']
        used = trace['generated_count']
        segments = trace['segments']
        original_usage = row.get('resume_original_usage')
        resume_info = row.get('resume_info')
    else:
        rendered = api('apply-template', dict(messages=[dict(role='user', content=build_prompt(sample, cot=True))],
                                             chat_template_kwargs=dict(enable_thinking=True)))['prompt']
        original_prompt = api('tokenize', dict(content=rendered, add_special=True))['tokens']
        generated_tokens, segments, used = [], [], 0
        original_usage, resume_info = None, None
        if row:
            original_usage = copy.deepcopy(row['raw']['usage'])
            if len(original_prompt) != original_usage['prompt_tokens']:
                raise ValueError('Original prompt token count differs from restored template')
            prefix = THOUGHT + row['reasoning'] if row['reasoning'] else ''
            if row['content']:
                prefix += (FINAL if row['reasoning'] else '') + row['content']
            prompt_tokens = api('tokenize', dict(content=rendered + prefix, add_special=True))['tokens']
            if api('detokenize', dict(tokens=prompt_tokens))['content'].endswith(prefix) is False:
                raise ValueError('Restored prefix text changed during tokenization')
            used = original_usage['completion_tokens']
            resume_info = dict(mode='preserved_text_prefix', source_tokens=used,
                               prefix_sha256=hashlib.sha256(prefix.encode()).hexdigest(),
                               original_reasoning=row['reasoning'], original_content=row['content'],
                               sampler_state_restored=False)
        else:
            prompt_tokens = original_prompt
            row = dict(vector=vector['number'], applied_vector=vector['path'], case_key=case['key'],
                       original_round=case['original_round'], id=sample['id'], task=sample['task'],
                       seed=42 + sample['task_index'], temperature=1.0, answer=sample['answer'])

    while used < LIMIT:
        budget = min(segment_tokens, LIMIT - used)
        tokens = prompt_tokens + generated_tokens
        if len(tokens) + budget > CONTEXT:
            raise ValueError('Continuation would exceed context; prefix must not be truncated')
        payload = dict(prompt=tokens, n_predict=budget, temperature=1.0, seed=row['seed'],
                       cache_prompt=False, stream=False, return_tokens=True, n_keep=-1)
        response = api('completion', payload)
        if not isinstance(response.get('tokens'), list) or not response['tokens']:
            raise ValueError('Server did not return generated token IDs')
        generated_tokens += response['tokens']
        count = response['tokens_predicted']
        if count > budget or count <= 0:
            raise ValueError('Server returned an invalid continuation token count')
        used += count
        segments.append(response)
        tail = api('detokenize', dict(tokens=generated_tokens))['content']
        if resume_info:
            reasoning = resume_info['original_reasoning']
            content = resume_info['original_content']
            if content:
                content = strip_terminator(content + tail)
            elif reasoning:
                thought_tail, separator, content_tail = strip_terminator(tail).partition(FINAL)
                reasoning += thought_tail
                content = split_output(content_tail)[1] if separator else ''
            else:
                reasoning, content = split_output(tail)
        else:
            reasoning, content = split_output(tail)
        limited = response.get('stopped_limit') or response.get('stop_type') == 'limit'
        score = score_response(sample, content, '')
        for key in ['original_score', 'reasoning_fallback', 'completion_pending', 'answer_gradable']:
            row.pop(key, None)
        prompt_count = original_usage['prompt_tokens'] if original_usage else len(prompt_tokens)
        row.update(score, reasoning=reasoning, content=content, finish_reason='length' if limited else 'stop',
                   completion_required=True, applied_components=vector['components'], applied_scale=vector.get('scale', 1.0),
                   generation_trace=dict(prompt_tokens=prompt_tokens, generated_tokens=generated_tokens,
                                         generated_count=used, segments=segments),
                   raw=dict(usage=dict(prompt_tokens=prompt_count, completion_tokens=used, total_tokens=prompt_count+used)),
                   resume_original_usage=original_usage, resume_info=resume_info)
        row = grade(row, sample)
        checkpoint(row)
        if not limited or first_chunk_only:
            break
    return row
