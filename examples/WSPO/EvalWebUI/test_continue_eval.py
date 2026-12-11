import copy
import unittest

from continue_eval import run_case, split_output, THOUGHT
from scoring import rescore_answer_only


class ContinuationTests(unittest.TestCase):
    case = dict(key='q1', original_round=1, sample=dict(id='1', task='murder_mysteries', task_index=1,
                kind='single', choices=['A', 'B'], labels=['1', '2'], answer=1))
    vector = dict(number=69, path='a,b,c', components=[])

    def test_immediate_close_and_prefix_whitespace(self):
        for prefix in ('<channel|>', THOUGHT + '<channel|>', ' \n<|channel>thought<channel|>'):
            with self.subTest(prefix=prefix):
                self.assertEqual(split_output(prefix + '정답: 2<turn|>'), ('', '정답: 2'))

    def test_malformed_thought_header_keeps_reasoning_out_of_final_answer(self):
        for header in ('<|channel>thoughtthought\n', '<|channel>thought \n', ' \n' + THOUGHT):
            with self.subTest(header=header):
                reasoning, answer = split_output(header + '분석 중\n정답: 2<eos>')
                self.assertTrue(reasoning.endswith('정답: 2'))
                self.assertEqual(answer, '')

    def test_eos_before_the_close_ends_thought(self):
        self.assertEqual(split_output(THOUGHT + '분석<eos><channel|>정답: 2'), ('분석', ''))

    def test_direct_16384_can_finish_above_8192_without_restart(self):
        requests=[]
        def api(endpoint,payload):
            if endpoint=='apply-template':return dict(prompt='prompt')
            if endpoint=='tokenize':return dict(tokens=[1,2])
            if endpoint=='completion':
                requests.append(payload)
                return dict(tokens=[3]*9000,tokens_predicted=9000,stop_type='eos')
            if endpoint=='detokenize':return dict(content=THOUGHT+'reasoning<channel|>Answer: 2.<turn|>')
            raise AssertionError(endpoint)
        score=lambda *a:dict(prediction=1,correct=True,parse_failed=False)
        row=run_case(self.case,self.vector,api,lambda *a,**k:'question',score,lambda r:None,
                     first_chunk_only=True,segment_tokens=16384)
        self.assertEqual(len(requests),1)
        self.assertEqual(requests[0]['n_predict'],16384)
        self.assertTrue(row['correct'])
        self.assertEqual(row['raw']['usage']['completion_tokens'],9000)
        self.assertEqual(row['finish_reason'],'stop')

    def test_native_resume_preserves_token_prefix_and_total_budget(self):
        requests = []
        checkpoints = []

        def api(endpoint, payload):
            if endpoint == 'apply-template':return dict(prompt='prompt')
            if endpoint == 'tokenize':return dict(tokens=[1, 2])
            if endpoint == 'completion':
                requests.append(payload)
                if len(requests) == 1:return dict(tokens=[3]*8192, tokens_predicted=8192, stopped_limit=True)
                return dict(tokens=[4]*3, tokens_predicted=3, stopped_limit=False)
            if endpoint == 'detokenize':
                return dict(content=THOUGHT+'Answer is 1.'+('<channel|>Answer: 2.<turn|>' if 4 in payload['tokens'] else ''))
            raise AssertionError(endpoint)

        def score(sample, content, unused):
            return dict(prediction=1 if content else None, correct=bool(content), parse_failed=not content)

        first=run_case(self.case,self.vector,api,lambda *a,**k:'question',score,lambda r:checkpoints.append(copy.deepcopy(r)),first_chunk_only=True)
        self.assertEqual(len(requests),1)
        self.assertEqual(first['finish_reason'],'length')
        self.assertFalse(first['answer_gradable'])
        skipped=run_case(self.case,self.vector,api,lambda *a,**k:'question',score,lambda r:None,first,first_chunk_only=True)
        self.assertEqual(len(requests),1)
        self.assertEqual(skipped,first)
        row=run_case(self.case,self.vector,api,lambda *a,**k:'question',score,lambda r:checkpoints.append(copy.deepcopy(r)),first)
        self.assertEqual(len(requests),2)
        self.assertEqual(requests[1]['prompt'],[1,2]+[3]*8192)
        self.assertEqual(requests[1]['n_predict'],8192)
        self.assertTrue(row['correct'])
        self.assertEqual(row['raw']['usage']['completion_tokens'],8195)
        self.assertFalse(checkpoints[0]['answer_gradable'])
        self.assertTrue(checkpoints[0]['completion_pending'])

    def test_limit_never_recovers_intermediate_answer(self):
        row=dict(completion_required=True,finish_reason='length',prediction=1,correct=True,
                 parse_failed=False,reasoning='Final Answer seems to be 2.')
        result=rescore_answer_only(row,self.case['sample'])
        self.assertFalse(result['correct'])
        self.assertFalse(result['answer_gradable'])
        self.assertNotIn('reasoning_fallback',result)

    def test_existing_text_is_preserved_and_not_regenerated(self):
        reasoning='분석 그대로. Answer is 1.'
        previous=dict(vector=69,case_key='q1',id='1',task='murder_mysteries',seed=43,temperature=1.0,
                      reasoning=reasoning,content='',finish_reason='length',correct=False,prediction=None,
                      parse_failed=True,raw=dict(usage=dict(prompt_tokens=2,completion_tokens=8192)))
        before=copy.deepcopy(previous)
        calls=[]

        def api(endpoint,payload):
            if endpoint=='apply-template':return dict(prompt='prompt')
            if endpoint=='tokenize':return dict(tokens=[1,2] if payload['content']=='prompt' else [1,2,3])
            if endpoint=='detokenize':return dict(content='prompt'+THOUGHT+reasoning if payload['tokens']==[1,2,3] else ' tail<channel|>Answer: 2.<turn|>')
            if endpoint=='completion':
                calls.append(payload)
                return dict(tokens=[4],tokens_predicted=1,stopped_limit=False)
            raise AssertionError(endpoint)

        score=lambda *a:dict(prediction=1,correct=True,parse_failed=False)
        result=run_case(self.case,self.vector,api,lambda *a,**k:'question',score,lambda r:None,previous)
        self.assertEqual(previous,before)
        self.assertEqual(calls[0]['prompt'],[1,2,3])
        self.assertEqual(calls[0]['n_predict'],8192)
        self.assertEqual(result['reasoning'],reasoning+' tail')
        self.assertEqual(result['raw']['usage']['completion_tokens'],8193)
        self.assertEqual(result['resume_info']['mode'],'preserved_text_prefix')


if __name__=='__main__':unittest.main()
