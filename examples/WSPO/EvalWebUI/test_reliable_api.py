import io
import json
from pathlib import Path
import tempfile
import unittest

from reliable_api import ReliableAPI


def line(event):
    return b'data: '+json.dumps(event).encode()+b'\n\n'


class ReliableAPITests(unittest.TestCase):
    def test_stream_collects_tokens_without_fixed_total_deadline(self):
        events=[dict(tokens=[4],content='A',stop=False,tokens_predicted=1),
                dict(tokens=[5],content='B',stop=False,tokens_predicted=2),
                dict(tokens=[],content='',stop=True,tokens_predicted=2,stop_type='limit')]
        captured=[]
        def opener(request,timeout):
            captured.append((json.loads(request.data),timeout))
            return io.BytesIO(b''.join(line(event) for event in events))
        with tempfile.TemporaryDirectory() as tmp:
            api=ReliableAPI(Path(tmp)/'activity.json',opener=opener)
            response=api('completion',dict(prompt=[1],n_predict=2))
            self.assertEqual(response['tokens'],[4,5])
            self.assertEqual(response['content'],'AB')
            self.assertEqual(response['tokens_predicted'],2)
            self.assertTrue(captured[0][0]['stream'])
            self.assertEqual(captured[0][1],300)
            self.assertTrue((Path(tmp)/'activity.json').exists())

    def test_connection_loss_keeps_received_token_prefix(self):
        class Broken:
            def __enter__(self):return self
            def __exit__(self,*args):pass
            def __iter__(self):
                yield line(dict(tokens=[9],content='prefix',stop=False,tokens_predicted=1))
                raise TimeoutError('No new bytes')
        with tempfile.TemporaryDirectory() as tmp:
            api=ReliableAPI(Path(tmp)/'activity.json',opener=lambda *a,**k:Broken())
            response=api('completion',dict(prompt=[1],n_predict=8192))
            self.assertEqual(response['tokens'],[9])
            self.assertEqual(response['tokens_predicted'],1)
            self.assertTrue(response['interrupted'])
            self.assertEqual(response['stop_type'],'limit')

    def test_empty_disconnect_raises_for_supervisor_recovery(self):
        def opener(*args,**kwargs):raise TimeoutError('No headers')
        with tempfile.TemporaryDirectory() as tmp:
            api=ReliableAPI(Path(tmp)/'activity.json',opener=opener)
            with self.assertRaises(TimeoutError):api('completion',dict(prompt=[1]))

    def test_final_full_tokens_are_not_duplicated(self):
        events=[dict(tokens=[7],stop=False),dict(tokens=[7,8],stop=True,tokens_predicted=2)]
        with tempfile.TemporaryDirectory() as tmp:
            api=ReliableAPI(Path(tmp)/'activity.json',opener=lambda *a,**k:io.BytesIO(b''.join(line(e) for e in events)))
            self.assertEqual(api('completion',dict(prompt=[1]))['tokens'],[7,8])
