import json
import http.client
from pathlib import Path
import threading
import time
import urllib.request


class ReliableAPI:
    def __init__(self, progress_path, base='http://127.0.0.1:11446', opener=urllib.request.urlopen):
        self.progress_path = Path(progress_path)
        self.base = base
        self.opener = opener
        self.lock = threading.Lock()
        self.last_saved = 0

    def heartbeat(self, event, force=False):
        with self.lock:
            now = time.time()
            if not force and now - self.last_saved < 2:
                return
            temporary = self.progress_path.with_suffix('.heartbeat.tmp')
            temporary.write_text(json.dumps(dict(updated_at=now, **event)))
            temporary.replace(self.progress_path)
            self.last_saved = now

    def __call__(self, endpoint, payload=None):
        body = dict(payload) if payload is not None else None
        streaming = endpoint == 'completion' and body is not None
        if streaming:
            body.update(stream=True, return_tokens=True)
        request = urllib.request.Request(self.base+'/'+endpoint,
                  data=None if body is None else json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
        tokens, text = [], []
        try:
            with self.opener(request, timeout=300 if streaming else 30) as response:
                if not streaming:
                    return json.load(response)
                for line in response:
                    if not line.startswith(b'data:'):
                        continue
                    data = line[5:].strip()
                    if data == b'[DONE]':
                        break
                    event = json.loads(data)
                    if event.get('error'):
                        raise RuntimeError(str(event['error']))
                    self.heartbeat(dict(endpoint=endpoint, tokens_predicted=event.get('tokens_predicted', 0)))
                    if event.get('prompt_progress'):
                        continue
                    if event.get('stop'):
                        final_tokens = event.get('tokens') or tokens
                        if not final_tokens:
                            raise RuntimeError('Completed stream has no generated tokens')
                        return dict(event, tokens=final_tokens, content=event.get('content') or ''.join(text))
                    tokens.extend(event.get('tokens') or [])
                    text.append(event.get('content') or '')
        except (OSError, EOFError, http.client.HTTPException) as error:
            if not tokens:
                raise
            self.heartbeat(dict(endpoint=endpoint, transport_error=str(error)), force=True)
            return dict(tokens=tokens, tokens_predicted=len(tokens), content=''.join(text),
                        stop_type='limit', stopped_limit=True, transport_error=str(error), interrupted=True)
        if tokens:
            return dict(tokens=tokens, tokens_predicted=len(tokens), content=''.join(text),
                        stop_type='limit', stopped_limit=True, interrupted=True, transport_error='Stream ended before final event')
        raise RuntimeError('Completion stream ended without tokens or a final event')
