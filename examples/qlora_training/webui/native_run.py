#!/usr/bin/env python3
"""Run a native trainer and expose its progress to Training Hub."""

from collections import deque
import codecs
import json
import os
from pathlib import Path
import re
import select
import signal
import subprocess
import sys
import time

STEP = re.compile(r"step: step=(\d+) supervised_tokens=(\d+) duration_us=(\d+)")
PROGRESS = re.compile(r"data=(\d+)/(\d+).*?loss(?:_raw)?=([0-9.eE+-]+).*?acc(?:_raw)?=([0-9.eE+-]+)")
CHECKPOINT = re.compile(r"adapter_checkpoint: saved step=(\d+) path=(\S+)")
ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def main():
    directory = Path(sys.argv[1]).resolve()
    config = json.loads((directory / 'native-run.json').read_text())
    plan = json.loads((directory / 'plan.json').read_text())
    env = dict(os.environ, **config.get('environment', {}))
    process = subprocess.Popen(config['command'], cwd=config['cwd'], env=env,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True)
    started = time.time()
    live = dict(pid=process.pid, runner_pid=os.getpid(), started_at=started, phase='initializing', step=0)
    pending = deque()
    latest_progress = deque()

    def stop(signum, _frame):
        if process.poll() is None:
            os.killpg(process.pid, signum)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)

    def emit(record):
        record['timestamp'] = time.time()
        with (directory / 'metrics.jsonl').open('a') as output:
            output.write(json.dumps(record, allow_nan=False) + '\n')

    def line(text):
        nonlocal pending, latest_progress
        text = ANSI.sub('', text)
        progress = PROGRESS.search(text)
        if progress:
            latest_progress.append(dict(loss=float(progress[3]), accuracy=float(progress[4])))
        step = STEP.search(text)
        if step:
            pending.append(dict(step=int(step[1]), supervised_tokens=int(step[2]), seconds=int(step[3]) / 1e6))
        while pending and latest_progress:
            record = pending.popleft()
            record.update(latest_progress.popleft(), input_tokens=plan['context'] * plan.get('batch_size', 1), backend='native-cuda')
            emit(record)
            live.update(step=record['step'], phase='training')
        if 'validation:' in text:
            match = re.search(r'step=(\d+).*?loss=([0-9.eE+-]+).*?acc=([0-9.eE+-]+)', text)
            if match:
                emit(dict(mode='validation', step=int(match[1]), val_loss=float(match[2]), accuracy=float(match[3])))
        if 'total_steps=' in text:
            match = re.search(r'total_steps=(\d+)', text)
            if match:
                plan['steps'] = int(match[1])
                atomic_json(directory / 'plan.json', plan)
        checkpoint = CHECKPOINT.search(text)
        if checkpoint:
            source = Path(checkpoint[2]).resolve()
            folder = directory / 'checkpoints' / ('checkpoint-' + checkpoint[1])
            folder.mkdir(parents=True, exist_ok=True)
            for name, target in [('adapter.gguf', source), ('optimizer.gguf', Path(str(source) + '.qat-state.gguf'))]:
                destination = folder / name
                if not destination.exists():
                    destination.symlink_to(target)
            emit(dict(event='checkpoint_saved', step=int(checkpoint[1])))
        if 'adapter_checkpoint: saved final' in text:
            final = directory / 'final'
            final.mkdir(exist_ok=True)
            adapter = final / 'adapter.gguf'
            if not adapter.exists():
                adapter.symlink_to(directory / 'adapter.gguf')

    decoder = codecs.getincrementaldecoder('utf-8')(errors='replace')
    text_buffer = ''
    descriptor = process.stdout.fileno()
    with (directory / 'train.log').open('ab', buffering=0) as log:
        while True:
            ready, _, _ = select.select([descriptor], [], [], 1)
            if ready:
                chunk = os.read(descriptor, 65536)
                if not chunk:
                    break
                log.write(chunk)
                text_buffer += decoder.decode(chunk)
                parts = re.split(r'[\r\n]', text_buffer)
                text_buffer = parts.pop()
                for text in parts:
                    line(text)
            live['heartbeat_at'] = time.time()
            atomic_json(directory / 'live.json', live)
        if text_buffer:
            line(text_buffer)
        result = process.wait()
        if result:
            log.write(('\nRuntimeError: native trainer exited with code %d\n' % result).encode())
    live.update(phase='completed' if result == 0 else 'failed', exit_code=result,
                ended_at=time.time(), heartbeat_at=time.time(), pid=0)
    atomic_json(directory / 'live.json', live)
    return result


if __name__ == '__main__':
    raise SystemExit(main())
