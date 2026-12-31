"""Finish isolated equal-work repeats and evaluate maximum-batch checkpoints uniformly."""
import argparse
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

ROOT = Path('/mnt/openwebui/AIKAR/From-scratch/artifacts/bada-gen57-production')
HERE = Path(__file__).parent
p = argparse.ArgumentParser()
p.add_argument('--gpu', type=int, choices=[0, 1], required=True)
a = p.parse_args()
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
modes = ['adamw', 'bada'] if a.gpu == 0 else ['int8']
last_grid = ROOT / f'lr-grid-gpu{a.gpu + 1}-0.003/equal-work_results.json'
start = time.monotonic()
while True:
    if last_grid.exists():
        try:
            rows = json.loads(last_grid.read_text())
        except json.JSONDecodeError:
            rows = []
        if any(x['returncode'] or x['failure'] for x in rows):
            raise RuntimeError('LR grid failed')
        if len(rows) == len(modes):
            break
    if time.monotonic() - start > 7200:
        raise RuntimeError('matrix completion wait timed out')
    time.sleep(2)

out = ROOT / f'repeat-equal-work-gpu{a.gpu + 1}'
repeat_results = out / 'equal-work_results.json'
if repeat_results.exists():
    rows = json.loads(repeat_results.read_text())
    if {row['mode'] for row in rows} != set(modes) or any(row['returncode'] or row['failure'] for row in rows):
        raise RuntimeError('existing equal-work repeat is incomplete')
else:
    subprocess.run([sys.executable, str(HERE / 'benchmark.py'), '--comparison', 'equal-work', '--steps', '20', '--parallel', '92', '--accum', '5', '--modes', *modes, '--gpu', str(a.gpu), '--output', str(out)], check=True)

# Use the same inference batch and validation windows for final checkpoints,
# independently of the training batch used in the maximum-memory condition.
for mode in modes:
    sources = []
    for result_path in sorted((ROOT / f'max-batch-time-{mode}').glob(f'equal-time_{mode}_p*_a5_lr0.001/result.json')):
        row = json.loads(result_path.read_text())
        if not row.get('returncode') and not row.get('failure'):
            sources.append(result_path.parent)
    if len(sources) != 1:
        raise RuntimeError(f'expected one successful max-batch run for {mode}, found {len(sources)}')
    source = sources[0]
    target = ROOT / 'uniform-validation' / mode
    if target.exists():
        raise RuntimeError(f'refusing to overwrite {target}')
    target.mkdir(parents=True)
    command = json.loads((source / 'command.json').read_text())
    command[command.index('--model') + 1] = str(source / 'final.gguf')
    command[command.index('--epochs') + 1] = '0'
    command[command.index('--parallel') + 1] = '4'
    command[command.index('--grad-accum') + 1] = '1'
    command[command.index('--max-windows') + 1] = '4'
    command[command.index('--output') + 1] = str(target / 'evaluation.gguf')
    (target / 'command.json').write_text(json.dumps(command, indent=2)+'\n')
    uuid = ['GPU-273978e4-75bc-9522-1b04-2f7314704d05', 'GPU-3eefa6e2-21d9-ff3b-d17f-2ba8626e8c92'][a.gpu]
    env = os.environ | dict(CUDA_VISIBLE_DEVICES=uuid, OMP_NUM_THREADS='8')
    env.pop('QAT_TRAIN_SECONDS', None)
    with (target / 'train.log').open('w') as f:
        rc = subprocess.run(command, env=env, stdout=f, stderr=subprocess.STDOUT, cwd='/mnt/openwebui/AIKAR/From-scratch', timeout=300).returncode
    (target / 'result.json').write_text(json.dumps(dict(mode=mode,returncode=rc,scope='frozen final checkpoint; epochs0; identical parallel4 evaluation,108 selected validation windows'))+'\n')
    if rc:
        raise RuntimeError('uniform frozen checkpoint evaluation failed')
