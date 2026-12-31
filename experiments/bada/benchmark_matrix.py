"""Run bounded LR tuning and maximum-batch timing after the primary comparison."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path('/mnt/openwebui/AIKAR/From-scratch/artifacts/bada-gen57-production')
SCRIPT = Path(__file__).with_name('benchmark.py')

p = argparse.ArgumentParser()
p.add_argument('--gpu', type=int, choices=[0, 1], required=True)
a = p.parse_args()
modes = ['adamw', 'bada'] if a.gpu == 0 else ['int8']
primary = ROOT / f'main-equal-time-gpu{a.gpu + 1}' / 'equal-time_results.json'
start = time.monotonic()
while True:
    if primary.exists():
        try:
            rows = json.loads(primary.read_text())
        except json.JSONDecodeError:
            rows = []
        if any(x['returncode'] or x['failure'] for x in rows):
            raise RuntimeError('primary comparison failed')
        if len(rows) == len(modes):
            break
    if time.monotonic() - start > 3600:
        raise RuntimeError('primary completion wait timed out')
    time.sleep(2)

for mode in modes:
    parallel = 94 if mode == 'adamw' else 95
    out = ROOT / f'max-batch-time-{mode}'
    subprocess.run([sys.executable, str(SCRIPT), '--comparison', 'equal-time', '--seconds', '600', '--parallel', str(parallel), '--accum', '5', '--modes', mode, '--gpu', str(a.gpu), '--output', str(out)], check=True)

# Same three-point LR grid and update/token budget for every optimizer.
# LR0.001 comes from the primary equal-work comparison, avoiding a duplicate run.
for lr in ['0.0003', '0.003']:
    out = ROOT / f'lr-grid-gpu{a.gpu + 1}-{lr}'
    subprocess.run([sys.executable, str(SCRIPT), '--comparison', 'equal-work', '--steps', '20', '--parallel', '92', '--accum', '5', '--modes', *modes, '--gpu', str(a.gpu), '--lr', lr, '--output', str(out)], check=True)
