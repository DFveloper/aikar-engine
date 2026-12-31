"""Collect measured training records without inventing missing fields."""
import argparse
import json
from pathlib import Path
import re
import statistics

p = argparse.ArgumentParser()
p.add_argument('root', type=Path)
p.add_argument('--output', type=Path)
a = p.parse_args()
rows = []
for path in sorted(a.root.glob('**/result.json')):
    row = json.loads(path.read_text())
    if not isinstance(row, dict) or not (path.parent / 'train.log').exists():
        continue
    log = (path.parent / 'train.log').read_text(errors='replace')
    steps = [dict(step=int(s), supervised_tokens=int(tokens), duration_us=int(us)) for s, tokens, us in re.findall(r'(?:qat_)?step: step=(\d+) supervised_tokens=(\d+) duration_us=(\d+)', log)]
    row['step_records'] = steps
    row['step_latency_median_us'] = statistics.median(s['duration_us'] for s in steps) if steps else None
    row['step_latency_p95_us'] = sorted(s['duration_us'] for s in steps)[min(len(steps)-1, int(len(steps)*.95))] if steps else None
    state = re.findall(r'optimizer_state: parameters=(\d+) packed_bytes=(\d+) actual_bpw=([\d.eE+-]+) state_and_master_buffer_bytes=(\d+) device_state_and_master_buffer_bytes=(\d+) alignment_bytes=(\d+) master_bytes=(\d+)', log)
    if state:
        last = state[-1]
        row['state'] = dict(parameters=int(last[0]), packed_bytes=int(last[1]), actual_bpw=float(last[2]), state_and_master_buffer_bytes=int(last[3]), device_state_and_master_buffer_bytes=int(last[4]), alignment_bytes=int(last[5]), master_bytes=int(last[6]))
    row['path'] = str(path.parent)
    observed = row.get('throughput', [])
    if observed:
        row['actual_training_seconds'] = observed[-1]['elapsed_s']
        row['total_input_tokens'] = observed[-1]['input_tokens']
        row['total_supervised_tokens'] = observed[-1]['supervised_tokens']
        before_cutoff = [point for point in observed if point['elapsed_s'] <= 600]
        row['completed_within_600s'] = before_cutoff[-1] if before_cutoff else None
    losses = [dict(step=int(step), loss=float(loss)) for step, loss in re.findall(r'loss: epoch=\d+ window=\d+ step=(\d+) loss=([\d.eE+-]+)', log)]
    row['training_loss'] = losses
    row['training_loss_all_finite'] = all(__import__('math').isfinite(x['loss']) for x in losses)
    row['final_validation'] = row.get('validation', [None])[-1] if row.get('validation') else None
    row['initial_validation'] = row.get('validation', [None])[0] if row.get('validation') else None
    profiles = [dict(device=dev, mode=mode, elements=int(n), us=float(us)) for dev, mode, n, us in re.findall(r'optimizer_profile: device=(\w+) mode=(\w+) elements=(\d+) us=([\d.eE+-]+)', log)]
    row['optimizer_profiles'] = profiles
    row['optimizer_kernel_latency_us'] = sum(p['us'] for p in profiles if p['device'] == 'cuda') / len(steps) if profiles and steps else None
    row['optimizer_cpu_latency_us'] = sum(p['us'] for p in profiles if p['device'] == 'cpu') / len(steps) if profiles and steps else None
    row['optimizer_kernel_latency_scope'] = 'separate synchronized event profiling; kernel durations summed per optimizer update; CPU baseline uses host timing' if profiles else 'not measured in uninstrumented throughput run'
    rows.append(row)
text = json.dumps(rows, indent=2) + '\n'
if a.output:
    a.output.write_text(text)
else:
    print(text, end='')
