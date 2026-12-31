"""Build research tables from completed benchmark records and retain raw observations."""
import argparse
import csv
import json
from pathlib import Path
import re
import statistics
import subprocess
import sys

p = argparse.ArgumentParser()
p.add_argument('--root', type=Path, default=Path('/mnt/openwebui/AIKAR/From-scratch/artifacts/bada-gen57-production'))
p.add_argument('--output', type=Path, default=Path(__file__).parent / 'results')
a = p.parse_args()
a.output.mkdir(parents=True, exist_ok=True)
subprocess.run([sys.executable, str(Path(__file__).with_name('parse_results.py')), str(a.root), '--output', str(a.output / 'all_training_results.json')], check=True)
rows = json.loads((a.output / 'all_training_results.json').read_text())
summary = []
for x in rows:
    if 'mode' not in x:
        continue
    state = x.get('state', {})
    final = x.get('final_validation') or {}
    initial = x.get('initial_validation') or {}
    end = x.get('throughput', [])[-1] if x.get('throughput') else {}
    config = x.get('configuration', {})
    location = Path(x['path']).parent.name
    group = 'other'
    if location.startswith('main-equal-work-'):
        group = 'shared-lr-equal-work-first-pass'
    elif location.startswith('repeat-equal-work-'):
        group = 'shared-lr-equal-work-repeat'
    elif location.startswith('main-equal-time-'):
        group = 'shared-lr-equal-time'
    elif location.startswith('max-batch-time-'):
        group = 'max-batch-equal-time'
    elif location.startswith('lr-grid-'):
        group = 'lr-grid'
    elif location.startswith('profile-steady-'):
        group = 'profile-only'
    record = dict(group=group, mode=x['mode'], successful=x.get('returncode') == 0 and not x.get('failure'), parallel=config.get('parallel'), accum=config.get('accum'), lr=config.get('lr'), final_step=final.get('step'), initial_nll=initial.get('nll'), validation_nll=final.get('nll'), validation_accuracy_percent=final.get('accuracy_percent'), peak_vram_mib=x.get('peak_gpu_used_mib'), packed_bytes=state.get('packed_bytes'), persistent_bpw=state.get('actual_bpw'), master_bytes=state.get('master_bytes'), alignment_bytes=state.get('alignment_bytes'), step_latency_ms=x.get('step_latency_median_us', 0) / 1000 if x.get('step_latency_median_us') is not None else None, optimizer_kernel_us=x.get('optimizer_kernel_latency_us'), optimizer_cpu_us=x.get('optimizer_cpu_latency_us'), elapsed_s=end.get('elapsed_s'), input_tokens_s=end.get('input_tokens_s'), supervised_tokens_s=end.get('supervised_tokens_s'), input_tokens=end.get('input_tokens'), supervised_tokens=end.get('supervised_tokens'), within_600s=x.get('completed_within_600s'), training_loss_all_finite=x.get('training_loss_all_finite'), path=x['path'])
    summary.append(record)
(a.output / 'training_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
fields = [k for k in summary[0] if k != 'within_600s'] if summary else []
with (a.output / 'training_summary.csv').open('w') as f:
    writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
    writer.writeheader(); writer.writerows(summary)

selected = [x for x in summary if x['successful'] and x['group'] in ['lr-grid', 'shared-lr-equal-work-first-pass']]
tuning = {}
for mode in ['adamw', 'int8', 'bada9', 'bada']:
    candidates = [x for x in selected if x['mode'] == mode and x['validation_nll'] is not None]
    if candidates:
        winner = min(candidates, key=lambda x:x['validation_nll'])
        tuning[mode] = dict(grid_complete=sorted({x['lr'] for x in candidates}) == [0.0003, 0.001, 0.003], selection_status='best observed among completed runs; not a completed tuned comparison unless grid_complete=true', lr=winner['lr'], validation_nll=winner['validation_nll'], evaluated_lrs=sorted({x['lr'] for x in candidates}), source=winner['path'], scope='20-update validation-selected LR grid; same initial weights, tokens and batch; no independent tuned holdout')
(a.output / 'lr_selection.json').write_text(json.dumps(tuning, indent=2) + '\n')

parts = ['# Measured training tables', '', 'All values below come from completed raw records. A blank value means it was not measured. No failed run is counted as a successful comparison.', '']
for group in ['shared-lr-equal-work-first-pass', 'shared-lr-equal-work-repeat', 'shared-lr-equal-time', 'max-batch-equal-time', 'lr-grid', 'profile-only']:
    subset = [x for x in summary if x['successful'] and x['group'] == group]
    if not subset:
        continue
    parts += [f'## {group}', '', '| Mode | LR | Parallel | Step | Val NLL | Acc % | Peak MiB | State bpw | Median step ms | Input tok/s | Supervised tok/s | Input tokens | Seconds |', '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for x in sorted(subset, key=lambda x:(x['mode'], x['lr'] or 0)):
        def fmt(k):
            v = x[k]
            return '' if v is None else f'{v:.6g}' if isinstance(v, float) else str(v)
        parts.append('| ' + ' | '.join(fmt(k) for k in ['mode','lr','parallel','final_step','validation_nll','validation_accuracy_percent','peak_vram_mib','persistent_bpw','step_latency_ms','input_tokens_s','supervised_tokens_s','input_tokens','elapsed_s']) + ' |')
    parts += ['']
parts += ['## Interpretation limits', '', 'The first equal-work AdamW pass briefly overlapped an integration test, so its peak/timing is excluded from performance conclusions. Use the isolated repeat for equal-work performance. Equal-time stops at a completed update boundary; actual elapsed seconds and completed-token counts before600 seconds are recorded separately. CUDA event profiles disable graph capture and add synchronization, so they cannot be used as throughput runs. BADA9 is the original CPU-state baseline. Shared-LR and tuned-LR scores remain separate. A single real-model initialization/data order is not a confidence interval or an independent generalization study.', '']
(a.output.parent / 'MEASURED.md').write_text('\n'.join(parts))
print(json.dumps(dict(completed=len(summary), groups={group:sum(x['group']==group and x['successful'] for x in summary) for group in sorted({x['group'] for x in summary})}, tuning=tuning), indent=2))
