"""Export measured training curves using matplotlib; failed runs remain in raw records."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

p = argparse.ArgumentParser()
p.add_argument('--root', type=Path, default=Path('/mnt/openwebui/AIKAR/From-scratch/artifacts/bada-gen57-production'))
p.add_argument('--output', type=Path, default=Path(__file__).parent / 'results')
a = p.parse_args()
a.output.mkdir(parents=True, exist_ok=True)
colors = dict(adamw='#444444', int8='#bb7733', bada9='#4488bb', bada='#bb3355')
fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
for comparison, ax in zip(['equal-work', 'equal-time'], axes):
    paths = sorted(a.root.glob(f'main-{comparison}-gpu*/{comparison}_results.json'))
    for path in paths:
        for row in json.loads(path.read_text()):
            if row['returncode'] or row['failure']:
                continue
            val = {item['step']: item['nll'] for item in row['validation']}
            if not val:
                continue
            if comparison == 'equal-time':
                observed = {item['step']: item['elapsed_s'] for item in row['throughput']}
                x = [0 if step == 0 else observed.get(step, np.nan) for step in sorted(val)]
                ax.set_xlabel('Training time including periodic evaluation (s)')
            else:
                x = sorted(val)
                ax.set_xlabel('Optimizer updates')
            ax.plot(x, [val[step] for step in sorted(val)], marker='o', markersize=3, color=colors[row['mode']], label=row['mode'])
    ax.set_ylabel('Supervised validation NLL')
    ax.set_title(comparison)
    ax.grid(alpha=.2)
    if ax.lines:
        ax.legend()
fig.suptitle('6.8M Q4_0 QAT, shared LR0.001, seed42, batch92 x accumulation5')
fig.savefig(a.output / 'model_training.png', dpi=180)
fig.savefig(a.output / 'model_training.pdf')
plt.close(fig)

profile = a.output / 'independent_profile.json'
long = a.output / 'long_neural.json'
if profile.exists() and long.exists():
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for path, ax in zip([profile, long], axes):
        rows = json.loads(path.read_text())
        for row in rows:
            x = row['adamw']['final_val']
            y = row['bada']['final_val']
            ax.scatter(x, y, color=colors['bada'])
            ax.annotate(str(row['seed']), (x, y), xytext=(4, 4), textcoords='offset points', fontsize=8)
        values = [r[mode]['final_val'] for r in rows for mode in ['adamw', 'bada']]
        lo, hi = min(values), max(values)
        pad = max(.01, (hi-lo)*.1)
        ax.plot([lo-pad, hi+pad], [lo-pad, hi+pad], color='#888888', linestyle='--')
        ax.set_xlim(lo-pad, hi+pad); ax.set_ylim(lo-pad, hi+pad)
        ax.set_xlabel('AdamW final validation loss')
        ax.set_ylabel('BADA final validation loss')
        ax.set_title(f"Independent tanh classifier, {rows[0]['steps']:,} steps")
        ax.grid(alpha=.2)
    fig.savefig(a.output / 'independent_generalization.png', dpi=180)
    fig.savefig(a.output / 'independent_generalization.pdf')

matched_path = a.output / 'equal_steps.json'
if matched_path.exists():
    matched = json.loads(matched_path.read_text())
    if matched['rows']:
        fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
        for mode in ['adamw', 'int8', 'bada9', 'bada']:
            ax.plot([row['step'] for row in matched['rows']], [row['observations'][mode]['nll'] for row in matched['rows']], marker='o', markersize=3, color=colors[mode], label=mode)
        ax.set_xlabel('Completed optimizer updates (same tokens for every mode)')
        ax.set_ylabel('Supervised validation NLL')
        ax.set_title('Same-step comparison, batch92 x accumulation5, LR0.001')
        ax.grid(alpha=.2); ax.legend()
        fig.savefig(a.output / 'equal_steps.png', dpi=180)
        fig.savefig(a.output / 'equal_steps.pdf')
        plt.close(fig)
