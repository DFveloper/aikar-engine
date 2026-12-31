"""Compare all optimizers at shared completed update counts, independently of wall time."""
import argparse
import json
from pathlib import Path
import re

p = argparse.ArgumentParser()
p.add_argument('--root', type=Path, default=Path('/mnt/openwebui/AIKAR/From-scratch/artifacts/bada-gen57-production'))
p.add_argument('--output', type=Path, default=Path(__file__).parent / 'results/equal_steps.json')
a = p.parse_args()
modes = {}
for path in sorted(a.root.glob('main-equal-time-gpu*/equal-time_*/train.log')):
    mode = path.parent.name.split('_')[1]
    text = path.read_text(errors='replace')
    validation = {int(s):dict(nll=float(loss), accuracy_percent=float(acc)) for s,loss,acc in re.findall(r'validation: step=(\d+) epoch=\d+ loss=([\d.eE+-]+) acc=([\d.eE+-]+)%', text)}
    losses = {int(step):float(loss) for step,loss in re.findall(r'loss: epoch=\d+ window=\d+ step=(\d+) loss=([\d.eE+-]+)', text)}
    throughput = {int(s):dict(input_tokens=int(inp),supervised_tokens=int(sup),elapsed_s=float(seconds)) for s,inp,sup,seconds in re.findall(r'throughput: step=(\d+) input_tokens=(\d+) supervised_tokens=(\d+) elapsed_s=([\d.eE+-]+)', text)}
    modes[mode] = dict(validation=validation, training_loss=losses, throughput=throughput)
if set(modes) != {'adamw','int8','bada9','bada'}:
    raise RuntimeError('all four optimizer logs are required')
common = sorted(set.intersection(*(set(x['validation']) & set(x['throughput']) for x in modes.values())))
rows=[]
for step in common:
    observations={}
    tokens=set()
    for mode,data in modes.items():
        val = data['validation'][step]
        work=data['throughput'][step]
        tokens.add((work['input_tokens'],work['supervised_tokens']))
        observations[mode] = dict(**val, **work, training_update_loss=data['training_loss'].get(step))
    if len(tokens) != 1:
        raise AssertionError(f'token counts differ at step{step}')
    rows.append(dict(step=step, observations=observations))
record=dict(step_definition='one parameter update after five accumulated minibatches at parallel92,context512',selection='all shared recorded validation/update counts; latest common step is the long comparison endpoint',timing_scope='descriptive only: sustained runs have active SW thermal throttling; do not infer optimizer-caused speedups',common_steps=common,latest_common_step=common[-1] if common else None,rows=rows)
a.output.write_text(json.dumps(record,indent=2)+'\n')
parts=['# Equal optimizer-step comparison','','One step is one parameter update after five accumulated minibatches. Every row asserts equal input and supervised token counts across all four optimizers. Wall time is descriptive because thermal throttling varied between sequential runs.','', '| Step | Mode | Input tokens | Supervised tokens | Training update loss | Validation NLL | Validation accuracy % | Observed seconds |','|---:|---|---:|---:|---:|---:|---:|---:|']
for row in rows:
    for mode,x in sorted(row['observations'].items()):
        loss=x['training_update_loss']
        parts.append(f"| {row['step']} | {mode} | {x['input_tokens']} | {x['supervised_tokens']} | {loss:.8f} | {x['nll']:.8f} | {x['accuracy_percent']:.4f} | {x['elapsed_s']:.6f} |")
(a.output.parent.parent / 'EQUAL_STEPS.md').write_text('\n'.join(parts)+'\n')
print(json.dumps(dict(latest_common_step=record['latest_common_step'],latest=rows[-1] if rows else None),indent=2))
