"""Inspect final model and optimizer payloads without starting a GPU context."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

workspace = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(workspace / 'gguf-py'))
import gguf

p = argparse.ArgumentParser()
p.add_argument('--root', type=Path, default=Path('/mnt/openwebui/AIKAR/From-scratch/artifacts/bada-gen57-production'))
p.add_argument('--output', type=Path, default=Path(__file__).parent / 'results/checkpoint_finiteness.json')
a = p.parse_args()
rows = []
for result_path in sorted(a.root.glob('main-equal-time-gpu*/equal-time_*/result.json')):
    result = json.loads(result_path.read_text())
    if result['returncode'] or result['failure']:
        continue
    row = dict(mode=result['mode'], checked=[], invalid=[], scope='final saved model, FP32 master weights, packed momentum scales and second-moment state; raw gradient NaN/Inf counts were not instrumented')
    for filename in ['final.gguf', 'final.gguf.qat-state.gguf']:
        reader = gguf.GGUFReader(str(result_path.parent / filename))
        for tensor in reader.tensors:
            kind = tensor.tensor_type
            data = np.asarray(tensor.data)
            if kind == gguf.GGMLQuantizationType.F32:
                valid = bool(np.isfinite(data).all())
            elif kind in [gguf.GGMLQuantizationType.Q4_0, gguf.GGMLQuantizationType.Q8_0]:
                stride = 18 if kind == gguf.GGMLQuantizationType.Q4_0 else 34
                raw = data.view(np.uint8).reshape(-1, stride)
                scales = raw[:, :2].copy().view('<f2')
                valid = bool(np.isfinite(scales).all())
            elif kind == gguf.GGMLQuantizationType.I8 and tensor.name.startswith('qat.v.'):
                stat = data.view(np.uint8).reshape(-1).copy().view('<f2')
                valid = bool(np.isfinite(stat).all() and (stat >= 0).all())
            else:
                raise RuntimeError(f'unhandled state format {kind}: {tensor.name}')
            row['checked'].append(dict(file=filename, tensor=tensor.name, type=kind.name, finite=valid))
            if not valid:
                row['invalid'].append(tensor.name)
    row['all_finite'] = not row['invalid']
    rows.append(row)
a.output.write_text(json.dumps(rows, indent=2) + '\n')
print(json.dumps([dict(mode=r['mode'], tensors=len(r['checked']), all_finite=r['all_finite']) for r in rows]))
assert all(r['all_finite'] for r in rows)
