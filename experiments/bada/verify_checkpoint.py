"""Compare real-model BADA QAT checkpoint continuation with uninterrupted training."""
import hashlib
import json
import os
import resource
from pathlib import Path
import subprocess
import sys

import numpy as np

resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
workspace = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(workspace / 'gguf-py'))
import gguf

base = Path('/mnt/openwebui/AIKAR/From-scratch/artifacts/bada-gen57-production')
root = base / 'checkpoint-continuation'
root.mkdir(exist_ok=True)
original = json.loads((base / 'smoke-v2-gpu1/smoke_bada_p4_a1_lr0.001/command.json').read_text())
env = os.environ | {'CUDA_VISIBLE_DEVICES': 'GPU-273978e4-75bc-9522-1b04-2f7314704d05', 'OMP_NUM_THREADS': '8'}


def run(name, epochs, resume=None):
    out = root / name
    if out.exists():
        raise RuntimeError(f'refusing to overwrite {out}')
    out.mkdir()
    cmd = original.copy()
    cmd[cmd.index('--epochs') + 1] = str(epochs)
    cmd[cmd.index('--qat-out') + 1] = str(out / 'final.gguf')
    if resume:
        cmd += ['--qat-resume', str(resume)]
    (out / 'command.json').write_text(json.dumps(cmd, indent=2) + '\n')
    with (out / 'train.log').open('w') as f:
        result = subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT, cwd='/mnt/openwebui/AIKAR/From-scratch', timeout=300)
    if result.returncode:
        raise RuntimeError(f'{name} failed: {result.returncode}')
    return out / 'final.gguf'


first = run('first', 1)
expected = run('uninterrupted', 2)
resumed = run('resumed', 2, first)
results = []
for suffix in ['', '.qat-state.gguf']:
    a = gguf.GGUFReader(str(expected) + suffix)
    b = gguf.GGUFReader(str(resumed) + suffix)
    assert len(a.tensors) == len(b.tensors)
    different = []
    for x, y in zip(a.tensors, b.tensors):
        assert x.name == y.name and x.tensor_type == y.tensor_type
        if not np.array_equal(x.data, y.data):
            different.append(x.name)
    results.append(dict(file=suffix or 'model', tensors=len(a.tensors), different=different, byte_equal=not different))
(root / 'result.json').write_text(json.dumps(results, indent=2) + '\n')
(workspace / 'experiments/bada/results/qat_checkpoint.json').write_text(json.dumps(results, indent=2) + '\n')
print(json.dumps(results))
assert all(x['byte_equal'] for x in results)
