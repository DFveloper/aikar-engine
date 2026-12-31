"""CPU reference against the frozen evaluator, including long packed replay."""
import ctypes as ct
import json
import os
from pathlib import Path
import sys

import numpy as np

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '2')
root = Path(__file__).parent
research = Path.home() / 'research/bada-mixed-precision'
sys.path.insert(0, str(research))
from evolve.runtime import Session

c = json.loads((root / 'results/genome.json').read_text())
reference = ct.CDLL('/mnt/openwebui/AIKAR/From-scratch/libbada-reference.so')
reference.bada_reference.argtypes = [ct.c_void_p] * 4 + [ct.c_int64, ct.c_int, ct.c_int64] + [ct.c_float] * 5
cuda = ct.CDLL('/mnt/openwebui/AIKAR/From-scratch/libbada-replay.so')
cuda.bada_replay.argtypes = [ct.c_void_p] * 4 + [ct.c_int64, ct.c_int, ct.c_int64] + [ct.c_float] * 5 + [ct.c_uint32, ct.c_void_p, ct.c_void_p]
rows = []
for seed in [1777, 2903]:
    rng = np.random.default_rng(seed)
    n = 4832
    initial = rng.normal(0, .1, n).astype(np.float32)
    g = np.empty((100000, n), np.float32)
    for start in range(0, len(g), 1000):
        g[start:start + 1000] = rng.standard_t(3, (1000, n)) * np.geomspace(1e-5, .03, n)
    for steps in [1, 180, 720, 2160, 100000]:
        with Session(1, c, steps=max(steps, 12)) as s:
            frozen = s.fixed_replay([c], g[:steps], initial)
        for kind, lib in [('cpu', reference), ('cuda', cuda)]:
            w = initial.copy()
            m = np.zeros(2718, np.uint8)
            v = np.zeros(1208, np.uint8)
            args = [w.ctypes.data, g.ctypes.data, m.ctypes.data, v.ctypes.data, n, steps, 1, c['lr'], c['wd'], c['beta1'], c['beta2'], 1e-8]
            if kind == 'cuda':
                ms, memory = ct.c_float(), ct.c_size_t()
                rc = lib.bada_replay(*args, 0, ct.byref(ms), ct.byref(memory))
            else:
                rc = lib.bada_reference(*args)
            assert rc == 0
            expected = frozen['final'].ravel()
            error = float(np.linalg.norm(w.astype(np.float64) - expected) / max(np.linalg.norm(expected.astype(np.float64) - initial), 1e-30))
            row = dict(seed=seed, steps=steps, implementation=kind, update_relative_error=error, momentum_bytes_equal=bool(np.array_equal(m, frozen['momentum'])), statistic_bytes_equal=bool(np.array_equal(v, frozen['statistic'])), finite=bool(np.isfinite(w).all()))
            rows.append(row)
            print(json.dumps(row), flush=True)
            (root / 'results/reference_parity.json').write_text(json.dumps(rows, indent=2) + '\n')
            if kind == 'cuda':
                assert row['momentum_bytes_equal'] and row['statistic_bytes_equal'] and error == 0
            assert row['finite'] and error < .01
