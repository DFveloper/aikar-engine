"""Distinguish codec distortion from exact packed-evaluator parity, using CPU only."""
import ctypes as ct
import json
from pathlib import Path

import numpy as np

root = Path(__file__).parent
config = json.loads((root / 'results/genome.json').read_text())
lib = ct.CDLL('/mnt/openwebui/AIKAR/From-scratch/libbada-reference.so')
lib.bada_reference.argtypes = [ct.c_void_p] * 4 + [ct.c_int64, ct.c_int, ct.c_int64] + [ct.c_float] * 5
rows = []
for seed in [71, 1777, 2903]:
    rng = np.random.default_rng(seed)
    n = 4832
    initial = rng.normal(0, .1, n).astype(np.float32)
    gradients = (rng.standard_t(5, (2160, n)) * np.geomspace(1e-4, .03, n)).astype(np.float32)
    gradients[::17, ::7] = 0
    dense = np.zeros(n, np.float32)
    checkpoints = {}
    for t, g in enumerate(gradients, 1):
        if t % 120 == 0:
            dense.fill(0)
        dense = np.float32(config['beta1'])*dense + np.float32(1-np.float32(config['beta1']))*g
        if t in [1, 180, 720, 2160]:
            checkpoints[t] = dense.copy()
    for steps, exact in checkpoints.items():
        w = initial.copy()
        m = np.zeros(2718, np.uint8)
        v = np.zeros(1208, np.uint8)
        rc = lib.bada_reference(w.ctypes.data, gradients.ctypes.data, m.ctypes.data, v.ctypes.data, n, steps, 1, config['lr'], config['wd'], config['beta1'], config['beta2'], 1e-8)
        assert rc == 0
        blocks = m.reshape(-1, 18)
        scales = blocks[:, :2].copy().view('<f2').astype(np.float32)
        codes = np.concatenate([blocks[:, 2:] & 15, blocks[:, 2:] >> 4], axis=1).astype(np.float32)-8
        decoded = (scales*codes).ravel()
        error = float(np.linalg.norm(decoded.astype(np.float64)-exact)/max(np.linalg.norm(exact.astype(np.float64)), 1e-30))
        rows.append(dict(seed=seed, steps=steps, relative_error_vs_dense_ema=error, finite=bool(np.isfinite(decoded).all()), scope='unquantized dense EMA with the same applied gradients and120-step restarts; this codec distortion is distinct from zero optimized/evaluator parity error'))
(root / 'results/momentum_distortion.json').write_text(json.dumps(rows, indent=2)+'\n')
print(json.dumps(rows, indent=2))
