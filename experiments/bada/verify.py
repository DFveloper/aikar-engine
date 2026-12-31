"""Frozen-genome replay and independent packed CUDA verification."""
import argparse
import ctypes as ct
import json
import os
from pathlib import Path
import sys
import time

import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--research', type=Path, default=Path.home() / 'research/bada-mixed-precision')
    p.add_argument('--library', type=Path, default=Path('/mnt/openwebui/AIKAR/From-scratch/libbada-replay.so'))
    p.add_argument('--output', type=Path, default=Path(__file__).parent / 'results')
    p.add_argument('--long-steps', type=int, default=100000)
    args = p.parse_args()
    os.environ.setdefault('CUDA_VISIBLE_DEVICES', '1')
    sys.path.insert(0, str(args.research))
    from evolve.runtime import Session
    c = json.loads((args.output / 'genome.json').read_text())
    lib = ct.CDLL(str(args.library))
    lib.bada_replay.argtypes = [ct.c_void_p] * 4 + [ct.c_int64, ct.c_int, ct.c_int64] + [ct.c_float] * 5 + [ct.c_uint32, ct.c_void_p, ct.c_void_p]

    def run(w, g, m=None, v=None, start=1):
        n = w.size
        w = np.array(w, np.float32, copy=True)
        m = np.zeros((n + 31) // 32 * 18, np.uint8) if m is None else m.copy()
        v = np.zeros((n + 7) // 8 * 2, np.uint8) if v is None else v.copy()
        ms, memory = ct.c_float(), ct.c_size_t()
        rc = lib.bada_replay(w.ctypes.data, g.ctypes.data, m.ctypes.data, v.ctypes.data, n, len(g), start, c['lr'], c['wd'], c['beta1'], c['beta2'], 1e-8, 0, ct.byref(ms), ct.byref(memory))
        if rc:
            raise RuntimeError(f'CUDA error {rc}')
        return dict(final=w, momentum=m, statistic=v, cuda_ms=ms.value, state_bytes=memory.value)

    def decode(m):
        blocks = m.reshape(-1, 18)
        scales = blocks[:, :2].copy().view('<f2').astype(np.float32)
        q = np.concatenate([blocks[:, 2:] & 15, blocks[:, 2:] >> 4], axis=1).astype(np.float32) - 8
        return (scales * q).ravel()

    def relative(a, b):
        return float(np.linalg.norm(a.astype(np.float64) - b) / max(np.linalg.norm(b.astype(np.float64)), 1e-30))

    rows = []
    args.output.mkdir(parents=True, exist_ok=True)
    for seed in [71, 1777, 2903]:
        rng = np.random.default_rng(seed)
        n = 4832
        w = rng.normal(0, .1, n).astype(np.float32)
        # Mixture includes gradients with outliers, exact zeros and coordinate scale drift.
        g = (rng.standard_t(5, (2160, n)) * np.geomspace(1e-4, .03, n)).astype(np.float32)
        g[::17, ::7] = 0
        dense_m = np.zeros(n, np.float32)
        dense_at = {}
        for t, values in enumerate(g, start=1):
            if t % 120 == 0:
                dense_m.fill(0)
            dense_m = np.float32(c['beta1']) * dense_m + np.float32(1 - np.float32(c['beta1'])) * values
            if t in [1, 180, 720, 2160]:
                dense_at[t] = dense_m.copy()
        for steps in [1, 180, 720, 2160]:
            with Session(1, c, steps=max(steps, 12)) as s:
                ref = s.fixed_replay([c], g[:steps], w)
            got = run(w, g[:steps])
            row = dict(momentum_vs_dense_ema_relative_error=relative(decode(got['momentum']), dense_at[steps]), momentum_error_scope='decoded packed momentum vs an unquantized EMA with the same gradients and120-step restarts; separate from evaluator parity', seed=seed, steps=steps, update_relative_error=relative(got['final'] - w, ref['final'].ravel() - w), momentum_relative_error=relative(decode(got['momentum']), decode(ref['momentum'])), momentum_bytes_equal=bool(np.array_equal(got['momentum'], ref['momentum'])), statistic_bytes_equal=bool(np.array_equal(got['statistic'], ref['statistic'])), finite=bool(np.isfinite(got['final']).all()), cuda_us_per_step=got['cuda_ms'] * 1000 / steps, state_bytes=got['state_bytes'])
            rows.append(row)
            print(json.dumps(row), flush=True)
            (args.output / 'packed_parity.json').write_text(json.dumps(rows, indent=2) + '\n')
            if row['update_relative_error'] > 2e-4 or row['momentum_relative_error'] > 2e-3:
                raise AssertionError('frozen genome parity failed')
    tails = []
    for n in [1, 7, 8, 9, 31, 32, 33, 127, 128, 129, 4810]:
        rng = np.random.default_rng(n)
        w = rng.normal(0, .1, n).astype(np.float32)
        g = rng.normal(0, .001, (180, n)).astype(np.float32)
        a = run(w, g)
        b = run(w, g[:119])
        b = run(b['final'], g[119:], b['momentum'], b['statistic'], 120)
        assert np.array_equal(a['final'], b['final'])
        assert np.array_equal(a['momentum'], b['momentum'])
        assert np.array_equal(a['statistic'], b['statistic'])
        dirty = g[:1].copy()
        dirty[0, ::3] = np.nan
        dirty[0, 1::3] = np.inf
        safe = run(w, dirty)
        assert np.isfinite(safe['final']).all()
        enormous = np.full((1, n), np.finfo(np.float32).max, np.float32)
        rejected = run(w, enormous)
        assert np.array_equal(rejected['final'], w)
        assert not rejected['momentum'].any() and not rejected['statistic'].any()
        tails.append(dict(overflow_block_unchanged=True, n=n, bytes=a['state_bytes'], actual_bpw=a['state_bytes'] * 8 / n, tail_bytes=a['state_bytes'] - n * 6.5 / 8, split_resume_exact=True, nan_inf_finite=True))
    (args.output / 'tails.json').write_text(json.dumps(tails, indent=2) + '\n')
    # Bounded chunks avoid a 1.9 GiB gradient history and do not create checkpoints.
    long = []
    for seed in [1777, 2903]:
        rng = np.random.default_rng(seed)
        n = 4832
        state = dict(final=np.zeros(n, np.float32), momentum=None, statistic=None)
        elapsed = 0
        for start in range(1, args.long_steps + 1, 1000):
            steps = min(1000, args.long_steps - start + 1)
            g = (rng.standard_t(3, (steps, n)) * np.geomspace(1e-7, .01, n)).astype(np.float32)
            state = run(state['final'], g, state['momentum'], state['statistic'], start)
            elapsed += state['cuda_ms']
            assert np.isfinite(state['final']).all()
        long.append(dict(seed=seed, steps=args.long_steps, finite=True, state_bytes=state['state_bytes'], max_abs_weight=float(np.abs(state['final']).max()), cuda_us_per_step=elapsed * 1000 / args.long_steps, scope='independent heavy-tailed open-loop gradients; not neural training or full evaluator parity'))
        (args.output / 'long_run.json').write_text(json.dumps(long, indent=2) + '\n')
        print(json.dumps(long[-1]), flush=True)


if __name__ == '__main__':
    main()
