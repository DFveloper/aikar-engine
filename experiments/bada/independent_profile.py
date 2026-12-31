"""Independent tanh classifier profile, absent from the frozen 64-ReLU search proxy."""
import argparse
import ctypes as ct
import json
import os
from pathlib import Path

import numpy as np

os.environ.setdefault('CUDA_VISIBLE_DEVICES', 'GPU-3eefa6e2-21d9-ff3b-d17f-2ba8626e8c92')
root = Path(__file__).parent
parser = argparse.ArgumentParser()
parser.add_argument('--steps', type=int, default=2160)
parser.add_argument('--cpu', action='store_true')
parser.add_argument('--output-prefix', default='independent_profile')
args = parser.parse_args()
interval = max(12, (args.steps // 180 // 12) * 12)
lib = ct.CDLL('/mnt/openwebui/AIKAR/From-scratch/libbada-reference.so' if args.cpu else '/mnt/openwebui/AIKAR/From-scratch/libbada-replay.so')
if not args.cpu:
    lib.bada_replay.argtypes = [ct.c_void_p] * 4 + [ct.c_int64, ct.c_int, ct.c_int64] + [ct.c_float] * 5 + [ct.c_uint32, ct.c_void_p, ct.c_void_p]
if args.cpu:
    lib.bada_reference.argtypes = [ct.c_void_p] * 4 + [ct.c_int64, ct.c_int, ct.c_int64] + [ct.c_float] * 5
D, H, C = 40, 24, 5
N = D * H + H + H * C + C


def forward(w, x, y, gradient=False):
    a = w[:D*H].reshape(D, H)
    b = w[D*H:D*H+H]
    v = w[D*H+H:-C].reshape(H, C)
    h = np.tanh(x @ a + b)
    z = h @ v + w[-C:]
    z -= z.max(axis=1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(axis=1, keepdims=True)
    loss = float(-np.log(np.maximum(p[np.arange(len(y)), y], 1e-30)).mean())
    accuracy = float((p.argmax(axis=1) == y).mean())
    if not gradient:
        return loss, accuracy
    p[np.arange(len(y)), y] -= 1
    p /= len(y)
    dh = (p @ v.T) * (1 - h*h)
    return np.concatenate([(x.T @ dh).ravel(), dh.sum(0), (h.T @ p).ravel(), p.sum(0)]).astype(np.float32)


rows = []
for seed in [19007, 27011, 39019]:
    rng = np.random.default_rng(seed)
    # Correlated, heavy-tailed inputs; probabilistic teacher labels avoid a separable proxy.
    x = (rng.standard_t(4, (1792, D)) @ (np.eye(D) + .1 * rng.normal(size=(D, D)))).astype(np.float32)
    x /= np.sqrt((x*x).mean(axis=0))
    teacher = rng.normal(0, .18, N).astype(np.float32)
    a = teacher[:D*H].reshape(D, H)
    h = np.tanh(x @ a + teacher[D*H:D*H+H])
    z = h @ teacher[D*H+H:-C].reshape(H, C) + teacher[-C:]
    probs = np.exp(z - z.max(1, keepdims=True)); probs /= probs.sum(1, keepdims=True)
    y = np.array([rng.choice(C, p=p) for p in probs])
    initial = rng.normal(0, .08, N).astype(np.float32)
    batches = rng.integers(0, 1280, (args.steps, 32))
    curves = {}
    for optimizer in ['adamw', 'bada']:
        w = initial.copy()
        m = np.zeros(N, np.float32) if optimizer == 'adamw' else np.zeros((N+31)//32*18, np.uint8)
        v = np.zeros(N, np.float32) if optimizer == 'adamw' else np.zeros((N+7)//8*2, np.uint8)
        curve = []
        observed_steps = []
        for step in range(args.steps + 1):
            if step % interval == 0 or step == args.steps:
                observed_steps.append(step)
                curve.append([forward(w, x[:1280], y[:1280])[0], *forward(w, x[1280:], y[1280:])])
            if step == args.steps:
                break
            g = forward(w, x[batches[step]], y[batches[step]], True)
            if optimizer == 'adamw':
                m = np.float32(.9)*m + np.float32(1-np.float32(.9))*g
                v = np.float32(.999)*v + np.float32(1-np.float32(.999))*(g*g)
                w = w * np.float32(1-.001*.01) - .001*(m/np.float32(1-float(np.float32(.9))**(step+1)))/(np.sqrt(v/np.float32(1-float(np.float32(.999))**(step+1)))+1e-8)
            else:
                ms, memory = ct.c_float(), ct.c_size_t()
                base = [w.ctypes.data, g.ctypes.data, m.ctypes.data, v.ctypes.data, N, 1, step+1, .001, .01, .9, .999, 1e-8]
                rc = lib.bada_reference(*base) if args.cpu else lib.bada_replay(*base, 0, ct.byref(ms), ct.byref(memory))
                assert rc == 0
            assert np.isfinite(w).all()
        curves[optimizer] = np.asarray(curve)
    target = curves['adamw'][-1, 0]
    row = dict(seed=seed, profile='40-24-5 tanh, Student-t correlated features, probabilistic teacher, batch32', steps=args.steps, implementation='cpu_reference' if args.cpu else 'fused_cuda', parameters=N, lr=.001, weight_decay=.01)
    for optimizer, curve in curves.items():
        crossing = np.flatnonzero(curve[:, 0] <= target)
        match = None
        if len(crossing):
            j = crossing[0]
            frac = (curve[j-1,0]-target)/max(curve[j-1,0]-curve[j,0], 1e-30) if j else 0
            match = float(curve[j-1,1]+frac*(curve[j,1]-curve[j-1,1])) if j else float(curve[0,1])
        row[optimizer] = dict(step_auc=float(np.trapz(curve[:,0], x=observed_steps)/args.steps), match_val=match, final_val=float(curve[-1,1]), final_accuracy=float(curve[-1,2]), finite=True)
    rows.append(row)
    np.savez_compressed(root / f'results/{args.output_prefix}_{seed}.npz', **curves)
    (root / f'results/{args.output_prefix}.json').write_text(json.dumps(rows, indent=2)+'\n')
    print(json.dumps(row), flush=True)
