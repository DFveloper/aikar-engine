"""Replay the frozen evaluator. Does not invoke evolutionary search."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tarfile

import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--research', type=Path, default=Path.home() / 'research/bada-mixed-precision')
    p.add_argument('--output', type=Path, default=Path(__file__).parent / 'results')
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    root = args.research / 'artifacts/bada_baram_modular_20261230'
    inspection = json.loads((root / 'candidate_4dfccdc7776d/inspection.json').read_text())
    c = inspection['config']
    audit = {}
    for name in ['bada_frontier.json', 'baram_frontier.json', 'gene_registry.json', 'lineage.json', 'post_selection_verification.json', 'validation.json', 'report.md', 'summary.json', 'RUN.md', 'recovery_audit.md']:
        path = root / name
        h = hashlib.sha256()
        with path.open('rb') as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b''):
                h.update(chunk)
        entry = dict(bytes=path.stat().st_size, sha256=h.hexdigest())
        if path.suffix == '.json':
            obj = json.loads(path.read_text())
            entry['entries'] = len(obj)
            entry['empty'] = not bool(obj)
        else:
            entry['text'] = path.read_text()
        audit[name] = entry
    for path in sorted(root.glob('source_snapshot*.tar.gz')):
        with tarfile.open(path) as f:
            members = f.getmembers()
            audit[path.name] = dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(), files=len(members), uncompressed_bytes=sum(m.size for m in members))
    audit['disk'] = {str(path): dict(zip(('total', 'used', 'free'), __import__('shutil').disk_usage(path))) for path in [root, Path('/mnt/openwebui/AIKAR/From-scratch')]}
    (args.output / 'source_audit.json').write_text(json.dumps(audit, indent=2) + '\n')
    (args.output / 'genome.json').write_text(json.dumps(c, indent=2) + '\n')
    sys.path.insert(0, str(args.research))
    os.environ.setdefault('CUDA_VISIBLE_DEVICES', '1')
    from evolve.runtime import DEFAULT, Session
    from evolve.study import metrics
    results = []
    for task, data_seed, seed in [('hetero', 901, 71), ('hetero', 1901, 107), ('hetero', 2901, 211)]:
        base = {**DEFAULT, 'method': 2, 'group': 32}
        with Session(1, base, steps=2160) as s:
            b = s.run([base], task, data_seed, [seed], steps=2160)
        with Session(1, c, steps=2160) as s:
            r = s.run([c], task, data_seed, [seed], steps=2160)
            bench = s.benchmark([c])
        m = metrics(r['curves'][0], r['times_ms'], 0, dict(curves=b['curves'][0], times_ms=b['times_ms']), 2160)
        row = dict(task=task, data_seed=data_seed, seed=seed, metrics=m, benchmark=bench, finite=bool(np.isfinite(r['curves']).all()), baseline_final=b['curves'][0, -1].tolist())
        results.append(row)
        np.savez_compressed(args.output / f'proxy_{data_seed}_{seed}.npz', curves=r['curves'], times=r['times_ms'], baseline=b['curves'], baseline_times=b['times_ms'])
        (args.output / 'proxy_reproduction.json').write_text(json.dumps(results, indent=2) + '\n')
        print(json.dumps(row), flush=True)


if __name__ == '__main__':
    main()
