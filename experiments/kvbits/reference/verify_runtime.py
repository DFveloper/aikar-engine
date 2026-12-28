"""Serial, byte-exact Paged verification with local read-only model inputs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import subprocess

import numpy as np


def digest(path):
    return hashlib.file_digest(path.open('rb'), 'sha256').hexdigest()


def attention_records(path):
    records = []
    with path.open('rb') as stream:
        while header := stream.read(24):
            if len(header) != 24:
                raise RuntimeError('truncated attention header')
            call, logical, physical, iteration, size = struct.unpack('<iiiiq', header)
            if size <= 0 or size % 4:
                raise RuntimeError('invalid attention payload size')
            payload = stream.read(size)
            if len(payload) != size or not np.isfinite(np.frombuffer(payload, '<f4')).all():
                raise RuntimeError('truncated or non-finite attention payload')
            records.append((call, logical, physical, iteration))
    if not records:
        raise RuntimeError('empty attention dump')
    calls = {}
    for call, logical, physical, iteration in records:
        readers = calls.setdefault(call, [])
        if logical != len(readers):
            raise RuntimeError('missing or duplicate logical reader')
        readers.append((physical, iteration))
    if len({tuple(readers) for readers in calls.values()}) != 1:
        raise RuntimeError('reader order changed across decode calls')
    return {'records': len(records), 'calls': len(calls), 'readers_per_call': len(next(iter(calls.values())))}


def same_bytes(left, right):
    with left.open('rb') as a, right.open('rb') as b:
        while True:
            x, y = a.read(1024 * 1024), b.read(1024 * 1024)
            if x != y:
                raise RuntimeError(f'byte mismatch: {left} vs {right}')
            if not x:
                return


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', action='append', nargs=2, metavar=('ID', 'GGUF'), required=True)
    parser.add_argument('--gpu', required=True, help='UUID of an idle GPU; runs are serial')
    parser.add_argument('--build', type=Path, default=Path('build'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--page', type=int, default=16)
    parser.add_argument('--window', type=int, default=0, help='test-only SWA override; 0 keeps model metadata')
    parser.add_argument('--plain', action='store_true', help='omit scheduler callbacks for whole-graph runs')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    report = {'status': 'RUNNING', 'runs': [], 'pairs': [], 'page': args.page, 'plain': args.plain, 'window': args.window}
    report_path = args.out / 'report.json'
    try:
        for model_id, model in args.model:
            for dtype in ('f16', 'q8_kv'):
                for graphs in ('off', 'on'):
                    paths = []
                    for paged in (0, 1):
                        occupied = subprocess.check_output([
                            'nvidia-smi', '-i', args.gpu, '--query-compute-apps=pid', '--format=csv,noheader'
                        ], text=True).strip()
                        if occupied:
                            raise RuntimeError('selected GPU is occupied; leaving other processes untouched')
                        stem = args.out / f'{model_id}-{dtype}-graph-{graphs}-paged-{paged}'
                        env = {k: v for k, v in os.environ.items() if not k.startswith('LLAMA_LOOP_TEST_')}
                        env.pop('GGML_CUDA_HIGH_PRECISION', None)
                        env.pop('GGML_CUDA_DISABLE_GRAPHS', None)
                        env.update({
                            'VK_DRIVER_FILES': '/dev/null', 'CUDA_VISIBLE_DEVICES': args.gpu,
                            'LLAMA_LOOP_TEST_KVBITS': f'experiments/kvbits/artifacts/test-only-lumen4-{dtype}.gguf',
                            'LLAMA_LOOP_TEST_KV_TYPE': dtype, 'LLAMA_LOOP_TEST_KV_PAGED': str(paged),
                            'LLAMA_LOOP_TEST_KV_BLOCK_SIZE': str(args.page), 'LLAMA_LOOP_TEST_N_CTX': '512',
                            'LLAMA_LOOP_TEST_FINAL_STATE': str(stem) + '.state',
                            'LOOP_TEST_PROMPT': ' a' * 192 + ' 2 + 2 =', 'GGML_CUDA_GRAPH_DEBUG': '1',
                        })
                        if not args.plain:
                            env['LLAMA_LOOP_TEST_KV_ATTN_DUMP'] = str(stem) + '.attn'
                            env['LLAMA_LOOP_TEST_KV_AUDIT'] = '1'
                        if graphs == 'off':
                            env['GGML_CUDA_DISABLE_GRAPHS'] = '1'
                        command = [str(args.build / 'bin/test-gemma4-loop'), model, str(stem) + '.logits',
                                   '0', '64', '64', '99', 'layer', str(args.window), '0', 'CUDA0']
                        log_path = Path(str(stem) + '.log')
                        with log_path.open('w') as log:
                            result = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=False)
                        entry = {'id': stem.name, 'command': command, 'env': {k: env[k] for k in env if
                                 k.startswith(('LLAMA_LOOP_TEST_', 'GGML_CUDA_', 'CUDA_VISIBLE', 'VK_DRIVER', 'LOOP_TEST_'))},
                                 'exit': result.returncode}
                        report['runs'].append(entry)
                        if result.returncode:
                            raise RuntimeError(f'runner failed: {log_path}')
                        logits = Path(str(stem) + '.logits')
                        if not logits.stat().st_size or not np.isfinite(np.fromfile(logits, '<f4')).all():
                            raise RuntimeError('empty or non-finite logits')
                        text = log_path.read_text()
                        entry['tokens'] = re.findall(r'request \d+ tokens:([^\n]*)', text)
                        if len(entry['tokens']) != 1:
                            raise RuntimeError('missing generated token IDs')
                        suffixes = ['.logits', '.state']
                        if not args.plain:
                            entry['attention'] = attention_records(Path(str(stem) + '.attn'))
                            entry['encoded_rows'] = sum(map(int, re.findall(r'pack_valid=(\d+)', text)))
                            if entry['encoded_rows'] == 0:
                                raise RuntimeError('trace never encoded a latent row')
                            suffixes.append('.attn')
                        entry['sha256'] = {suffix: digest(Path(str(stem) + suffix)) for suffix in suffixes}
                        paths.append((stem, entry))
                        report_path.write_text(json.dumps(report, indent=2) + '\n')
                    for suffix in paths[0][1]['sha256']:
                        same_bytes(Path(str(paths[0][0]) + suffix), Path(str(paths[1][0]) + suffix))
                    if paths[0][1]['tokens'] != paths[1][1]['tokens']:
                        raise RuntimeError('generated token mismatch')
                    report['pairs'].append({'model': model_id, 'dtype': dtype, 'graphs': graphs, 'mismatches': 0})
                    print(f'PASS {model_id} {dtype} graphs={graphs}', flush=True)
        report['status'] = 'PASS'
    except Exception as error:
        report['status'] = 'FAIL'
        report['error'] = str(error)
        raise
    finally:
        report_path.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
