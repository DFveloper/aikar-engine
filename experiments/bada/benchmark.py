"""Controlled 6M QAT comparison using the existing data and training engine."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time

ROOT = Path('/mnt/openwebui/AIKAR/From-scratch')
GPU_UUIDS = ['GPU-273978e4-75bc-9522-1b04-2f7314704d05', 'GPU-3eefa6e2-21d9-ff3b-d17f-2ba8626e8c92']
MODES = {'adamw': 'adamw', 'int8': 'adamw_8bit', 'bada': 'bada'}


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--binary', type=Path, default=ROOT / 'build-bada-cuda/bin/llama-finetune-qat')
    p.add_argument('--output', type=Path, default=ROOT / 'artifacts/bada-gen57-production')
    p.add_argument('--comparison', choices=['smoke', 'equal-work', 'equal-time'], default='smoke')
    p.add_argument('--modes', nargs='+', choices=list(MODES), default=list(MODES))
    p.add_argument('--profile', action='store_true')
    p.add_argument('--profile-events', action='store_true')
    p.add_argument('--gpu', type=int, choices=[0, 1], default=0)
    p.add_argument('--parallel', type=int, default=92)
    p.add_argument('--accum', type=int, default=5)
    p.add_argument('--steps', type=int, default=20)
    p.add_argument('--seconds', type=int, default=600)
    p.add_argument('--lr', type=float, default=.001)
    p.add_argument('--memory-limit-mib', type=int, default=16000)
    args = p.parse_args()
    if os.name == 'posix':
        import resource
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    args.output.mkdir(parents=True, exist_ok=True)
    for path in [Path.cwd(), args.output]:
        if shutil.disk_usage(path).free < 3 * 1024**3:
            raise RuntimeError(f'less than 3 GiB free at {path}')
    data = ROOT / 'data/final_search_tool/train_val.jsonl'
    model = Path('/home/user/gemma4-tiny-Q4_0.gguf')
    manifest = json.loads((data.parent / 'manifest.json').read_text())
    linked = subprocess.check_output(['ldd', str(args.binary)], text=True)
    libraries = {}
    for line in linked.splitlines():
        match = re.search(r'(lib(?:ggml[^ ]*|llama[^ ]*|cudart[^ ]*)) => (/[^ ]+)', line)
        if match:
            path = Path(match[2]).resolve()
            libraries[match[1]] = dict(path=str(path), sha256=sha256(path))
    workspace = Path(__file__).resolve().parents[2]
    sources = ['ggml/src/ggml-opt.cpp', 'ggml/src/ggml-opt-lowbit.h', 'ggml/src/ggml-cuda/bada.cu', 'ggml/src/ggml-cuda/opt-step-adamw.cu', 'ggml/src/ggml.c', 'examples/qlora_training/finetune_qat.cpp']
    hardware = subprocess.check_output(['nvidia-smi', '-i', GPU_UUIDS[args.gpu], '--query-gpu=uuid,name,driver_version,power.limit,clocks.sm,temperature.gpu,memory.total', '--format=csv,noheader,nounits'], text=True).strip()
    identity = dict(libraries=libraries, ldd=linked, hardware=hardware, source_sha256={path: sha256(workspace / path) for path in sources}, binary_sha256=sha256(args.binary), model_sha256=sha256(model), data_sha256=sha256(data), manifest=manifest, configuration=vars(args) | dict(binary=str(args.binary), output=str(args.output)), gpu_uuid=GPU_UUIDS[args.gpu], checkpoint_policy='only final model and optimizer state; no intermediate checkpoints', tuning_scope='shared LR; no optimizer-specific tuning', timing_scope='engine training timer; initialization measured separately in wall_seconds')
    (args.output / 'identity.json').write_text(json.dumps(identity, indent=2) + '\n')
    results = []
    for mode in args.modes:
        name = f'{args.comparison}_{mode}_p{args.parallel}_a{args.accum}_lr{args.lr:g}'
        out = args.output / name
        if out.exists():
            raise RuntimeError(f'refusing to overwrite {out}')
        out.mkdir()
        (out / 'identity.json').write_text(json.dumps(identity, indent=2) + '\n')
        steps = 1 if args.comparison == 'smoke' else args.steps
        if args.comparison == 'equal-time':
            steps = 1000000
        train_windows = steps * args.parallel * args.accum
        cmd = [str(args.binary), '--model', str(model), '--train-file', str(data), '--val-split', str(manifest['val_split_argument']), '--eval-initial', '--eval-every', '1' if args.comparison == 'smoke' else '10', '--verbose-loss', '--quant-type', 'q4_0,f32', '--optimizer', MODES[mode], '-dev', 'CUDA0', '-c', '512', '-b', '512', '-ub', '512', '-ngl', '99', '-t', '8', '--parallel', str(args.parallel), '--grad-accum', str(args.accum), '--max-windows', str(train_windows), '--validation-windows', '108', '--lr-scheduler', 'constant', '-lr', str(args.lr), '-wd', '0.01', '--warmup-steps', '0', '--epochs', '1', '--seed', '42', '--save-every', '0', '--output', str(out / 'final.gguf')]
        if args.profile:
            cmd = ['nsys', 'profile', '--trace=cuda', '--sample=none', '--cpuctxsw=none', '--output=' + str(out / 'cuda_trace'), *cmd]
        (out / 'command.json').write_text(json.dumps(cmd, indent=2) + '\n')
        env = os.environ | dict(CUDA_VISIBLE_DEVICES=GPU_UUIDS[args.gpu], OMP_NUM_THREADS='8')
        if args.profile_events:
            env['GGML_OPT_PROFILE'] = '1'
            env['GGML_CUDA_DISABLE_GRAPHS'] = '1'
        if args.comparison == 'equal-time':
            env['QAT_TRAIN_SECONDS'] = str(args.seconds)
        start = time.monotonic()
        peak = 0
        with (out / 'train.log').open('w') as log, (out / 'telemetry.csv').open('w') as telemetry:
            telemetry.write('elapsed_s,memory_used_mib,sm_clock_mhz,temperature_c,power_w\n')
            process = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=ROOT)
            reason = None
            while process.poll() is None:
                used = subprocess.check_output(['nvidia-smi', '-i', GPU_UUIDS[args.gpu], '--query-gpu=memory.used,clocks.sm,temperature.gpu,power.draw', '--format=csv,noheader,nounits'], text=True).strip()
                telemetry.write(f'{time.monotonic() - start:.6f},' + used + '\n')
                telemetry.flush()
                peak = max(peak, int(used.split(',')[0]))
                if peak > args.memory_limit_mib or shutil.disk_usage(args.output).free < 3 * 1024**3:
                    reason = 'memory or disk limit exceeded'
                    process.terminate()
                    break
                if time.monotonic() - start > (args.seconds + 600 if args.comparison == 'equal-time' else 1800):
                    reason = 'watchdog timeout'
                    process.terminate()
                    break
                time.sleep(.25)
            rc = process.wait(timeout=60)
        text = (out / 'train.log').read_text(errors='replace')
        validation = [dict(step=int(s), nll=float(loss), accuracy_percent=float(acc)) for s, loss, acc in re.findall(r'validation: step=(\d+) epoch=\d+ loss=([\d.eE+-]+) acc=([\d.eE+-]+)%', text)]
        throughput = [dict(step=int(step), input_tokens=int(inp), supervised_tokens=int(sup), elapsed_s=float(elapsed), input_tokens_s=float(ips), supervised_tokens_s=float(sps), step_us=int(us)) for step, inp, sup, elapsed, ips, sps, us in re.findall(r'throughput: step=(\d+) input_tokens=(\d+) supervised_tokens=(\d+) elapsed_s=([\d.eE+-]+) input_tok_s=([\d.eE+-]+) supervised_tok_s=([\d.eE+-]+) step_us=(\d+)', text)]
        state_lines = [line for line in text.splitlines() if 'optimizer_state:' in line]
        row = dict(configuration=identity['configuration'], validation=validation, throughput=throughput, optimizer_state_lines=state_lines, mode=mode, comparison=args.comparison, returncode=rc, failure=reason, peak_gpu_used_mib=peak, peak_sampling_interval_seconds=.25, wall_seconds=time.monotonic() - start, memory_lines=[line for line in text.splitlines() if 'memory:' in line], final_lines=text.splitlines()[-30:])
        (out / 'result.json').write_text(json.dumps(row, indent=2) + '\n')
        results.append(row)
        (args.output / f'{args.comparison}_results.json').write_text(json.dumps(results, indent=2) + '\n')
        print(json.dumps(dict(mode=mode, comparison=args.comparison, returncode=rc, failure=reason, peak_gpu_used_mib=peak, final_validation=validation[-1] if validation else None, throughput=throughput[-1] if throughput else None)), flush=True)
        if rc != 0 or reason:
            raise RuntimeError(f'{mode} failed; inspect {out}')


if __name__ == '__main__':
    main()
