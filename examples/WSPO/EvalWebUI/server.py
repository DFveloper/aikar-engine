import argparse
from collections import Counter
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import subprocess
import threading
import time
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parent
EXPERIMENTS = ROOT.parents[2] / 'experiments'
KMMLU_RUN = 'kmmlu-pro-top2-fast-20261127'
AEONTHIC_RUNS = {
    f'aeonthic-vector88-{dataset}-20261127': f'{label} · 전체 · 벡터 88'
    for dataset, label in [('kmmlu', 'KMMLU Pro'), ('musr', 'MuSR (Ko)'), ('click', 'CLIcK'), ('com2', 'Com2-main'), ('hle', 'HLE Ko')]
}
RUN_NAMES = ['wspo-loop-fresh-20261205', 'musr-qlora-fresh-loop400-rebuilt88-full150', 'musr-qlora-fresh-loop400-unsteered-full150', 'musr-qlora-fresh-loop400-vector88-full150', 'musr-lumen4moe-8k400-vector88-full150', 'musr-lumen4moe-8k400-val103', 'musr-loop-adapter-3420-val103', 'musr-bias-expanded-20261127', 'musr-bias-pilot-full150-20261127', 'musr-bias-subtract-20261127', 'musr-ablation-murder-20261127', 'musr-local88-20261127', 'musr-isolated88-20261127', 'musr-refine88-20261126', 'musr-subject-mixed-scales-20261126', 'musr-focus78-20261126', 'musr-scale-sweep-20261125', 'musr-current-only-add72-20261125', 'musr-combined-comparison-20261125', 'musr-combined-best-20261125', 'musr-subject-routing-20261124', 'musr-subject-baselines-20261124', 'musr-top2-20261124', 'musr-rebuilt65-20261124', 'musr-priority-vector-20261123', 'musr-wrong150-20261123', 'musr-wrong202-20261123', 'musr-vector-final-val-20261123', 'musr-vector35-positive246-20261122', 'musr-vector-19-27-20261122', 'musr-vector-ab-20261122']
TASKS = ['murder_mysteries', 'object_placements', 'team_allocation']
CASE_KEY = re.compile(r'(?:r\d+-q|(?:kmmlu|musr|click|com2|hle)-)?\d+')


def case_task(key, sample):
    identifier = str(sample.get('id', ''))
    if (key.isdigit() or re.fullmatch(r'r\d+-q\d+', key)) and identifier.isdigit():
        return TASKS[min(2, int(identifier) // 250)]
    return sample.get('task', 'unknown')


def read_json(path, fallback=None):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return fallback


def unfiltered_correct(row):
    if row.get('quality_rejection'):
        return row.get('before_quality_review',{}).get('correct',row.get('label_correct',False)) is True
    return row.get('correct') is True


def classify(row):
    raw = row.get('raw') or {}
    error = row.get('error') or raw.get('error') or ''
    message = json.dumps(error).lower()
    if error and any(word in message for word in ['context', 'n_ctx', 'too long', 'token limit', 'exceed']):
        return 'context'
    if error:
        return 'error'
    if row.get('answer_gradable') is True:
        if row.get('reasoning_fallback'):return 'recovered-correct' if row.get('correct') else 'recovered-wrong'
        return 'correct' if row.get('correct') else 'wrong'
    if row.get('quality_rejection'):
        return 'quality-rejected'
    if row.get('quality_review_needed'):
        return 'review-correct' if row.get('correct') else 'review-wrong'
    if row.get('reasoning_fallback'):
        return 'recovered-correct' if row.get('correct') else 'recovered-wrong'
    if row.get('finish_reason') == 'length' or raw.get('stopped_limit'):
        return 'limit'
    if row.get('parse_failed'):
        return 'parse'
    return 'correct' if row.get('correct') is True else 'wrong'


class Monitor:
    def __init__(self, base=EXPERIMENTS):
        self.base = base
        self.cache = {}
        self.lock = threading.RLock()
        self.gpu_cache = (0, [])

    def runs(self):
        result = []
        for name in [*AEONTHIC_RUNS, KMMLU_RUN, *RUN_NAMES]:
            path = self.base / name
            if (path / 'manifest.json').exists():
                status = read_json(path / 'status.json', {})
                if name in AEONTHIC_RUNS:
                    result.append(dict(id=name, label=AEONTHIC_RUNS[name], status=status.get('status', 'unknown')))
                    continue
                if name == KMMLU_RUN:
                    result.append(dict(id=name, label='KMMLU Pro · 28문항 · 벡터 88 · 78 · 미적용', status=status.get('status', 'unknown')))
                    continue
                result.append(dict(id=name, label='Fresh WSPO / Loop 3 / 750 rollouts / 6 vectors' if name=='wspo-loop-fresh-20261205' else 'Gemma 4 QLoRA + fresh Loop 400 / recovered WSPO 88 / MuSR 150' if name=='musr-qlora-fresh-loop400-rebuilt88-full150' else 'Gemma 4 QLoRA + fresh Loop 400 / no WSPO / MuSR 150' if name=='musr-qlora-fresh-loop400-unsteered-full150' else 'Gemma 4 QLoRA + fresh Loop 400 / WSPO 88 / MuSR 150' if name=='musr-qlora-fresh-loop400-vector88-full150' else 'Lumen 400step + WSPO 88 / Loop 3 / MuSR 150' if name=='musr-lumen4moe-8k400-vector88-full150' else '과목별 벡터 실험 · 정오 채점' if name=='musr-subject-routing-20261124' else '기존 벡터 비교 · 정오 채점' if name=='musr-subject-baselines-20261124' else '유망 후보 19·43 · 고정 150' if name=='musr-top2-20261124' else '재생성 벡터 65 · 고정 150' if name=='musr-rebuilt65-20261124' else '새 벡터 우선 측정 · 고정 150' if name=='musr-priority-vector-20261123' else '오답 150 · 고정 샘플' if 'wrong150' in name else '오답 202 · 전체 기록' if 'wrong202' in name else 'Val 12 · 최종 벡터' if 'final-val' in name else name.replace('musr-', ''), status=status.get('status', 'unknown')))
        return result

    def run_path(self, name):
        if name not in [*AEONTHIC_RUNS, KMMLU_RUN, *RUN_NAMES] or not (self.base / name / 'manifest.json').exists():
            raise ValueError('Unknown benchmark run')
        return self.base / name

    def response(self, path):
        stamp = path.stat().st_mtime_ns
        previous = self.cache.get(str(path))
        if previous and previous[0] == stamp:
            return previous[1]
        row = read_json(path)
        if row is None:
            return None
        usage = row.get('raw', {}).get('usage', {})
        timing = row.get('raw', {}).get('timings', {})
        question = str(row.get('id', ''))
        key = path.stem.removeprefix('response-')
        item = dict(key=key, id=question, task=case_task(key, row), correct=row.get('correct') is True, unfiltered_correct=unfiltered_correct(row), answer_gradable=row.get('answer_gradable'),
                    tokens=usage.get('completion_tokens', 0), seconds=timing.get('predicted_ms', 0) / 1000,
                    prediction=row.get('prediction'), answer=row.get('answer'), finish_reason=row.get('finish_reason'), state=classify(row), reasoning_fallback=row.get('reasoning_fallback'), quality_rejection=row.get('quality_rejection'), quality_review_needed=row.get('quality_review_needed',[]), updated_at=stamp / 1e9)
        self.cache[str(path)] = (stamp, item)
        return item

    def gpu(self):
        now = time.time()
        if now - self.gpu_cache[0] < 15:
            return self.gpu_cache[1]
        result = []
        try:
            completed = subprocess.run(['nvidia-smi', '--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu', '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=3)
            if completed.returncode == 0:
                for line in completed.stdout.splitlines():
                    fields = [part.strip() for part in line.split(',')]
                    if len(fields) == 5 and 'V100' in fields[0]:
                        result.append(dict(name=fields[0], utilization=int(fields[1]), memory_used=int(fields[2]), memory_total=int(fields[3]), temperature=int(fields[4])))
        except (OSError, ValueError, subprocess.TimeoutExpired):
            pass
        self.gpu_cache = (now, result)
        return result

    def snapshot(self, name):
        with self.lock:
            path = self.run_path(name)
            manifest = read_json(path / 'manifest.json', {})
            status = read_json(path / 'status.json', {})
            reuse = read_json(path / 'reuse.json', {}).get('reused_by_vector', {})
            cases = manifest.get('cases', manifest.get('samples', []))
            aeonthic = name == KMMLU_RUN or name in AEONTHIC_RUNS
            tasks = sorted({case.get('sample', case).get('task', 'unknown') for case in cases}) if aeonthic else TASKS
            probe = None
            if aeonthic:
                attempts = read_json(path / 'speed-probe.json', [])
                probe = dict(selected=manifest.get('selected_mode'), gpu_indices=manifest.get('gpu_indices', []),
                             attempts=[{key: item[key] for key in ('mode', 'tokens_per_second', 'error', 'fallback') if key in item} for item in attempts])
            total = len(cases)
            configured = manifest.get('vectors', [])
            numbers = {item.get('number') for item in configured if item.get('number') is not None}
            numbers.update(int(folder.name.split('-')[1]) for folder in path.glob('vector-*') if folder.is_dir() and re.fullmatch(r'vector-\d+', folder.name))
            vectors = []
            for number in sorted(numbers):
                directory = path / f'vector-{number:02d}'
                rows = [row for file in directory.glob('response-*.json') if (row := self.response(file)) is not None]
                summary = read_json(directory / 'summary.json')
                count = len(rows)
                correct = sum(row['correct'] for row in rows)
                active = status.get('vector') == number and status.get('status') in ['loading', 'evaluating', 'running']
                resuming = active and manifest.get('resume_truncated', False) and (bool(summary) or status.get('phase') == 'continuation')
                if summary and not active:
                    count, correct = summary.get('completed', summary['total']), summary['correct']
                unfiltered=sum(row['unfiltered_correct'] for row in rows)
                rejected=[row for row in rows if row.get('quality_rejection')]
                vector_task=next((item.get('task') for item in configured if item['number']==number),None)
                expected=sum(case.get('sample',case).get('task')==vector_task for case in cases) if vector_task else total
                vector_total = summary.get('total', expected) if summary else expected
                metrics = []
                for task in tasks:
                    subset = [row for row in rows if row['task'] == task]
                    metrics.append(dict(task=task, completed=len(subset), correct=sum(row['correct'] for row in subset)))
                vectors.append(dict(task=vector_task,resuming=resuming,ungradable=sum(row.get('answer_gradable') is False for row in rows),number=number, completed=count, total=vector_total, correct=correct,
                    accuracy=correct / count if count else None, unfiltered_correct=unfiltered, unfiltered_accuracy=unfiltered / count if count else None, quality_rejected=len(rejected), quality_rejected_correct=sum(row['unfiltered_correct'] for row in rejected), quality_rejected_ids=[row['id'] for row in rejected], tokens=summary.get('completion_tokens', 0) if summary and not active else sum(row['tokens'] for row in rows),
                    wall_seconds=summary.get('wall_seconds') if summary else status.get('elapsed_seconds') if active else None,
                    state='running' if active else 'complete' if summary else 'partial' if rows else 'queued',
                    limited=sum(row['finish_reason'] == 'length' for row in rows), reasoning_recovered=sum(bool(row.get('reasoning_fallback')) for row in rows), reasoning_recovered_correct=sum(bool(row.get('reasoning_fallback')) and row['correct'] for row in rows), tasks=metrics, reused=reuse.get(str(number), 0)))
            current = next((item for item in vectors if item['number'] == status.get('vector')), None)
            completed = sum(item['completed'] for item in vectors)
            total_requests = sum(item['total'] for item in vectors)
            completed_vectors = [item for item in vectors if item['state'] == 'complete']
            best = min(completed_vectors, key=lambda item: (-item['accuracy'], item['tokens'])) if completed_vectors else None
            seconds_per_case = None
            if current and status.get('elapsed_seconds') and current['state'] == 'running' and not current['resuming']:
                new = current['completed'] - current['reused']
                if new >= 8:
                    seconds_per_case = status['elapsed_seconds'] / new
            if seconds_per_case is None:
                times = [item['wall_seconds'] / max(1, item['completed']-item['reused']) for item in completed_vectors if item['wall_seconds'] and item['completed'] > item['reused']]
                if times:
                    seconds_per_case = sum(times) / len(times)
            eta = (total_requests - completed) * seconds_per_case if seconds_per_case else None
            current_eta = (current['total'] - current['completed']) * seconds_per_case if current and seconds_per_case and not current['resuming'] else None
            if current and current['resuming']:eta=None
            last_update = max([item['updated_at'] for folder in path.glob('vector-*') for file in folder.glob('response-*.json') if (item := self.response(file))] + [status.get('updated_at', status.get('completed_at', 0))])
            routing_result=dict(correct=sum(item['correct'] for item in vectors),total=total_requests,tokens=sum(item['tokens'] for item in vectors),accuracy=sum(item['correct'] for item in vectors)/total_requests if total_requests else 0) if manifest.get('routing') and len(completed_vectors)==len(vectors) else None
            return dict(routing_result=routing_result, mode_probe=probe,run=name, runs=self.runs(), now=time.time(), status=status, post_eval_job=None if aeonthic or name in ['musr-focus78-20261126','musr-scale-sweep-20261125','musr-subject-mixed-scales-20261126','musr-refine88-20261126','musr-isolated88-20261127','musr-local88-20261127','musr-ablation-murder-20261127','musr-bias-subtract-20261127','musr-bias-expanded-20261127', 'musr-bias-pilot-full150-20261127'] else dict(read_json(self.base/'musr-current-only-add72-20261125/pipeline-status.json',{}),display_runs=['musr-current-only-add72-20261125']) if name=='musr-current-only-add72-20261125' else dict(read_json(self.base/'musr-subject-experiment-20261124/status.json',{}),display_runs=['musr-subject-routing-20261124','musr-subject-baselines-20261124']) if name in ['musr-subject-routing-20261124','musr-subject-baselines-20261124'] else dict(read_json(self.base/'musr-top2-rebuild-20261124/status.json',{}),display_runs=['musr-top2-20261124','musr-rebuilt65-20261124']) if name in ['musr-top2-20261124','musr-rebuilt65-20261124'] else read_json(self.base/'musr-post-eval-rebuild-20261123/status.json'), configuration={key: manifest.get(key) for key in ['grading_mode','routing','experiment','temperature', 'scale', 'seed_rule', 'sampling_seed', 'max_tokens', 'parallel', 'note', 'selection']},
                total_cases=total, total_requests=total_requests, completed=completed, vectors=vectors, current=current, best=best,
                completed_vectors=len(completed_vectors), gpu=self.gpu(), eta_seconds=eta, current_eta_seconds=current_eta,
                last_update=last_update, sample_counts=dict(Counter((case.get('sample', case)).get('task', 'unknown') for case in cases)))

    def cases(self, name, vector):
        path = self.run_path(name) / f'vector-{vector:02d}'
        if not path.exists():
            return []
        with self.lock:
            return sorted([row for file in path.glob('response-*.json') if (row := self.response(file))], key=lambda row: (int(row['id']) if row['id'].isdigit() else 0, row['key']))

    def grid(self, name):
        with self.lock:
            path = self.run_path(name)
            manifest = read_json(path / 'manifest.json', {})
            source = manifest.get('cases', manifest.get('samples', []))
            columns = []
            for case in source:
                sample = case.get('sample', case)
                key = case.get('key', str(sample.get('id', '')))
                identifier = str(sample.get('id', ''))
                columns.append(dict(key=key, id=identifier, task=case_task(key, sample), license_name=case.get('license_name')))
            numbers = [item['number'] for item in manifest.get('vectors', []) if 'number' in item]
            numbers.extend(int(folder.name.split('-')[1]) for folder in sorted(path.glob('vector-*')) if re.fullmatch(r'vector-\d+', folder.name) and int(folder.name.split('-')[1]) not in numbers)
            cards = []
            for number in numbers:
                rows = {row['key']: row for row in self.cases(name, number)}
                vector_task=next((item.get('task') for item in manifest.get('vectors',[]) if item['number']==number),None)
                for column in columns:
                    if vector_task and column['task']!=vector_task:rows[column['key']]=dict(state='not-applicable')
                cards.append(dict(number=number,task=vector_task, cells=[dict(column, **{key: value for key, value in rows.get(column['key'], {}).items() if key not in column}) for column in columns]))
            return dict(columns=columns, cards=cards)

    def detail(self, name, vector, key):
        if not CASE_KEY.fullmatch(key):
            raise ValueError('Invalid case identifier')
        path = self.run_path(name)
        row = read_json(path / f'vector-{vector:02d}' / f'response-{key}.json')
        if row is None:
            raise ValueError('Case is not available')
        manifest = read_json(path / 'manifest.json', {})
        question = next((case.get('sample', case) for case in manifest.get('cases', manifest.get('samples', [])) if case.get('key', str(case.get('sample', case).get('id'))) == key), {})
        return dict(id=row['id'], vector=vector, correct=row['correct'], unfiltered_correct=unfiltered_correct(row), answer_gradable=row.get('answer_gradable'), prediction=row.get('prediction'), answer=row.get('answer', question.get('answer')), question=question.get('question', row.get('prompt', '')), choices=question.get('choices', []), labels=question.get('labels', []), content=row.get('content', ''), reasoning=row.get('reasoning', ''), seed=row.get('seed'), temperature=row.get('temperature'), reasoning_fallback=row.get('reasoning_fallback'), original_score=row.get('original_score'), reasoning_answer_checks=row.get('reasoning_answer_checks',[]), quality_rejection=row.get('quality_rejection'), quality_exemptions=row.get('quality_exemptions', []), quality_review_needed=row.get('quality_review_needed', []))

    def logs(self, name, vector):
        path = self.run_path(name) / f'vector-{vector:02d}' / 'server.log'
        try:
            with path.open('rb') as stream:
                stream.seek(max(0, path.stat().st_size - 16000))
                return stream.read().decode('utf-8', errors='replace').splitlines()[-55:]
        except OSError:
            return []


monitor = Monitor()


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        parsed = urlparse(self.path)
        query = parse_qs(parsed.query)
        try:
            run = query.get('run', [''])[0]
            if not run and parsed.path.startswith('/api/'):
                runs = monitor.runs()
                if not runs:
                    self.json(dict(error='No benchmark runs available'), 404)
                    return
                run = next((item['id'] for item in runs if item['status'] in {'loading', 'evaluating', 'recovering', 'running'}), runs[0]['id'])
            vector = int(query.get('vector', ['27'])[0])
            if vector < 0 or vector > 9999:
                raise ValueError('Invalid vector')
            if parsed.path == '/api/overview':
                self.json(monitor.snapshot(run))
            elif parsed.path == '/api/grid':
                self.json(monitor.grid(run))
            elif parsed.path == '/api/cases':
                self.json(monitor.cases(run, vector))
            elif parsed.path == '/api/case':
                self.json(monitor.detail(run, vector, query.get('key', [''])[0]))
            elif parsed.path == '/api/logs':
                self.json(monitor.logs(run, vector))
            elif parsed.path in ['/', '/app.js', '/style.css']:
                name = 'index.html' if parsed.path == '/' else parsed.path[1:]
                data = (ROOT / 'static' / name).read_bytes()
                self.send_response(200)
                self.send_header('Content-Type', {'index.html': 'text/html; charset=utf-8', 'app.js': 'text/javascript; charset=utf-8', 'style.css': 'text/css; charset=utf-8'}[name])
                self.send_header('Content-Length', str(len(data)))
                self.send_header('Cache-Control', 'no-cache')
                self.send_header('X-Content-Type-Options', 'nosniff')
                self.end_headers()
                self.wfile.write(data)
            else:
                self.send_error(404)
        except (ValueError, TypeError):
            self.json(dict(error='Invalid benchmark, vector or case'), 400)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception:
            self.json(dict(error='Unable to read benchmark data'), 500)

    def json(self, value, code=200):
        data = json.dumps(value, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format, *args):
        if args and str(args[1] if len(args) > 1 else '') not in ['200', '304']:
            super().log_message(format, *args)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--host', default='0.0.0.0')
    parser.add_argument('--port', type=int, default=8765)
    args = parser.parse_args()
    print(f'Bench Monitor listening on http://{args.host}:{args.port}', flush=True)
    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()
