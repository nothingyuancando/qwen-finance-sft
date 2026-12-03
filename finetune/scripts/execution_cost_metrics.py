"""Execution metrics including rejected calls at the engine boundary, not just tools that ran."""
import argparse
import json
import statistics
from collections import Counter
from pathlib import Path


def summarize(directory):
    summary = json.loads((directory / 'summary.json').read_text())
    rows = []
    for r in summary['results']:
        p = directory / r['id']
        events = [json.loads(l)['payload'] for l in (p / 'boundaries.jsonl').read_text().splitlines()
                  if json.loads(l)['type'] == 'engine_event']
        outcomes = [e for e in events if e['type'] in ['tool_completed', 'tool_failed']]
        seen, repeats, invalid, failures = set(), 0, 0, 0
        codes = Counter()
        for e in outcomes:
            if e['type'] != 'tool_failed':
                continue
            failures += 1
            code = (e.get('result', {}).get('error') or {}).get('code', 'UNKNOWN')
            codes[code] += 1
            invalid += code in {'INVALID_TOOL_INPUT', 'INVALID_TOOL_ARGUMENTS', 'TOOL_INPUT_VALIDATION_FAILED'}
            call = e['toolCall']
            try:
                args = json.loads(call['arguments'])
            except (ValueError, TypeError):
                args = call['arguments']
            fingerprint = json.dumps([call['name'], args, code], sort_keys=True)
            repeats += fingerprint in seen
            seen.add(fingerprint)
        result = json.loads((p / 'result.json').read_text())
        usage = result.get('usage') or {}
        duration = r.get('timing', {}).get('engine_seconds')
        if duration is None and result.get('finishedAt') is not None:
            duration = (result['finishedAt'] - result['startedAt']) / 1000
        rows.append({'id': r['id'], 'passed': r['passed'], 'attempted_calls': len(outcomes),
                     'failed_calls': failures, 'parameter_errors': invalid, 'repeat_failed_calls': repeats,
                     'error_codes': dict(codes), 'output_tokens': usage.get('outputTokens'),
                     'execution_seconds': duration})
    def aggregate(rr):
        calls = sum(r['attempted_calls'] for r in rr)
        return {'tasks': len(rr), 'attempted_calls': calls,
                'tool_execution_success_rate': 1 - sum(r['failed_calls'] for r in rr) / calls if calls else None,
                'parameter_error_rate': sum(r['parameter_errors'] for r in rr) / calls if calls else None,
                'repeat_failed_call_rate': sum(r['repeat_failed_calls'] for r in rr) / calls if calls else None,
                'mean_calls_per_task': statistics.mean(r['attempted_calls'] for r in rr) if rr else None,
                'mean_output_tokens_per_task': statistics.mean(r['output_tokens'] for r in rr) if rr and all(r['output_tokens'] is not None for r in rr) else None,
                'median_execution_seconds': statistics.median(r['execution_seconds'] for r in rr) if rr and all(r['execution_seconds'] is not None for r in rr) else None}
    return {'all_tasks': aggregate(rows), 'successful_tasks': aggregate([r for r in rows if r['passed']]),
            'task_rows': rows,
            'definition': 'Repeated failure = same tool, canonical arguments and error code repeated within one task; denominator all completed/rejected tool attempts. Duration excludes build.'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base', type=Path, required=True)
    p.add_argument('--adapter', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    result = {'base': summarize(a.base), 'adapter': summarize(a.adapter),
              'note': 'Own-success cohorts differ; do not infer causal speedup from their cost alone.'}
    with a.output.open('x') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)


if __name__ == '__main__':
    main()
