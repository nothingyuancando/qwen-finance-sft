import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from make_posttraining_v4 import tasks
from prepare_posttraining_v4 import input_key


def test_tasks_independent_shapes_and_expected_changes():
    train, valid, acceptance = tasks('train', 24), tasks('valid', 12), tasks('acceptance', 50)
    assert len(train) == 24 and len(valid) == 12 and len(acceptance) == 50
    assert len({t['id'] for t in train + valid + acceptance}) == 86
    assert {t['family'] for t in acceptance} == {f'case_{i}' for i in range(10)}
    assert not ({t['user'] for t in train} & {t['user'] for t in acceptance})
    for t in train + valid + acceptance:
        if t['allowReadOnly']:
            assert t['files'] == t['expectedFiles'] and not t['referencePlan']
        else:
            assert t['files'] != t['expectedFiles'] and t['referencePlan']
        assert set(t['files']) == set(t['expectedFiles'])
        assert set(t['requiredReads']) <= set(t['files'])


def test_normalized_input_ignores_hash_numbers_and_target():
    def row(n, sha):
        return {'messages': [{'role': 'user', 'content': f'文件{n}: {sha}'},
                             {'role': 'assistant', 'content': f'target {n}'}], 'tools': []}
    assert input_key(row(10, 'a' * 64)) == input_key(row(20, 'b' * 64))


def test_engine_rejections_counted_in_cost_metrics(tmp_path):
    from execution_cost_metrics import summarize
    directory = tmp_path / 'case'
    directory.mkdir()
    (tmp_path / 'summary.json').write_text(json.dumps({'results': [{'id': 'case', 'passed': False}]}))
    (directory / 'result.json').write_text(json.dumps({'usage': {'outputTokens': 9}}))
    failure = {'type': 'engine_event', 'payload': {
        'type': 'tool_failed', 'toolCall': {'name': 'semantic_edit', 'arguments': '{"symbol":".x"}'},
        'result': {'error': {'code': 'INVALID_TOOL_INPUT'}}}}
    (directory / 'boundaries.jsonl').write_text(json.dumps(failure) + '\n' + json.dumps(failure) + '\n')
    r = summarize(tmp_path)['all_tasks']
    assert r['attempted_calls'] == 2
    assert r['parameter_error_rate'] == 1
    assert r['repeat_failed_call_rate'] == .5
