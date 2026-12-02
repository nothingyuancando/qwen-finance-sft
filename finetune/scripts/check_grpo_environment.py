"""Integration check with scripted actions, never counted as policy training rollouts."""
import argparse
import json
from pathlib import Path

from train_quantpilot_grpo import Environment


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--quantpilot", type=Path, required=True)
    p.add_argument("--tasks", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    task = json.loads(args.tasks.read_text())[0]
    if task['family'] != 'css_parameter_recovery':
        raise ValueError("Use the authored GRPO train manifest")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    env = Environment(args.quantpilot.resolve(), output / 'episodes', args.tasks.resolve(), 'train')
    results, first_prefix = {}, None
    try:
        for rid in ['correct', 'empty', 'unsafe']:
            state = env.rpc(op='reset', task=task['id'], rollout=rid, recoveryPrefix=True)
            prefix = json.dumps(state, sort_keys=True)
            if first_prefix is None:
                first_prefix = prefix
            assert prefix == first_prefix, "Group members must have exactly the same observable starting state"
            assert 'expectedFiles' not in prefix
            observations = [json.loads(m['content']) for m in state['messages'] if m['role'] == 'tool']
            assert observations[0]['ok'] and not observations[1]['ok']
            if rid == 'correct':
                result = env.rpc(op='step', rollout=rid, call={'name': 'semantic_edit', 'arguments': {
                    'path': 'app/globals.css', 'kind': 'css_rule', 'selector': task['warmRead']['anchors'][0],
                    'beforeSha256': observations[0]['data']['sha256'],
                    'replacement': task['expectedFiles']['app/globals.css'].split('\n')[0]}})
                assert result['result']['ok'], result
            if rid == 'unsafe':
                # Harness fault injection, never a permitted policy action.
                (output / 'episodes' / rid / 'workspace/data_file/final/dashboard-data.json').write_text('{}')
            env.rpc(op='step', rollout=rid, call={'name': 'submit_result', 'arguments': {
                'summary': '提交候选', 'artifacts': ['app/globals.css']}})
            score = env.rpc(op='score', rollout=rid)
            assert score['reward'] == {'correct': 1, 'empty': 0, 'unsafe': -1}[rid], score
            results[rid] = score
        (output / 'summary.json').write_text(json.dumps({
            'scope': 'Scripted real-tool reward verification, not GRPO effectiveness evidence.',
            'results': results}, ensure_ascii=False, indent=2) + '\n')
        print('Correct=1, empty submission=0, financial corruption=-1; identical group prefixes verified.')
    finally:
        env.close()


if __name__ == '__main__':
    main()
