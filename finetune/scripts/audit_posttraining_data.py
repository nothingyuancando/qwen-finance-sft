"""Record exact and heuristic overlap separately; never call normalization proof of leakage."""
import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from export_execution_sft import verify_observable_action


def audit(directory):
    rows = {s: [json.loads(l) for l in (directory / f'{s}.jsonl').read_text().splitlines()]
            for s in ['train', 'valid']}
    def signature(row, kind):
        value = {k: v for k, v in row.items() if not k.startswith('_')}
        if kind != 'exact_row':
            value = {'messages': row['messages'][:-1], 'tools': row.get('tools')}
        text = json.dumps(value, ensure_ascii=False, sort_keys=True)
        if kind == 'digits_masked_input':
            text = re.sub(r'\d+', '<N>', text)
        return hashlib.sha256(text.encode()).hexdigest()
    overlap = {}
    for kind in ['exact_row', 'exact_input', 'digits_masked_input']:
        train = {signature(r, kind) for r in rows['train']}
        overlap[kind] = sum(signature(r, kind) in train for r in rows['valid'])
    episodes = {s: {r['_meta']['episode'] for r in rr} for s, rr in rows.items()}
    grounding_errors = []
    for split, rr in rows.items():
        for r in rr:
            try:
                verify_observable_action(r)
            except ValueError as e:
                grounding_errors.append({'split': split, 'episode': r['_meta']['episode'], 'error': str(e)})
    return {'rows': {s: len(r) for s, r in rows.items()},
            'episodes': {s: len(e) for s, e in episodes.items()},
            'episode_overlap': len(episodes['train'] & episodes['valid']), 'overlap': overlap,
            'grounding_errors': grounding_errors,
            'families': {s: dict(Counter(r['_meta']['kind'] for r in rr)) for s, rr in rows.items()},
            'sha256': {s: hashlib.sha256((directory / f'{s}.jsonl').read_bytes()).hexdigest() for s in rows},
            'limitations': ['Zero exact overlap is not proof of structural independence.',
                            'Digit masking is a similarity heuristic, not proof of leakage.',
                            'Action rows within a trajectory are correlated; report task counts separately.']}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    with args.output.open('x') as f:
        json.dump(audit(args.data), f, ensure_ascii=False, indent=2)


if __name__ == '__main__':
    main()
