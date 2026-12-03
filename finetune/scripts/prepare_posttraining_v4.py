"""Retain old training capability, replace close validation, remove whole overlapping episodes."""
import argparse
import json
import random
import re
from pathlib import Path

from audit_posttraining_data import audit
from export_execution_sft import verify_observable_action


def input_key(row):
    text = json.dumps({'messages': row['messages'][:-1], 'tools': row['tools']},
                      sort_keys=True, ensure_ascii=False)
    text = re.sub(r'\b[0-9a-f]{64}\b', '<SHA>', text)
    return re.sub(r'\d+', '<N>', text)


def main():
    from mlx_lm.tuner.datasets import ChatDataset
    from transformers import AutoTokenizer
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--original', type=Path, required=True)
    p.add_argument('--new', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    read = lambda f: [json.loads(l) for l in f.read_text().splitlines()]
    train = read(a.original / 'train.jsonl') + read(a.new / 'train.jsonl')
    valid = read(a.new / 'valid.jsonl')
    keys = {input_key(r) for r in valid}
    blocked = {r['_meta']['episode'] for r in train if input_key(r) in keys}
    train = [r for r in train if r['_meta']['episode'] not in blocked]
    seen, kept = set(), []
    for r in train:
        verify_observable_action(r)
        key = json.dumps({k: v for k, v in r.items() if not k.startswith('_')}, sort_keys=True)
        if key not in seen:
            kept.append(r)
            seen.add(key)
    random.Random(42).shuffle(kept)
    tokenizer = AutoTokenizer.from_pretrained('models/Qwen3-8B-4bit', local_files_only=True)
    lengths = []
    for r in kept + valid:
        verify_observable_action(r)
        tokens, offset = ChatDataset([r], tokenizer, mask_prompt=True).process(r)
        if not 0 < offset < len(tokens) <= 3584:
            raise ValueError('Invalid supervision mask or long sample; no silent truncation')
        lengths.append(len(tokens))
    a.output.mkdir(parents=True, exist_ok=False)
    for split, rows in [('train', kept), ('valid', valid)]:
        (a.output / f'{split}.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))
    report = audit(a.output)
    report.update(blocked_training_episodes=sorted(blocked), max_tokens=max(lengths),
                  token_mask_verified=True, old_validation_reused=False,
                  limitation='New split has different page structures; authored same-domain templates remain correlated.')
    (a.output / 'audit.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
