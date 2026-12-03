"""Measured single-variable pilots, development selection, full-budget final, then sealed acceptance."""
import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import yaml


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def run(command, log=None):
    print('Running:', ' '.join(map(str, command)), flush=True)
    if log:
        with log.open('w') as stream:
            subprocess.run(list(map(str, command)), check=True, stdout=stream, stderr=subprocess.STDOUT)
    else:
        subprocess.run(list(map(str, command)), check=True)


def validation_loss(log):
    text = re.sub(r'\x1b\[[0-9;]*m', '', log.read_text())
    vals = re.findall(r'\b\d+\s+val\s+([\d.]+)', text)
    return float(vals[-1]) if vals else None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--quantpilot', type=Path, required=True)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--task-root', type=Path, required=True)
    p.add_argument('--stage', choices=['pilots', 'final', 'all'], default='pilots')
    a = p.parse_args()
    root, qp = a.root.resolve(), a.quantpilot.resolve()
    root.mkdir(parents=True, exist_ok=a.stage == 'final')
    task_root = a.task_root.resolve()
    dev = json.loads((task_root / 'valid.json').read_text())
    for t in dev:
        t['split'] = 'dev'
    (root / 'dev-eval.json').write_text(json.dumps(dev, ensure_ascii=False, indent=2) + '\n')
    acceptance = task_root / 'acceptance.json'
    frozen_sha = sha(acceptance)
    configs = [('baseline', 1e-5, 8, 64), ('lower_lr', 5e-6, 8, 64),
               ('rank16', 1e-5, 16, 64), ('longer', 1e-5, 8, 128)]
    protocol = {'pilots': configs, 'initialization': 'Fresh same quantized base, seed42; no resumed adapters.',
                'data_sha256': {s: sha(a.data / f'{s}.jsonl') for s in ['train', 'valid']},
                'acceptance_sha256': frozen_sha, 'dev_sha256': sha(root / 'dev-eval.json'),
                'selection': 'Highest dev task pass count, then fewer regressed tasks against paired base, then baseline/lower_lr/rank16/longer fixed order.',
                'final_budget': '256 microbatches = 64 optimizer updates; fresh base, selected lr/rank.',
                'limitations': 'Short pilots, one seed, authored task distribution; not a full hyperparameter search.'}
    if a.stage == 'final':
        if json.loads((root / 'protocol.json').read_text()) != json.loads(json.dumps(protocol)):
            raise ValueError('Protocol/data changed since pilots; do not continue')
        records = json.loads((root / 'pilot-results.json').read_text())
        if len(records) != len(configs):
            raise ValueError('Finish all four pilots before final selection')
    else:
        (root / 'protocol.json').write_text(json.dumps(protocol, indent=2) + '\n')
        records = []
    for name, lr, rank, iters in (configs if a.stage != 'final' else []):
        directory = root / name
        directory.mkdir()
        cfg = {'model': 'models/Qwen3-8B-4bit', 'train': True, 'fine_tune_type': 'lora',
               'data': str(a.data.resolve()), 'seed': 42, 'num_layers': 8, 'batch_size': 1,
               'grad_accumulation_steps': 4, 'iters': iters, 'learning_rate': lr,
               'max_seq_length': 3584, 'grad_checkpoint': True, 'mask_prompt': True,
               'steps_per_report': 8, 'steps_per_eval': iters, 'val_batches': -1,
               'save_every': iters, 'adapter_path': str(directory / 'adapter'),
               'lora_parameters': {'rank': rank, 'dropout': .05, 'scale': 16.0}}
        config = directory / 'config.yaml'
        config.write_text(yaml.safe_dump(cfg, sort_keys=False))
        log = directory / 'train.log'
        run([sys.executable, '-u', 'scripts/train_measured.py', '--config', config,
             '--report', directory / 'resources.json'], log)
        run([sys.executable, 'scripts/run_execution_eval.py', '--quantpilot', qp,
             '--adapter', directory / 'adapter', '--manifest', root / 'dev-eval.json',
             '--output', directory / 'dev-eval'], directory / 'eval.log')
        comparison = json.loads((directory / 'dev-eval/comparison.json').read_text())
        run([sys.executable, 'scripts/execution_cost_metrics.py', '--base', directory / 'dev-eval/base',
             '--adapter', directory / 'dev-eval/adapter', '--output', directory / 'dev-eval/cost-metrics.json'])
        record = {'name': name, 'learning_rate': lr, 'rank': rank, 'optimizer_updates': iters // 4,
                  'validation_loss': validation_loss(log), 'dev_passed': comparison['metrics']['adapter']['passed'],
                  'dev_total': comparison['metrics']['adapter']['total'], 'regressions': len(comparison['regressed_tasks']),
                  'resources': json.loads((directory / 'resources.json').read_text())}
        records.append(record)
        (root / 'pilot-results.json').write_text(json.dumps(records, indent=2) + '\n')
        print(json.dumps({k: v for k, v in record.items() if k != 'resources'}), flush=True)
    if a.stage == 'pilots':
        print('Pilots complete. Acceptance remains sealed; inspect pilot-results.json before --stage final.', flush=True)
        return
    selected = min(enumerate(records), key=lambda pair: (-pair[1]['dev_passed'], pair[1]['regressions'], pair[0]))[1]
    final = root / 'final'
    final.mkdir()
    cfg = yaml.safe_load((root / selected['name'] / 'config.yaml').read_text())
    cfg.update(iters=256, steps_per_eval=256, save_every=256, adapter_path=str(final / 'adapter'))
    (final / 'config.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))
    run([sys.executable, '-u', 'scripts/train_measured.py', '--config', final / 'config.yaml',
         '--report', final / 'resources.json'], final / 'train.log')
    # The model is pinned before seeing any acceptance model outcome.
    selection = {'selected_pilot': selected['name'], 'criterion': protocol['selection'],
                 'acceptance_sha256': frozen_sha, 'adapter_sha256': sha(final / 'adapter/adapters.safetensors'),
                 'selected_lr': selected['learning_rate'], 'selected_rank': selected['rank'],
                 'validation_loss': validation_loss(final / 'train.log')}
    (root / 'selection-frozen.json').write_text(json.dumps(selection, indent=2) + '\n')
    if sha(acceptance) != frozen_sha:
        raise ValueError('Acceptance task manifest changed; stop, do not evaluate')
    run([sys.executable, 'scripts/run_execution_eval.py', '--quantpilot', qp,
         '--adapter', final / 'adapter', '--manifest', acceptance, '--output', root / 'acceptance'], root / 'acceptance.log')
    run([sys.executable, 'scripts/execution_cost_metrics.py', '--base', root / 'acceptance/base',
         '--adapter', root / 'acceptance/adapter', '--output', root / 'acceptance/cost-metrics.json'])
    # Answer whether the already-published 16-task gain transfers, using its exact original weights.
    # Run only after selection is frozen; this result must not influence hyperparameter choice.
    run([sys.executable, 'scripts/run_execution_eval.py', '--quantpilot', qp,
         '--adapter', 'outputs/adapters/qwen3-8b-execution-v3p1-grounded256',
         '--manifest', acceptance, '--reuse-base', root / 'acceptance/base',
         '--output', root / 'previous-sft-acceptance'], root / 'previous-sft-acceptance.log')
    run([sys.executable, 'scripts/execution_cost_metrics.py', '--base', root / 'previous-sft-acceptance/base',
         '--adapter', root / 'previous-sft-acceptance/adapter', '--output', root / 'previous-sft-acceptance/cost-metrics.json'])
    for name in ['selection-frozen.json', 'pilot-results.json', 'protocol.json']:
        destination = Path('../experiments/posttraining-v4') / name
        if destination.exists():
            raise ValueError('Published result already exists')
        shutil.copyfile(root / name, destination)
    (root / 'complete.json').write_text(json.dumps({'status': 'complete'}) + '\n')
    print('Campaign complete; inspect actual results before making efficacy claims.', flush=True)


if __name__ == '__main__':
    main()
