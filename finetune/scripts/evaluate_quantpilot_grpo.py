"""Paired greedy SFT/GRPO evaluation on fresh local recovery dev tasks, not full-agent acceptance."""
import argparse
import json
import time
from pathlib import Path

from grpo_math import parse_calls
from train_quantpilot_grpo import Environment, sha


def main():
    import mlx.core as mx
    from mlx_lm import load, stream_generate
    from mlx_lm.sample_utils import make_sampler
    from mlx_lm.tuner.utils import load_adapters

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', default='models/Qwen3-8B-4bit')
    p.add_argument('--sft', type=Path, required=True)
    p.add_argument('--grpo', type=Path, required=True)
    p.add_argument('--quantpilot', type=Path, required=True)
    p.add_argument('--tasks', type=Path, default=Path('data/processed/quantpilot-grpo-v1/dev.json'))
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    tasks = json.loads(args.tasks.read_text())
    if not tasks or any(t['split'] != 'dev' or not t['id'].startswith('grpo-dev-') for t in tasks):
        raise ValueError('This development evaluator accepts only the new GRPO dev split')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    environment = Environment(args.quantpilot.resolve(), output / 'episodes', args.tasks.resolve(), 'dev')
    started = time.monotonic()
    results, initial_states = {}, {}
    try:
        model, tokenizer = load(args.model)
        model.freeze()
        load_adapters(model, str(args.sft.resolve()))
        sft_config = json.loads((args.sft / 'adapter_config.json').read_text())
        grpo_config = json.loads((args.grpo / 'adapter_config.json').read_text())
        for field in ['num_layers', 'lora_parameters', 'fine_tune_type']:
            if sft_config[field] != grpo_config[field]:
                raise ValueError(f'Adapter architecture mismatch: {field}')
        for mode, checkpoint in [('sft', args.sft), ('grpo', args.grpo)]:
            # LoRA structure is installed once; replace weights without wrapping layers again.
            model.load_weights(str(checkpoint.resolve() / 'adapters.safetensors'), strict=False)
            model.eval()
            rows = []
            for task in tasks:
                rid = f'{mode}-{task["id"]}'
                state = environment.rpc(op='reset', rollout=rid, task=task['id'], recoveryPrefix=True)
                identity = json.dumps(state, sort_keys=True)
                if mode == 'sft':
                    initial_states[task['id']] = identity
                elif initial_states[task['id']] != identity:
                    raise ValueError('Paired initial states differ')
                traces, stop, terminal = [], 'turn_limit', False
                for _ in range(4):
                    prompt = tokenizer.apply_chat_template(state['messages'], tools=state['tools'],
                        tokenize=True, add_generation_prompt=True, enable_thinking=False)
                    if len(prompt) + 256 > 4096:
                        stop = 'context_limit'
                        break
                    tokens = []
                    for response in stream_generate(model, tokenizer, prompt=prompt, max_tokens=256,
                                                    sampler=make_sampler(temp=0)):
                        tokens.append(response.token)
                    text = tokenizer.decode(tokens)
                    traces.append({'text': text, 'finish_reason': response.finish_reason})
                    if response.finish_reason != 'stop':
                        stop = 'token_limit'
                        break
                    try:
                        calls = parse_calls(text)
                    except (ValueError, TypeError):
                        stop = 'invalid_tool_output'
                        break
                    for call in calls:
                        result = environment.rpc(op='step', rollout=rid, call=call)
                        state['messages'] = result['messages']
                        terminal = result['terminal']
                        if terminal:
                            break
                    if terminal:
                        stop = 'submitted'
                        break
                score = environment.rpc(op='score', rollout=rid)
                row = {'id': task['id'], 'family': task['family'], 'stop': stop, **score}
                rows.append(row)
                (output / 'episodes' / rid / 'policy-output.json').write_text(json.dumps(traces, ensure_ascii=False) + '\n')
                print(json.dumps({'mode': mode, 'id': task['id'], 'passed': score['passed'], 'reward': score['reward']}, ensure_ascii=False), flush=True)
                mx.clear_cache()
            results[mode] = rows
        passed = {mode: sum(row['passed'] for row in rows) for mode, rows in results.items()}
        report = {'scope': '4 fresh synthetic recovery dev tasks; partial episodes and greedy decoding. Not original 12/16 full-agent evaluation or independent acceptance.',
                  'total': len(tasks), 'passed': passed, 'results': results,
                  'sft_sha256': sha(args.sft / 'adapters.safetensors'),
                  'grpo_sha256': sha(args.grpo / 'adapters.safetensors'),
                  'task_sha256': sha(args.tasks), 'wall_seconds': time.monotonic() - started}
        (output / 'comparison.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
        print(json.dumps({'passed': passed, 'scope': report['scope']}), flush=True)
    except BaseException as error:
        (output / 'run-error.json').write_text(json.dumps({'status': 'invalid_or_incomplete', 'error': str(error)}) + '\n')
        raise
    finally:
        environment.close()


if __name__ == '__main__':
    main()
