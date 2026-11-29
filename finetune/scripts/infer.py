"""Load the local model and optionally an adapter; save measured inference output."""

import argparse
import json
import time
from pathlib import Path

import mlx.core as mx
from mlx_lm import generate, load
from mlx_lm.sample_utils import make_sampler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/Qwen3-4B-4bit")
    parser.add_argument("--adapter")
    parser.add_argument("--prompt", default="用一句中文说明你可以帮助用户分析数据。")
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--output", default="outputs/inference-smoke.json")
    args = parser.parse_args()
    start = time.perf_counter()
    model, tokenizer = load(args.model, adapter_path=args.adapter)
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": args.prompt}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    response = generate(
        model, tokenizer, prompt=prompt,
        max_tokens=args.max_tokens, sampler=make_sampler(temp=0), verbose=True,
    )
    result = {
        "model": args.model, "adapter": args.adapter,
        "prompt": args.prompt, "response": response,
        "elapsed_seconds_including_load": round(time.perf_counter() - start, 3),
        "peak_memory_gb": round(mx.get_peak_memory() / 1e9, 3),
    }
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
