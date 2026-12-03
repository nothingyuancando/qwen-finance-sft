"""Small GRPO primitives, shared by the native MLX trainer and correctness tests."""

import json
import math
import re


def group_advantages(rewards):
    if len(rewards) < 2 or not all(math.isfinite(r) for r in rewards):
        raise ValueError("A GRPO group requires at least two finite rewards")
    mean = sum(rewards) / len(rewards)
    std = math.sqrt(sum((r - mean) ** 2 for r in rewards) / len(rewards))
    return [0.0] * len(rewards) if std < 1e-8 else [(r - mean) / (std + 1e-8) for r in rewards]


def parse_calls(text):
    """Only accept complete Qwen tool-call blocks; do not repair model outputs."""
    blocks = re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", text, re.DOTALL)
    if not blocks:
        raise ValueError("No complete tool call")
    calls = []
    for block in blocks:
        call = json.loads(block)
        if not isinstance(call, dict) or not isinstance(call.get("name"), str):
            raise TypeError("Invalid tool name")
        if not isinstance(call.get("arguments"), dict):
            raise TypeError("Tool arguments must be an object")
        calls.append(call)
    return calls


def completion_logps(model, prompt, completion):
    """Only assistant token log probabilities; prompts/tool observations are excluded."""
    import mlx.core as mx

    if not prompt or not completion:
        raise ValueError("Empty prompt/completion")
    tokens = mx.array([prompt + completion])
    logits = model(tokens[:, :-1])[0, len(prompt) - 1 :, :].astype(mx.float32)
    targets = mx.array(completion)[:, None]
    selected = mx.take_along_axis(logits, targets, axis=-1).squeeze(-1)
    return selected - mx.logsumexp(logits, axis=-1)


def token_objective(current, old, reference, advantage, clip, beta):
    import mlx.core as mx

    ratio = mx.exp(current - mx.stop_gradient(old))
    surrogate = mx.minimum(ratio * advantage, mx.clip(ratio, 1 - clip, 1 + clip) * advantage)
    delta = mx.stop_gradient(reference) - current
    kl = mx.exp(delta) - delta - 1
    return -surrogate + beta * kl
