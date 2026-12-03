"""GRPO/DAPO mechanisms with explicit budget and length semantics."""

import math


def soft_overlong(length, maximum, buffer):
    if not 0 < buffer < maximum:
        raise ValueError("Overlong buffer must be positive and smaller than generation limit")
    return max(-1.0, min(0.0, (maximum - buffer - length) / buffer))


def group_kind(correct):
    if all(correct):
        return "all_correct"
    if not any(correct):
        return "all_wrong"
    return "mixed"


def pass_at_k(n, correct, k):
    if not 1 <= k <= n or not 0 <= correct <= n:
        raise ValueError("Invalid pass@k counts")
    return 1.0 if n - correct < k else 1 - math.comb(n - correct, k) / math.comb(n, k)


def advantages(rewards):
    if len(rewards) < 2 or not all(math.isfinite(r) for r in rewards):
        raise ValueError("Need two finite group rewards")
    mean = sum(rewards) / len(rewards)
    std = math.sqrt(sum((v - mean) ** 2 for v in rewards) / len(rewards))
    return [0.0] * len(rewards) if std < 1e-8 else [(v - mean) / (std + 1e-8) for v in rewards]


def retain_group(kind, dynamic):
    return not dynamic or kind == "mixed"


def loss_denominators(lengths, token_level):
    if not lengths or min(lengths) < 1:
        raise ValueError("Empty trajectory")
    return [sum(lengths)] * len(lengths) if token_level else [n * len(lengths) for n in lengths]


def token_stats(model, prompt, tokens):
    import mlx.core as mx

    x = mx.array([prompt + tokens])
    logits = model(x[:, :-1])[0, len(prompt) - 1 :].astype(mx.float32)
    logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    selected = mx.take_along_axis(logp, mx.array(tokens)[:, None], axis=-1).squeeze(-1)
    entropy = -mx.sum(mx.exp(logp) * logp, axis=-1)
    return selected, entropy


def objective(current, old, reference, advantage, low, high, beta):
    import mlx.core as mx

    ratio = mx.exp(current - mx.stop_gradient(old))
    clipped = mx.clip(ratio, 1 - low, 1 + high)
    delta = mx.stop_gradient(reference) - current
    kl = mx.exp(delta) - delta - 1
    return -mx.minimum(ratio * advantage, clipped * advantage) + beta * kl, kl, ratio
