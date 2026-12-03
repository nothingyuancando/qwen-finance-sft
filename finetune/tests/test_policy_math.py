import json
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from grpo_math import completion_logps, group_advantages, parse_calls, token_objective
from parser_lab.algorithms import (
    advantages,
    group_kind,
    loss_denominators,
    objective,
    pass_at_k,
    retain_group,
    soft_overlong,
    token_stats,
)
from parser_lab.protocol import NonThinkingTokenizer


def test_length_penalty_and_dynamic_groups():
    assert soft_overlong(300, 384, 64) == 0
    assert soft_overlong(352, 384, 64) == -0.5
    assert soft_overlong(384, 384, 64) == -1
    assert group_kind([False, False]) == "all_wrong"
    assert group_kind([True, True]) == "all_correct"
    assert retain_group("all_correct", False)
    assert not retain_group("all_correct", True)
    assert retain_group("mixed", True)
    assert advantages([0, 0]) == [0, 0]
    assert advantages([0, 1]) == pytest.approx([-1, 1])
    assert loss_denominators([2, 6], False) == [4, 12]
    assert loss_denominators([2, 6], True) == [8, 8]


def test_pass_at_k_is_unbiased_estimator():
    assert pass_at_k(4, 1, 1) == 0.25
    assert pass_at_k(4, 1, 4) == 1
    assert pass_at_k(4, 0, 4) == 0
    with pytest.raises(ValueError):
        pass_at_k(4, 1, 8)


def test_non_thinking_template_is_forced_for_sft_and_inference():
    class Fake:
        def apply_chat_template(self, *args, **kwargs):
            return kwargs

    proxy = NonThinkingTokenizer(Fake())
    assert proxy.apply_chat_template([])["enable_thinking"] is False
    assert proxy.apply_chat_template([], enable_thinking=True)["enable_thinking"] is False


def test_clip_higher_and_token_only_gradient():
    mx = pytest.importorskip("mlx.core")
    nn = pytest.importorskip("mlx.nn")
    optim = pytest.importorskip("mlx.optimizers")
    old = mx.array([0.0])
    current = mx.array([math.log(1.25)])
    vanilla, _, _ = objective(current, old, old, 1, 0.2, 0.2, 0)
    higher, _, _ = objective(current, old, old, 1, 0.2, 0.28, 0)
    assert vanilla.item() == pytest.approx(-1.2)
    assert higher.item() == pytest.approx(-1.25)

    class Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.table = mx.zeros((5, 5))

        def __call__(self, x):
            return self.table[x]

    model = Tiny()
    reference, entropy = token_stats(model, [0, 1], [2, 3])
    mx.eval(reference, entropy)
    assert reference.shape == (2,) and all(v > 0 for v in entropy.tolist())

    def loss(m):
        selected, _ = token_stats(m, [0, 1], [2, 3])
        value, _, _ = objective(selected, reference, reference, 1, 0.2, 0.2, 0.02)
        return value.mean()

    _, grads = nn.value_and_grad(model, loss)(model)
    optim.SGD(0.1).update(model, grads)
    mx.eval(model.parameters())
    after, _ = token_stats(model, [0, 1], [2, 3])
    assert all(a > b for a, b in zip(after.tolist(), reference.tolist(), strict=True))
    assert model.table[0].tolist() == [0] * 5


def test_group_advantages_and_zero_variance():
    assert group_advantages([1, 1]) == [0, 0]
    a = group_advantages([0, 1])
    assert a == pytest.approx([-1, 1])
    with pytest.raises(ValueError):
        group_advantages([1, float("nan")])


def test_parser_does_not_repair_incomplete_or_string_arguments():
    call = {"name": "semantic_edit", "arguments": {"selector": ".x"}}
    assert parse_calls(f"<tool_call>{json.dumps(call)}</tool_call>") == [call]
    for text in [
        '{"name":"semantic_edit"}',
        '<tool_call>{"name":"x"}',
        '<tool_call>{"name":"x","arguments":"{}"}</tool_call>',
    ]:
        with pytest.raises((ValueError, TypeError)):
            parse_calls(text)


def test_mlx_objective_mask_clipping_and_real_gradient():
    mx = pytest.importorskip("mlx.core")
    nn = pytest.importorskip("mlx.nn")
    optim = pytest.importorskip("mlx.optimizers")

    class Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.table = mx.zeros((5, 5))

        def __call__(self, tokens):
            return self.table[tokens]

    model = Tiny()
    # Two prompt tokens and two assistant tokens: only two likelihood terms.
    before = completion_logps(model, [0, 1], [2, 3])
    assert before.shape == (2,)
    assert before.tolist() == pytest.approx([-1.6094379] * 2)

    def loss(m):
        current = completion_logps(m, [0, 1], [2, 3])
        return token_objective(current, before, before, 1.0, 0.2, 0.02).mean()

    _, grads = nn.value_and_grad(model, loss)(model)
    optim.SGD(0.1).update(model, grads)
    mx.eval(model.parameters())
    after = completion_logps(model, [0, 1], [2, 3])
    assert all(a > b for a, b in zip(after.tolist(), before.tolist()))
    # No gradient at the prompt-only prediction (row 0).
    assert model.table[0].tolist() == [0] * 5
    clipped = token_objective(mx.array([1.0]), mx.array([0.0]), mx.array([0.0]), 1, 0.2, 0)
    assert clipped.item() == pytest.approx(-1.2)
