import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from grpo_math import completion_logps, group_advantages, parse_calls, token_objective
from make_grpo_tasks import make_tasks


def test_group_advantages_and_zero_variance():
    assert group_advantages([1, 1]) == [0, 0]
    a = group_advantages([0, 1])
    assert a == pytest.approx([-1, 1])
    with pytest.raises(ValueError):
        group_advantages([1, float('nan')])


def test_parser_does_not_repair_incomplete_or_string_arguments():
    call = {"name": "semantic_edit", "arguments": {"selector": ".x"}}
    assert parse_calls(f"<tool_call>{json.dumps(call)}</tool_call>") == [call]
    for text in ['{"name":"semantic_edit"}', '<tool_call>{"name":"x"}',
                 '<tool_call>{"name":"x","arguments":"{}"}</tool_call>']:
        with pytest.raises((ValueError, TypeError)):
            parse_calls(text)


def test_fresh_splits_and_gold_is_not_in_user_context():
    tasks = make_tasks()
    assert len({t['id'] for t in tasks}) == len(tasks) == 24
    assert [sum(t['split'] == s for t in tasks) for s in ['train', 'dev', 'acceptance']] == [12, 4, 8]
    # The expected final declaration is available only to the grader.
    for t in tasks:
        assert t['files'] != t['expectedFiles']
        assert t['files']['app/page.tsx'] not in t['user']


def test_mlx_objective_mask_clipping_and_real_gradient():
    mx = pytest.importorskip('mlx.core')
    nn = pytest.importorskip('mlx.nn')
    optim = pytest.importorskip('mlx.optimizers')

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
        return token_objective(current, before, before, 1.0, .2, .02).mean()

    _, grads = nn.value_and_grad(model, loss)(model)
    optim.SGD(.1).update(model, grads)
    mx.eval(model.parameters())
    after = completion_logps(model, [0, 1], [2, 3])
    assert all(a > b for a, b in zip(after.tolist(), before.tolist()))
    # No gradient at the prompt-only prediction (row 0).
    assert model.table[0].tolist() == [0] * 5
    clipped = token_objective(mx.array([1.0]), mx.array([0.0]), mx.array([0.0]), 1, .2, 0)
    assert clipped.item() == pytest.approx(-1.2)
