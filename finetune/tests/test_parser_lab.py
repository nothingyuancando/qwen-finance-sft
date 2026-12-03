import copy
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from parser_lab.acceptance import cases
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
from parser_lab.data import recovery_context, render_target
from parser_lab.environment import rollout
from parser_lab.protocol import NonThinkingTokenizer, messages
from parser_lab.rewards import grade, semantic_signature
from parser_lab.sft import configuration
from quantpilot_business_v2 import gold


@pytest.fixture
def row():
    contract = json.loads(
        (
            Path(__file__).parents[2] / "datasets/contracts/quantpilot-query-rewrite-v2.json"
        ).read_text()
    )["tool"]
    tool = {
        "type": "function",
        "function": {"name": contract["name"], "parameters": contract["inputSchema"]},
    }
    return {
        "messages": messages("请分析中国铝业的财务情况。", "2026-12-03T10:00:00+08:00")
        + [
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "function": {
                            "name": "emit_query_rewrite_semantics",
                            "arguments": gold(["中国铝业"], "fundamental"),
                        }
                    }
                ],
            }
        ],
        "tools": [tool],
        "_meta": {"query": "请分析中国铝业的财务情况。"},
    }


def test_semantic_reward_rejects_format_hacking(row):
    assert grade(row, render_target(row))["correct"]
    wrong = copy.deepcopy(row)
    wrong["messages"][-1]["tool_calls"][0]["function"]["arguments"]["analysisFocusId"] = "technical"
    score = grade(row, render_target(wrong))
    assert score["format_valid"] and not score["correct"]
    assert (
        score["feedback"] is None
    )  # Gold mismatch must never leak the correct focus as runtime feedback.
    wrong["messages"][-1]["tool_calls"][0]["function"]["arguments"]["targetCandidates"] = [
        "编造证券"
    ]
    score = grade(row, render_target(wrong))
    assert score["format_valid"] and not score["literal_safe"] and not score["correct"]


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


def test_candidate_diversity_handles_invalid_arguments_without_confidence_hacking():
    assert semantic_signature([]) == semantic_signature(None)
    assert semantic_signature({"confidence": 0.1}) == semantic_signature({"confidence": 0.9})
    assert semantic_signature({"targetCandidates": ["A"]}) != semantic_signature(
        {"targetCandidates": ["B"]}
    )


def test_public_modules_load_without_models():
    from parser_lab import evaluation, trainer

    assert callable(evaluation.evaluate) and callable(trainer.train)


def test_non_thinking_template_is_forced_for_sft_and_inference():
    class Fake:
        def apply_chat_template(self, *args, **kwargs):
            return kwargs

    proxy = NonThinkingTokenizer(Fake())
    assert proxy.apply_chat_template([])["enable_thinking"] is False
    assert proxy.apply_chat_template([], enable_thinking=True)["enable_thinking"] is False


def test_recovery_fault_does_not_reveal_gold(row):
    class Bridge:
        def check(self, parent, bad):
            assert "中国铝业" not in json.dumps(bad, ensure_ascii=False)
            assert bad["analysisFocusId"] != "fundamental"
            return {"ok": False, "reason": "invalid type"}

    for index in range(4):
        recovered = recovery_context(row, index, Bridge())
        assert recovered["messages"][-1] == row["messages"][-1]
        assert not recovered["_meta"]["injected_fault_supervised"]
        assert recovered["messages"][-2]["role"] == "tool"


def test_comparison_requires_matched_budget_and_reports_regressions(tmp_path):
    from parser_lab_compare import compare

    summaries = {
        "data_sha256": "same",
        "settings": {"samples": 0},
        "production_source_sha256": "same",
        "n": 2,
        "field_accuracy": {},
        "by_difficulty": {},
    }
    for key in [
        "greedy_exact",
        "format_valid",
        "literal_safe",
        "wrongly_accepted",
        "target_micro_f1",
        "focus_macro_f1",
        "greedy_truncation_rate",
        "mean_greedy_output_tokens",
        "warm_median_seconds",
        "mlx_peak_memory_bytes",
    ]:
        summaries[key] = 0.5
    paths = []
    for name, outcomes in [("base", [True, False]), ("sft", [False, True])]:
        directory = tmp_path / name
        directory.mkdir()
        (directory / "summary.json").write_text(json.dumps(summaries))
        (directory / "predictions.jsonl").write_text(
            "".join(
                json.dumps({"query": str(i), "gold": {}, "greedy": {"correct": value}}) + "\n"
                for i, value in enumerate(outcomes)
            )
        )
        paths.append(directory)
    report = compare(paths)
    assert report["metrics"][1]["fixed"] == 1
    assert report["metrics"][1]["regressed"] == 1
    summaries["settings"]["samples"] = 8
    (paths[1] / "summary.json").write_text(json.dumps(summaries))
    with pytest.raises(ValueError, match="budget differs"):
        compare(paths)


def test_counterfactual_acceptance_and_fixed_effective_batch():
    assert len(cases()) == 50
    assert len({r["query"] for r in cases()}) == 50
    for batch in [1, 2, 4]:
        cfg = configuration("model", "data", Path("out"), 8, 8, batch, 16)
        assert cfg["batch_size"] * cfg["grad_accumulation_steps"] == 4
        assert cfg["iters"] // cfg["grad_accumulation_steps"] == 16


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


def test_truncation_never_becomes_success(monkeypatch, row):
    module = pytest.importorskip("mlx_lm")
    text = render_target(row)

    class Tokenizer:
        eos_token_ids = frozenset({99})

        def apply_chat_template(self, *a, **kw):
            return [0, 1]

        def decode(self, tokens):
            return text

    class Bridge:
        def check(self, r, payload):
            return {"ok": True}

    monkeypatch.setattr(
        module,
        "stream_generate",
        lambda *a, **kw: iter([SimpleNamespace(token=3, finish_reason="length")]),
    )
    result = rollout(
        None,
        Tokenizer(),
        row,
        {"max_turns": 2, "max_seq_length": 2048, "max_new_tokens": 384},
        Bridge(),
    )
    assert result["runtime_accepted"]
    assert not result["accepted"] and not result["correct"] and result["reward"] == 0
