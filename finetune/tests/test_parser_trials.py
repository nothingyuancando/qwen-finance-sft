import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from compare_parser_trials import analyze
from quantpilot_business_v2 import gold
from run_parser_trial import TRIALS


def make_run(path, correct, model="8b"):
    path.mkdir()
    summary = {"test_sha256": "same-data", "selected_sha256": "same-selection",
               "model": model, "settings": {"temperature": 0}, "smoke_subset": False,
               "adapter": str(path), "adapter_sha256": "weights"}
    (path / "summary.json").write_text(json.dumps(summary))
    args = gold(["招商银行"], "fundamental")
    row = {"meta": {"query": "招商银行盈利", "query_sha256": "query", "family": "validation-family", "intent": "fundamental"},
           "scores": {"correct": correct, "format_valid": True},
           "expected": {"tool_calls": [{"function": {"arguments": args}}]},
           "response": '<tool_call>' + json.dumps({"name": "emit_query_rewrite_semantics", "arguments": args}) + '</tool_call>'}
    (path / "predictions.jsonl").write_text(json.dumps(row) + "\n")


def test_paired_report_counts_regression_and_checks_conditions(tmp_path):
    b, a = tmp_path / "before", tmp_path / "after"
    make_run(b, True)
    make_run(a, False)
    train = tmp_path / "train.jsonl"
    train.write_text(json.dumps({"_meta": {"query_sha256": "other", "family": "train-family"}}) + "\n")
    result = analyze(b, a, {}, train)
    assert result["strict_transitions"] == {"1->0": 1}
    assert result["groups"]["overall"]["metrics"]["correct"]["delta_pp"] == -100
    assert result["exact_training_overlap"] == {"exact_query": 0, "family": 0}
    s = json.loads((a / "summary.json").read_text())
    s["model"] = "different"
    (a / "summary.json").write_text(json.dumps(s))
    with pytest.raises(ValueError, match="model"):
        analyze(b, a, {}, train)


def test_trial_budget_counts_microbatches():
    assert TRIALS == {"a": 64, "b": 256}
    assert TRIALS["a"] // 4 == 16
    assert TRIALS["b"] // 4 == 64
