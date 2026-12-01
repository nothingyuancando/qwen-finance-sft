import copy
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from evaluate_research import score
from prepare_quantpilot_business import seeds
from quantpilot_business_v2 import seeds as seeds_v2


def test_family_isolation_and_literal_labels():
    rows = seeds()
    assert len(rows) == 432
    assert len({r["query"] for r in rows}) == len(rows)
    groups = {}
    for row in rows:
        groups.setdefault(row["family"], set()).add(row["split"])
        assert all(t in row["query"] for t in row["gold"]["targetCandidates"])
        for key in ["answerOnlyEvidence", "broadUniverseEvidence"]:
            assert row["gold"][key] is None or row["gold"][key] in row["query"]
    assert all(len(splits) == 1 for splits in groups.values())
    for intent in {r["intent"] for r in rows}:
        assert {r["split"] for r in rows if r["intent"] == intent} == {"train", "valid", "test"}


def parser_row():
    gold = seeds()[0]["gold"]
    return {
        "_meta": {"source": "quantpilot_template_synthetic"},
        "messages": [{"tool_calls": [{"function": {"arguments": gold}}]}],
        "tools": [{"function": {"parameters": {
            "type": "object", "required": list(gold), "additionalProperties": False,
            "properties": {k: {} for k in gold},
        }}}],
    }


def response(args, name="emit_query_rewrite_semantics"):
    return '<tool_call>' + json.dumps({"name": name, "arguments": args}) + '</tool_call>'


def test_confidence_not_scored_but_hallucinated_targets_fail():
    row = parser_row()
    gold = copy.deepcopy(row["messages"][0]["tool_calls"][0]["function"]["arguments"])
    gold["confidence"] = 0.5
    assert score(row, response(gold), 0, 0)[1]["correct"]
    gold["targetCandidates"] = ["600519"]
    result = score(row, response(gold), 0, 0)[1]
    assert result["format_valid"] and not result["correct"] and not result["targets_correct"]


@pytest.mark.parametrize("failure", ["missing", "extra", "wrong_tool", "duplicate"])
def test_bad_contracts_are_not_success(failure):
    row = parser_row()
    gold = copy.deepcopy(row["messages"][0]["tool_calls"][0]["function"]["arguments"])
    if failure == "missing":
        del gold["outputIntent"]
    if failure == "extra":
        gold["invented"] = True
    text = response(gold, "other" if failure == "wrong_tool" else "emit_query_rewrite_semantics")
    if failure == "duplicate":
        text += text
    assert not score(row, text, 0, 0)[1]["format_valid"]


def test_v2_counterfactuals_and_holdout_are_separated():
    rows = seeds_v2()
    assert len(rows) == 1944
    assert len({r["query"] for r in rows}) == len(rows)
    families = {}
    for r in rows:
        families.setdefault(r["family"], set()).add(r["split"])
    assert all(len(v) == 1 for v in families.values())
    assert sum(r["split"] == "holdout" for r in rows) == 24
    assert all(r["annotation_method"] == "separately_authored_expected_fields"
               for r in rows if r["split"] == "holdout")
    train = [r for r in rows if r["split"] == "train"]
    # Every training query content has all four independently varied output suffixes.
    groups = {}
    for r in train:
        key = (r["family"], tuple(r["gold"]["targetCandidates"]),
               json.dumps(r["gold"]["timeRange"], sort_keys=True), r["gold"]["broadUniverseEvidence"])
        groups.setdefault(key, []).append(r["gold"]["outputIntent"])
        if r["intent"] != "fundamental":
            assert (r["gold"]["timeRange"] or {}).get("unit") != "reporting_period"
    assert all(sorted(v) == ["answer", "answer", "dashboard", "dashboard"] for v in groups.values())


def test_v2_scope_instrument_pairs():
    rows = [r for r in seeds_v2() if r["intent"] == "scope_contrast"]
    for r in rows:
        if r["gold"]["broadUniverse"]:
            assert r["gold"]["targetCandidates"] == []
            assert r["gold"]["analysisFocusId"] == "comparison"
        else:
            assert len(r["gold"]["targetCandidates"]) == 1
            assert r["gold"]["analysisFocusId"] == "technical"
