import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from diagnose_parser_compatibility import diagnose
from quantpilot_business_v2 import gold, heldout, time_range
from quantpilot_business_v3 import seeds


def prediction(query, expected, actual):
    return {"meta": {"query": query}, "scores": {"correct": False, "format_valid": True},
            "expected": {"tool_calls": [{"function": {"arguments": expected}}]},
            "response": '<tool_call>' + json.dumps({"name": "emit_query_rewrite_semantics", "arguments": actual}) + '</tool_call>'}


def test_punctuation_is_diagnostic_only_and_input_is_unchanged():
    expected = gold(["招商银行"], "fundamental", answer="不做可视化")
    actual = dict(expected, answerOnlyEvidence="不做可视化。")
    row = prediction("招商银行盈利怎么样？不做可视化。", expected, actual)
    before = copy.deepcopy(row)
    result = diagnose(row, {})
    assert result["compatible_correct"] and not result["strict_correct"]
    assert row == before


def test_dates_scope_errors_and_index_etf_are_not_relaxed():
    t = time_range("2024-02-01到2024-06-30", "date_range", start="2024-02-01", end="2024-06-30")
    expected = gold(["沪深300"], "technical", t)
    actual = copy.deepcopy(expected)
    actual["timeRange"]["startDate"] = None
    query = "沪深300在2024-02-01到2024-06-30的K线。"
    assert not diagnose(prediction(query, expected, actual), {})["compatible_correct"]
    aliases = {"沪深300": "index:000300", "沪深300ETF": "etf:510300"}
    assert not diagnose(prediction("沪深300与沪深300ETF", gold(["沪深300"], "technical"),
                                  gold(["沪深300ETF"], "technical")), aliases)["compatible_correct"]
    assert not diagnose(prediction("沪深300成分股选前五比较", gold([], "comparison", scope="沪深300成分股"),
                                  gold(["沪深300"], "comparison", scope="沪深300成分股")), aliases)["compatible_correct"]


def test_alias_fixture_and_literal_evidence_requirements():
    aliases = {"中证500": "index:000905", "中证500指数": "index:000905"}
    row = prediction("中证500指数的技术走势", gold(["中证500"], "technical"), gold(["中证500指数"], "technical"))
    assert diagnose(row, aliases)["compatible_correct"]
    row["scores"]["format_valid"] = False
    assert not diagnose(row, aliases)["compatible_correct"]


def test_v3_regression_and_fresh_holdout_do_not_leak():
    rows = seeds()
    queries = [r["query"] for r in rows]
    assert len(set(queries)) == len(queries)
    groups = {}
    for row in rows:
        groups.setdefault(row["family"], set()).add(row["split"])
        g = row["gold"]
        if g["timeRange"]:
            assert g["timeRange"]["evidence"] in row["query"]
            if g["timeRange"]["unit"] == "date_range":
                assert g["timeRange"]["startDate"] <= g["timeRange"]["endDate"]
    assert all(len(v) == 1 for v in groups.values())
    previous = {r["query"] for r in heldout()}
    assert {r["query"] for r in rows if r["split"] == "regression"} == previous
    assert not previous & {r["query"] for r in rows if r["split"] in {"train", "holdout"}}
    assert sum(r["split"] == "train" for r in rows) == 1712
    assert sum(r["split"] == "holdout" for r in rows) == 24
