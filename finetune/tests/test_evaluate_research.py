import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from evaluate_research import number, score, summary


def tool_row():
    return {
        "_meta": {"source": "toolace"},
        "messages": [
            {
                "role": "assistant",
                "tool_calls": [{"function": {"name": "lookup", "arguments": {"symbol": "ABC"}}}],
            }
        ],
    }


def test_exact_tool_arguments_and_missing_call():
    row = tool_row()
    _, good = score(
        row, '<tool_call>{"name":"lookup","arguments":{"symbol":"ABC"}}</tool_call>', 1e-4, 1e-6
    )
    assert good["correct"]
    _, wrong = score(
        row, '<tool_call>{"name":"lookup","arguments":{"symbol":"XYZ"}}</tool_call>', 1e-4, 1e-6
    )
    assert wrong["tool_names_correct"] and not wrong["correct"]
    assert not score(row, "lookup(ABC)", 1e-4, 1e-6)[1]["format_valid"]
    assert not score(row, "<tool_call>{broken}</tool_call>", 1e-4, 1e-6)[1]["correct"]


def test_numeric_units_and_no_explanatory_number_cherry_picking():
    row = {"_meta": {"source": "convfinqa"}, "messages": [{"content": "0.123"}]}
    assert score(row, "12.3%", 1e-4, 1e-6)[1]["correct"]
    assert not score(row, "12.3", 1e-4, 1e-6)[1]["correct"]
    assert not score(row, "I considered 0.123 but answer 5", 1e-4, 1e-6)[1]["format_valid"]
    assert number("1,234.5") == 1234.5
    with pytest.raises(ValueError):
        number("NaN")


def test_abstention_is_not_scored_as_semantic_success():
    row = {"_meta": {"source": "toolace"}, "messages": [{"content": "Please provide a date."}]}
    _, scores = score(row, "Something unrelated", 1e-4, 1e-6)
    assert scores["no_tool_call"] and not scores["text_exact_match"]
    assert "correct" not in scores


def test_failure_stays_in_denominator():
    result = summary(
        [
            {"category": "toolace_call", "scores": {"correct": True}},
            {"category": "toolace_call", "error": "timeout", "scores": {"correct": False}},
        ]
    )
    assert result["toolace_call"]["n"] == 2
    assert result["toolace_call"]["correct"] == 0.5
    assert result["toolace_call"]["errors"] == 1
