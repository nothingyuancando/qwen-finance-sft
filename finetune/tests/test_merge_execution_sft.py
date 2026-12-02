import sys
from copy import deepcopy
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from merge_execution_sft import combine


def row(user="train", episode="v2x-train-example", split="train", value="blue"):
    return {"messages": [{"role": "user", "content": user},
                         {"role": "assistant", "tool_calls": [{"id": "label-0", "function": {
                             "name": "edit", "arguments": {"value": value}}}]}],
            "tools": [{"function": {"name": "edit", "parameters": {
                "type": "object", "properties": {"value": {"type": "string"}},
                "required": ["value"]}}}],
            "_meta": {"split": split, "episode": episode, "injected_fault_supervised": False}}


def test_merge_deduplicates_and_preserves_origin():
    original = row()
    extra = row(user="new", episode="v2x-train-new")
    merged, duplicates = combine([original], [deepcopy(original), extra], [], set())
    assert len(merged) == 2 and duplicates == 1
    assert merged[1]["_meta"]["merge_origin"]["dataset"] == "expansion"


@pytest.mark.parametrize("case", ["validation", "request", "holdout", "injected", "conflict"])
def test_reject_leakage_and_bad_labels(case):
    original = row()
    extras, validation, forbidden = [], [], set()
    if case == "validation":
        validation = [row(split="valid", episode="v2-valid-example")]
    elif case == "request":
        forbidden = {"train"}
    elif case == "holdout":
        original["_meta"]["episode"] = "v2-holdout-example"
    elif case == "injected":
        original["_meta"]["injected_fault_supervised"] = True
    else:
        extras = [row(value="red")]
    with pytest.raises(ValueError):
        combine([original], extras, validation, forbidden)
