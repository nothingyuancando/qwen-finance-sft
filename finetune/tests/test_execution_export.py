import sys
from copy import deepcopy
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from export_execution_sft import verify_observable_action, verify_recovery_evidence, verify_target


def fixture():
    request = {"messages": [{"role": "user", "content": "change CSS"}],
               "source": "expert_label", "tools": []}
    row = {"messages": [request["messages"][0], {"role": "assistant", "tool_calls": [
        {"id": "label-0", "function": {"name": "edit", "arguments": {"color": "red"}}}]}],
        "tools": []}
    trace = [{"type": "model_request", "payload": request},
             {"type": "model_event", "payload": {"type": "tool_call_delta", "id": "real-1",
                "index": 0, "nameDelta": "edit", "argumentsDelta": '{"color":"red"}'}},
             {"type": "tool_request", "payload": {"name": "edit", "input": {"color": "red"},
                                                  "toolCallId": "real-1"}},
             {"type": "tool_result", "payload": {"toolCallId": "real-1", "result": {"ok": True}}}]
    return row, trace


def test_success_requires_matching_real_call():
    row, trace = fixture()
    assert verify_target(row, trace) == "real-1"
    trace[-1]["payload"]["toolCallId"] = "other"
    with pytest.raises(ValueError, match="No matching"):
        verify_target(row, trace)


@pytest.mark.parametrize("change", ["injection", "failed", "history", "arguments", "schema"])
def test_reject_untrustworthy_label(change):
    row, trace = deepcopy(fixture())
    if change == "injection":
        trace[0]["payload"]["source"] = "injected_fault"
    elif change == "failed":
        trace[-1]["payload"]["result"]["ok"] = False
    elif change == "history":
        row["messages"][0] = {"role": "user", "content": "different input"}
    elif change == "arguments":
        row["messages"][-1]["tool_calls"][0]["function"]["arguments"] = {"color": "blue"}
    else:
        row["tools"] = [{"type": "function"}]
    with pytest.raises(ValueError):
        verify_target(row, trace)


def test_schema_recovery_requires_observed_error_not_just_bad_argument():
    _row, trace = fixture()
    with pytest.raises(ValueError, match="observed real validation error"):
        verify_recovery_evidence("schema_repair", trace)
    trace.append({"type": "model_request", "payload": {"messages": [
        {"role": "tool", "toolCallId": "call-1", "content":
         'Validation failed for tool "semantic_edit":\n'
         '  - kind: must be equal to one of the allowed values'}]}})
    verify_recovery_evidence("schema_repair", trace)


def test_reference_only_function_name_is_not_valid_first_read_supervision():
    row = {"messages": [{"role": "user", "content": "更新页面标题"},
                        {"role": "assistant", "tool_calls": [{"function": {
                            "name": "query_text_file", "arguments": {"anchors": ["HiddenReport17"]}}}]}]}
    with pytest.raises(ValueError, match="Unobserved query anchor"):
        verify_observable_action(row)
    row["messages"][-1]["tool_calls"][0]["function"]["arguments"]["anchors"] = ["export", "const"]
    verify_observable_action(row)
    row["messages"].insert(1, {"role": "tool", "content": "export default function HiddenReport17() {}"})
    row["messages"][-1]["tool_calls"][0]["function"]["arguments"]["anchors"] = ["HiddenReport17"]
    verify_observable_action(row)
