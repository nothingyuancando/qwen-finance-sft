import copy
import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from agentic_benchmark import aggregate, author_tasks, compare
from train_quantpilot_grpo import Environment


def rows(success):
    return [
        {
            "id": f"case-{i}",
            "initial_state_sha256": str(i),
            "family": "example",
            "recovery": "missing_selector" if i < 25 else None,
            "passed": i in success,
            "generatedCalls": i + 1,
            "output_tokens": 10,
            "execution_seconds": 1,
            "checks": {"financial_data_unchanged": True},
        }
        for i in range(50)
    ]


def test_task_counts_and_recovery_distribution():
    tasks = author_tasks()
    assert len(tasks) == len({t["id"] for t in tasks}) == 50
    assert len({t["user"] for t in tasks}) == 50
    assert sum(bool(t["recovery"]) for t in tasks) == 25
    assert {t["recovery"] for t in tasks} == {
        None,
        "missing_selector",
        "unknown_selector",
        "stale_digest",
    }
    for t in tasks:
        assert "expectedFiles" not in t["user"]
        assert t["split"] == "acceptance"


def test_recovery_denominator_and_no_success_are_explicit():
    metric = aggregate(rows({0, 30}))
    assert metric["task_success_rate"] == 2 / 50
    assert metric["recovery_success_rate"] == 1 / 25
    assert metric["mean_calls_success"] == 16
    assert aggregate(rows(set()))["mean_calls_success"] is None


def test_paired_costs_and_budget_mismatch(tmp_path):
    paths = []
    for name, success in [("sft", {0, 1}), ("grpo", {1, 2, 3})]:
        p = tmp_path / name
        p.mkdir()
        rr = rows(success)
        report = {
            "name": name,
            "status": "complete",
            "freeze_sha256": "same",
            "settings": {"max_calls": 16},
            "results": rr,
            "metrics": aggregate(rr),
        }
        (p / "summary.json").write_text(json.dumps(report))
        paths.append(p)
    result = compare(paths)["metrics"][1]
    assert result["fixed"] == 2 and result["regressed"] == 1
    assert result["common_success_tasks"] == 1
    assert result["mean_calls_common_success"] == 2
    changed = copy.deepcopy(report)
    changed["settings"]["max_calls"] = 20
    (paths[1] / "summary.json").write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="budgets"):
        compare(paths)


@pytest.mark.skipif(
    not os.environ.get("QUANTPILOT_TEST_ROOT"),
    reason="Opt-in real-tool integration, no models/builds",
)
def test_real_fault_prefixes_are_rejected_and_paired(tmp_path):
    manifest = tmp_path / "tasks.json"
    tasks = author_tasks()
    manifest.write_text(json.dumps(tasks))
    env = Environment(
        Path(os.environ["QUANTPILOT_TEST_ROOT"]), tmp_path / "episodes", manifest, "acceptance"
    )
    try:
        ordinary = next(t for t in tasks if not t["recovery"])
        state = env.rpc(op="reset", rollout="ordinary", task=ordinary["id"], startMode="task")
        assert [m["role"] for m in state["messages"]] == ["system", "user"]
        for fault in ["missing_selector", "unknown_selector", "stale_digest"]:
            task = next(t for t in tasks if t["recovery"] == fault)
            first = env.rpc(op="reset", rollout=fault, task=task["id"], startMode="task")
            second = env.rpc(
                op="reset", rollout=fault + "-paired", task=task["id"], startMode="task"
            )
            assert first == second
            result = json.loads(first["messages"][-1]["content"])
            assert result["ok"] is False and result["error"]["code"]
            assert "expectedFiles" not in json.dumps(first)
            actual = (tmp_path / "episodes" / fault / "workspace/app/globals.css").read_text()
            assert actual == task["files"]["app/globals.css"]
    finally:
        env.close()
