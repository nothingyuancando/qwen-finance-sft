"""Formal finance contracts: source partition, independent math, reward and anti-bypass."""

import copy
import json
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from finance_formal import pair, reference_episode
from finance_formal_data import FINANCIAL, MARKET, audit, capture_specs, catalog
from finance_formal_env import Environment, asset_metrics, reference_metrics, source_view


def fixtures():
    out = {}
    for s in capture_specs("2026-12-02"):
        p = {
            "symbol": s["symbol"],
            "currency": "CNY",
            "source": "synthetic-unit-test",
            "data_quality": {"status": "ok", "warnings": []},
        }
        if s["kind"] == "financial":
            p["reports"] = [
                {
                    "report_date": d,
                    "revenue": 100,
                    "parent_net_profit": 15,
                    "gross_margin": 30,
                    "weighted_roe": 12,
                    "revenue_yoy": 5,
                    "net_profit_yoy": 6,
                }
                for d in ["2026-09-30", "2026-06-30", "2026-03-31"]
            ]
        else:
            cutoff = datetime.strptime(s["query"]["end"], "%Y%m%d")
            p.update(
                period="daily",
                adjustment="none",
                as_of="2026-12-02",
                bars=[
                    {"date": (cutoff - timedelta(days=10 - i)).date().isoformat(), "close": v}
                    for i, v in enumerate([10, 12, 9, 11, 15, 12])
                ],
            )
        out[s["id"]] = {**s, "payload": p, "captured_at": "2026-12-03T10:00:00+08:00"}
    return out


def test_catalog_counts_disjoint_and_real_combinations():
    ss = fixtures()
    tasks = catalog(ss)
    a = audit(tasks, ss)
    assert a["task_counts"] == {"train": 150, "dev": 40, "acceptance": 100}
    assert a["recovery_tasks"]["acceptance"] == 25
    assert len(ss) == 128 and a["security_overlap"] == 0
    assert {t["recovery"] for t in tasks["train"]} == {None, "bad_api_schema", "unknown_source"}
    assert len({json.dumps(t["contract"], sort_keys=True) for t in tasks["acceptance"]}) == 100
    assert catalog(ss) == tasks
    bad = copy.deepcopy(tasks)
    bad["dev"][0]["contract"]["symbols"][0] = "600519"
    with pytest.raises(ValueError, match="leakage"):
        audit(bad, ss)


def test_independent_formulas_nulls_and_projection():
    ss = fixtures()
    f = ss["600519-financial"]["payload"]
    m = ss["600519-market-0"]["payload"]
    for fk in FINANCIAL:
        for mk in MARKET:
            actual = asset_metrics(f, m, "2026-09-30", fk, mk)
            x, y = reference_metrics(f, m, "2026-09-30", fk, mk)
            assert abs(actual["financial"]["value"] - x) < 0.000051
            assert abs(actual["market"]["value"] - y) < 0.000051
    f["reports"][0]["revenue"] = 0
    assert (
        asset_metrics(f, m, "2026-09-30", "net_margin", "last_close")["financial"]["value"] is None
    )
    assert reference_metrics(f, m, "2026-09-30", "net_margin", "last_close")[0] is None
    snapshot = ss["600519-market-0"]
    snapshot["payload"]["data_quality"]["warnings"] = ["limited coverage"]
    a = source_view(snapshot, {"observedAt": "first", "responseSha256": "same"})
    b = source_view(snapshot, {"observedAt": "second", "responseSha256": "same"})
    assert a == b and a["quality"]["$.data_quality"]["warnings"] == ["limited coverage"]


def test_pair_cost_uses_common_success_not_changed_task_mix():
    def report(flags, calls):
        return {
            "results": [
                {"id": str(i), "passed": p, "generatedCalls": c}
                for i, (p, c) in enumerate(zip(flags, calls, strict=True))
            ],
            "metrics": {
                "task_success_rate": sum(flags) / len(flags),
                "recovery_success_rate": sum(flags) / len(flags),
            },
        }

    before = report([True, False], [10, 30])
    after = report([True, True], [10, 10])
    p = pair(before, after)
    assert p["fixed"] == 1 and p["regressed"] == 0 and p["task_success_delta_pp"] == 50
    assert p["common_success_call_reduction_pct"] == 0


@pytest.mark.skipif(
    not os.environ.get("QUANTPILOT_TEST_ROOT"),
    reason="Production tool validator opt-in; no model or network",
)
def test_real_validator_reference_and_reward_bypasses(tmp_path):
    ss = fixtures()
    tasks = catalog(ss)["train"][:2]
    manifest = tmp_path / "tasks.json"
    manifest.write_text(json.dumps(tasks))
    snapshot = tmp_path / "snapshots.json"
    snapshot.write_text(json.dumps(ss))
    env = Environment(
        os.environ["QUANTPILOT_TEST_ROOT"],
        tmp_path / "episodes",
        manifest,
        snapshot,
        next_build=bool(os.environ.get("QUANTPILOT_TEST_NEXT")),
    )
    try:
        rows, score = reference_episode(env, tasks[0], "expert")
        assert len(rows) == 10 and score["passed"] and score["generatedCalls"] == 10
        assert score["modelErrors"] == 0 and score["reward"] == 1
        cached_rows, cached_score = reference_episode(env, tasks[0], "cached")
        assert len(cached_rows) == 10 and cached_score["passed"]
        if os.environ.get("QUANTPILOT_TEST_NEXT"):
            assert len(list(env.cache.glob("*.json"))) == 1
        first = env.rpc(op="reset", rollout="a", task=tasks[1]["id"])
        second = env.rpc(op="reset", rollout="b", task=tasks[1]["id"])
        assert first == second and "analysis-" not in json.dumps(first)
        result = env.rpc(
            op="step",
            rollout="a",
            call={
                "name": "submit_result",
                "arguments": {
                    "summary": "skip",
                    "artifacts": ["report.html", "app/page.tsx", "app/globals.css"],
                },
            },
        )
        assert not result["terminal"] and not result["result"]["ok"]
        score = env.rpc(op="score", rollout="a")
        assert not score["passed"] and score["reward"] == 0 and score["modelErrors"] == 1
        assert score["recoveryError"] is None
        env.rpc(op="reset", rollout="budget", task=tasks[1]["id"])
        for _ in range(4):
            assert not env.rpc(
                op="step", rollout="budget", call={"name": "validate_report", "arguments": {}}
            )["result"]["ok"]
        exhausted = env.rpc(
            op="step", rollout="budget", call={"name": "validate_report", "arguments": {}}
        )
        assert "exhausted" in exhausted["result"]["error"]["message"]
        env.states["expert"]["candidate"]["comparison"]["ranking"] = ["invented"]
        assert not env.checks(env.states["expert"])["comparison_correct"]
        s = env.states["expert"]
        s["scored"] = False
        source = next(iter(s["source_files"]))
        (s["folder"] / f"{source}.json").write_text("{}")
        corrupted = env.rpc(op="score", rollout="expert")
        assert corrupted["reward"] == -1 and not corrupted["passed"]
    finally:
        env.close()
