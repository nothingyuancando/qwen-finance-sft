import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from finance_quick import make_tasks
from finance_quick_env import METRICS, FinanceEnvironment, metric_value, reference_value


def snapshots():
    result = {}
    for symbol in ["600519", "000001", "600036", "000333", "601318", "600900"]:
        result[symbol] = {
            "symbol": symbol,
            "start": "2026-11-01",
            "end": "2026-11-27",
            "payload": {
                "symbol": symbol,
                "period": "daily",
                "adjustment": "none",
                "source": "synthetic-unit-test",
                "currency": "CNY",
                "as_of": "2026-11-27",
                "data_quality": {"status": "ok", "warnings": []},
                "bars": [
                    {"date": f"2026-11-{20 + i:02d}", "close": v}
                    for i, v in enumerate([10, 12, 9, 11, 15, 12])
                ],
            },
        }
    return result


def test_metric_formulas_and_split_scope():
    ss = snapshots()
    for metric in METRICS:
        assert (
            abs(
                metric_value(ss["600519"]["payload"], metric)
                - reference_value(ss["600519"]["payload"], metric)
            )
            < 0.000051
        )
    assert metric_value(ss["600519"]["payload"], "max_drawdown_pct") == 25
    tasks = make_tasks(ss)
    assert {k: len(v) for k, v in tasks.items()} == {
        "train": 16,
        "valid": 4,
        "dev": 8,
        "acceptance": 12,
    }
    assert not ({t["symbol"] for t in tasks["train"]} & {t["symbol"] for t in tasks["acceptance"]})
    assert sum(t["recovery"] for t in tasks["acceptance"]) == 6
    with pytest.raises(ValueError):
        make_tasks({})


@pytest.mark.skipif(
    not os.environ.get("QUANTPILOT_TEST_ROOT"),
    reason="Opt-in production API validator, synthetic data, no model/network",
)
def test_real_validator_reference_and_repair(tmp_path):
    ss = snapshots()
    tasks = make_tasks(ss)["train"]
    manifest = tmp_path / "tasks.json"
    manifest.write_text(json.dumps(tasks))
    data = tmp_path / "snapshots.json"
    data.write_text(json.dumps(ss))
    env = FinanceEnvironment(
        os.environ["QUANTPILOT_TEST_ROOT"], tmp_path / "episodes", manifest, data
    )
    task = tasks[1]
    try:
        state = env.rpc(op="reset", rollout="good", task=task["id"])
        failed = json.loads(state["messages"][-1]["content"])
        assert not failed["ok"] and "expectedFiles" not in json.dumps(state)
        paired = env.rpc(op="reset", rollout="paired", task=task["id"])
        assert state == paired

        def step(name, arguments):
            return env.rpc(op="step", rollout="good", call={"name": name, "arguments": arguments})

        invalid = step("calculate_metric", {"source_id": "guessed", "metric": task["metric"]})
        assert not invalid["result"]["ok"]
        queried = step(
            "quant_api_get",
            {"path": f"/api/v1/quotes/history/{task['symbol']}", "query": {"limit": 6}},
        )
        assert queried["result"]["ok"], queried
        source = queried["result"]["data"]["source_id"]
        calc = step("calculate_metric", {"source_id": source, "metric": task["metric"]})
        rid = calc["result"]["data"]["result_id"]
        step("render_report", {"result_id": rid, "layout": "table"})
        rejected = step("submit_result", {"summary": "submit", "artifacts": ["report.html"]})
        assert not rejected["result"]["ok"] and not rejected["terminal"]
        step("render_report", {"result_id": rid, "layout": task["layout"]})
        assert step("submit_result", {"summary": "submit", "artifacts": ["report.html"]})[
            "terminal"
        ]
        score = env.rpc(op="score", rollout="good")
        assert score["passed"] and score["reward"] == pytest.approx(0.96)
        assert score["toolErrors"] == 2
        assert (tmp_path / "episodes/good/report.html").exists()
        with pytest.raises(ValueError):
            env.rpc(op="score", rollout="good")
    finally:
        env.close()


@pytest.mark.skipif(
    not os.environ.get("QUANTPILOT_TEST_ROOT"), reason="Opt-in reference export, no model/network"
)
def test_reference_export_and_frozen_source_integrity(tmp_path):
    from finance_quick import export_reference

    ss = snapshots()
    tasks = make_tasks(ss)
    data = tmp_path / "data"
    data.mkdir()
    for split in ["train", "valid"]:
        (data / f"{split}.json").write_text(json.dumps(tasks[split]))
    snap = data / "snapshots.json"
    snap.write_text(json.dumps(ss))
    export_reference(Path(os.environ["QUANTPILOT_TEST_ROOT"]), data, snap)
    for split, count in [("train", 64), ("valid", 16)]:
        rows = [json.loads(s) for s in (data / "sft" / f"{split}.jsonl").read_text().splitlines()]
        assert len(rows) == count and all(r["_meta"]["verified"] for r in rows)
        assert all(r["messages"][-1]["role"] == "assistant" for r in rows)


@pytest.mark.skipif(
    not os.environ.get("QUANTPILOT_TEST_ROOT"),
    reason="Opt-in config preparation with synthetic fixtures, no model/network",
)
def test_prepare_creates_only_17b_configs_and_detects_edits(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import finance_quick as quick
    import yaml

    monkeypatch.setattr(quick, "collect", lambda qp, data, end: snapshots())
    monkeypatch.setattr(quick, "check_market_service", lambda: None)
    run = tmp_path / "run"
    quick.prepare(
        SimpleNamespace(
            run=run,
            quantpilot=Path(os.environ["QUANTPILOT_TEST_ROOT"]),
            end="2026-11-27",
            updates=16,
            groups=2,
        )
    )
    plan = quick.plan_for(run)
    assert plan["sft_rows"] == {"train": 64, "valid": 16}
    for cfg_path in run.glob("*.yaml"):
        cfg = yaml.safe_load(cfg_path.read_text())
        assert Path(cfg["model"]).name == "Qwen3-1.7B-4bit"
    cfg = yaml.safe_load((run / "grpo.yaml").read_text())
    assert cfg["max_attempts"] * cfg["group_size"] == 8
    assert yaml.safe_load((run / "continued.yaml").read_text())["iters"] == 8
    (run / "sft.yaml").write_text("changed: true\n")
    with pytest.raises(ValueError, match="configs changed"):
        quick.plan_for(run)


def test_sft_throughput_uses_total_tokens_over_total_training_time():
    from finance_quick import supervised_throughput

    summary = {
        "reports": {
            "train": [
                {"trained_tokens": 100, "tokens_per_second": 10},
                {"trained_tokens": 200, "tokens_per_second": 20},
            ]
        }
    }
    assert supervised_throughput(summary) == pytest.approx(200 / 15)
    assert supervised_throughput({"reports": {"train": []}}) is None


def test_missing_market_service_does_not_create_experiment_directory(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import finance_quick as quick
    import httpx

    def unavailable(url, **kwargs):
        assert url == "http://127.0.0.1:8000/health"
        assert kwargs["trust_env"] is False
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(quick.httpx, "get", unavailable)
    run = tmp_path / "not-created"
    with pytest.raises(quick.MarketServiceUnavailable, match="npm run dev:market"):
        quick.prepare(SimpleNamespace(run=run, quantpilot=tmp_path))
    assert not run.exists()


def test_preflight_checks_service_identity(monkeypatch):
    import finance_quick as quick
    import httpx

    def response(body):
        return httpx.Response(
            200, json=body, request=httpx.Request("GET", "http://127.0.0.1:8000/health")
        )

    monkeypatch.setattr(
        quick.httpx, "get", lambda *a, **k: response({"status": "ok", "service": "another-service"})
    )
    with pytest.raises(quick.MarketServiceUnavailable):
        quick.check_market_service()
    monkeypatch.setattr(
        quick.httpx,
        "get",
        lambda *a, **k: response({"status": "ok", "service": "quantpilot-market-data"}),
    )
    quick.check_market_service()


def test_close_projection_keeps_all_prices_and_quality_but_not_verbose_metadata():
    from finance_quick_env import close_observation

    ss = snapshots()["600519"]
    ss["payload"]["metadata"] = {
        "provider_trace": "x" * 20000,
        "warnings": ["source coverage is limited"],
    }
    for bar in ss["payload"]["bars"]:
        bar["metadata"] = {"vendor_debug": "y" * 1000}
    production = {
        "ok": True,
        "data": {"receipt": {"responseSha256": "a" * 64}, "assessment": {"usable": True}},
        "content": json.dumps(ss["payload"]),
    }
    view = close_observation(production, ss, "source:test", "b" * 64)
    assert len(json.dumps(view)) < 3000
    assert view["data"]["market_data"]["bars"] == [
        {"date": b["date"], "close": b["close"]} for b in ss["payload"]["bars"]
    ]
    assert view["data"]["quality_metadata"]["$.metadata.warnings"] == ["source coverage is limited"]
    assert view["data"]["receipt"] == production["data"]["receipt"]
    assert "metadata" in view["data"]["projection"]["omitted_bar_fields"]
    assert len(production["content"]) > 20000


def test_reuse_snapshot_hashes_and_consumed_acceptance_guard(tmp_path):
    from finance_quick import reuse_snapshots
    from finance_quick_env import digest, save

    source = tmp_path / "source"
    data = source / "data"
    data.mkdir(parents=True)
    ss = snapshots()
    save(data / "snapshots.json", ss)
    for symbol, snap in ss.items():
        save(data / f"raw-{symbol}.json", snap["payload"])
    save(
        source / "plan.json",
        {"data_files": {str(p.relative_to(source)): digest(p) for p in data.iterdir()}},
    )
    destination = tmp_path / "new"
    destination.mkdir()
    loaded, provenance = reuse_snapshots(source, destination)
    assert loaded == ss and provenance["network_collection_performed"] is False
    assert len(list(destination.glob("raw-*.json"))) == 6
    save(source / "freeze.json", {})
    with pytest.raises(ValueError, match="acceptance already exposed"):
        reuse_snapshots(source, destination)
