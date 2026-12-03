"""Fast 1.7B financial snapshot pilot: collect, verified SFT, RL, five-way evaluation."""

import argparse
import copy
import csv
import json
import random
import shutil
import statistics
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx
import yaml
from agentic_benchmark import aggregate
from agentic_tools import rollout
from finance_quick_env import METRICS, FinanceEnvironment, digest, metric_value, save
from parser_lab.data import load_rows
from parser_lab.sft import configuration
from parser_lab.sft import train as sft_train

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "models/Qwen3-1.7B-4bit"
SCOPE = (
    "Quick frozen-market pilot: held-out securities, same four metric/template families. "
    "Production QuantPilot API validation + new bounded calculator/HTML compiler; "
    "not complete PiAgentRunEngine, Next build, PIT certification or broad independent finance benchmark."
)
SETTINGS = {
    "max_turns": 6,
    "max_new_tokens": 192,
    "max_output_tokens": 768,
    "max_calls": 8,
    "max_seq_length": 4096,
}


class MarketServiceUnavailable(RuntimeError):
    pass


def check_market_service():
    try:
        response = httpx.get("http://127.0.0.1:8000/health", timeout=3, trust_env=False)
        response.raise_for_status()
        body = response.json()
        if body.get("service") != "quantpilot-market-data" or body.get("status") != "ok":
            raise ValueError("Unexpected service on port 8000")
    except (httpx.HTTPError, ValueError, AttributeError) as error:
        raise MarketServiceUnavailable(
            "QuantPilot market API is not available at http://127.0.0.1:8000. "
            "In another terminal run:\ncd /Users/tsaiyuan/Desktop/projects/QuantPilot\nnpm run dev:market\n"
            "Wait for curl -fsS http://127.0.0.1:8000/health to return "
            '{"status":"ok","service":"quantpilot-market-data"}, then rerun. '
            "No model training has started and no new output directory was created."
        ) from error


def run_source_hashes(qp):
    paths = [
        Path(__file__),
        Path(__file__).with_name("finance_quick_env.py"),
        Path(__file__).with_name("finance_quick_bridge.mts"),
        Path(__file__).with_name("agentic_tools.py"),
        Path(__file__).with_name("agentic_benchmark.py"),
        Path(__file__).with_name("grpo_math.py"),
        Path(__file__).parent / "parser_lab/trainer.py",
        Path(__file__).parent / "parser_lab/algorithms.py",
        Path(__file__).parent / "parser_lab/sft.py",
        Path(__file__).parent / "parser_lab/data.py",
        Path(__file__).parent / "parser_lab/protocol.py",
    ]
    paths += sorted((qp / "src/lib/agent/tools").rglob("*.ts"))
    paths += sorted((qp / "src/lib/agent/core").rglob("*.ts"))
    paths += sorted((qp / "src/lib/domains/finance/agent-tools").glob("quant-api*.ts"))
    paths += [
        qp / "src/lib/domains/finance/data-quality.ts",
        qp / "src/lib/domains/finance/temporal-data-quality.ts",
        qp / "src/lib/domains/finance/research-time.ts",
        qp / "package-lock.json",
    ]
    return {str(p.resolve()): digest(p) for p in paths}


def make_tasks(snapshots):
    symbols = list(snapshots)
    if len(symbols) != 6:
        raise ValueError("Need six distinct successful symbol snapshots")
    result = {}
    for split, selected, recoveries in [
        ("train", symbols[:2], [False, True]),
        ("valid", symbols[2:3], [False]),
        ("dev", symbols[2:3], [False, True]),
        ("acceptance", symbols[3:], [None]),
    ]:
        rows = []
        for symbol in selected:
            for i, metric in enumerate(METRICS):
                for recovery in recoveries:
                    recovery = bool(i % 2) if recovery is None else recovery
                    snap = snapshots[symbol]
                    layout = "cards" if i % 2 == 0 else "table"
                    rows.append(
                        {
                            "id": f"grpo-{split}-finance17-{symbol}-{metric}-{int(recovery)}",
                            "split": split,
                            "family": metric,
                            "symbol": symbol,
                            "snapshot_id": symbol,
                            "metric": metric,
                            "layout": layout,
                            "recovery": recovery,
                            "user": f"为证券{symbol}生成{METRICS[metric]}（metric={metric}）金融页面。"
                            f"使用{snap['start']}至{snap['end']}窗口内冻结的最后6条daily日线，无复权，查询limit=6。"
                            f"页面使用{layout}布局，必须包含计算结果、单位、来源和收盘价表及走势图，最后提交report.html。",
                        }
                    )
        result[split] = rows
    return result


def collect(qp, data, end):
    end_day = datetime.strptime(end, "%Y-%m-%d").date()
    if end_day >= datetime.now(ZoneInfo("Asia/Shanghai")).date():
        raise ValueError("Use a completed past-day cutoff")
    start = end_day - timedelta(days=60)
    snapshots = {}
    for symbol in ["600519", "000001", "600036", "000333", "601318", "600900"]:
        query = {
            "period": "daily",
            "adjustment": "none",
            "limit": 6,
            "start": start.strftime("%Y%m%d"),
            "end": end_day.strftime("%Y%m%d"),
        }
        try:
            response = httpx.get(
                f"http://127.0.0.1:8000/api/v1/quotes/history/{symbol}",
                params=query,
                timeout=45,
                trust_env=False,
            )
            response.raise_for_status()
        except httpx.HTTPError as e:
            raise RuntimeError(
                "Market API collection failed; start QuantPilot `npm run dev:market`; no synthetic fallback."
            ) from e
        payload = response.json()
        for metric in METRICS:
            metric_value(payload, metric)
        snapshots[symbol] = {
            "symbol": symbol,
            "start": start.isoformat(),
            "end": end,
            "payload": payload,
            "capture_url": str(response.url),
            "captured_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
            "raw_response_sha256": __import__("hashlib").sha256(response.content).hexdigest(),
        }
        (data / f"raw-{symbol}.json").write_bytes(response.content)
        print(f"Captured {symbol}: six bars", flush=True)
    return snapshots


def export_reference(qp, data, snapshots):
    for split in ["train", "valid"]:
        env = FinanceEnvironment(qp, data / f"reference-{split}", data / f"{split}.json", snapshots)
        rows = []
        try:
            for task in json.loads((data / f"{split}.json").read_text()):
                rid = task["id"]
                state = env.rpc(op="reset", rollout=rid, task=rid)
                calls = [
                    {
                        "name": "quant_api_get",
                        "arguments": {
                            "path": f"/api/v1/quotes/history/{task['symbol']}",
                            "query": {"limit": 6},
                        },
                    }
                ]
                source_id = result_id = None
                for step in range(4):
                    if step == 0:
                        call = calls[0]
                    elif step == 1:
                        call = {
                            "name": "calculate_metric",
                            "arguments": {"source_id": source_id, "metric": task["metric"]},
                        }
                    elif step == 2:
                        call = {
                            "name": "render_report",
                            "arguments": {"result_id": result_id, "layout": task["layout"]},
                        }
                    else:
                        call = {
                            "name": "submit_result",
                            "arguments": {
                                "summary": "提交冻结行情指标页面",
                                "artifacts": ["report.html"],
                            },
                        }
                    row = {
                        "messages": copy.deepcopy(state["messages"])
                        + [
                            {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {"id": f"gold-{step}", "type": "function", "function": call}
                                ],
                            }
                        ],
                        "tools": state["tools"],
                        "_meta": {
                            "episode": rid,
                            "split": split,
                            "source": "scripted_reference_real_quant_api_validation",
                            "verified": False,
                        },
                    }
                    result = env.rpc(op="step", rollout=rid, call=call)
                    if not result["result"]["ok"]:
                        raise ValueError(f"Reference action rejected: {result['result']}")
                    if step == 0:
                        source_id = result["result"]["data"]["source_id"]
                    elif step == 1:
                        result_id = result["result"]["data"]["result_id"]
                    state["messages"] = result["messages"]
                    rows.append(row)
                score = env.rpc(op="score", rollout=rid)
                if not score["passed"]:
                    raise ValueError(f"Reference artifact failed: {score}")
                for row in rows[-4:]:
                    row["_meta"]["verified"] = True
        finally:
            env.close()
        (data / "sft").mkdir(exist_ok=True)
        (data / "sft" / f"{split}.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        )


def reuse_snapshots(source_run, data):
    source_run = Path(source_run).resolve()
    if (source_run / "freeze.json").exists() or list(source_run.glob("eval-acceptance-*")):
        raise ValueError(
            "Prior acceptance already exposed; do not relabel the same tasks as fresh holdout"
        )
    original = json.loads((source_run / "plan.json").read_text())
    files = ["data/snapshots.json"] + [
        f"data/raw-{s}.json" for s in json.loads((source_run / "data/snapshots.json").read_text())
    ]
    for name in files:
        if digest(source_run / name) != original["data_files"][name]:
            raise ValueError("Original captured snapshot changed")
    for name in files[1:]:
        shutil.copyfile(source_run / name, data / Path(name).name)
    return json.loads((source_run / "data/snapshots.json").read_text()), {
        "source_run": str(source_run),
        "source_plan_sha256": digest(source_run / "plan.json"),
        "source_snapshot_sha256": digest(source_run / "data/snapshots.json"),
        "network_collection_performed": False,
    }


def prepare(args):
    run, qp = args.run.resolve(), args.quantpilot.resolve()
    reuse = getattr(args, "reuse_data", None)
    if not reuse:
        check_market_service()
    run.mkdir(parents=True, exist_ok=False)
    data = run / "data"
    data.mkdir()
    reused = None
    if reuse:
        snapshots, reused = reuse_snapshots(reuse, data)
    else:
        snapshots = collect(qp, data, args.end)
    save(data / "snapshots.json", snapshots)
    tasks = make_tasks(snapshots)
    for split, rr in tasks.items():
        save(data / f"{split}.json", rr)
    export_reference(qp, data, data / "snapshots.json")
    cfg = configuration(MODEL, data / "sft", run / "sft", 8, 8, 1, args.updates, 4096)
    cfg["val_batches"] = -1
    (run / "sft.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    for variant in ["grpo", "clip_higher", "dynamic", "token_loss", "overlong", "dapo"]:
        config = {
            "environment": "finance_quick",
            "model": str(MODEL),
            "initial_adapter": str(run / "sft/adapter"),
            "tasks": str(data / "train.json"),
            "snapshots": str(data / "snapshots.json"),
            "output": str(run / variant),
            "quantpilot": str(qp),
            "variant": variant,
            "seed": 42,
            "batches": args.groups // 2,
            "policy_epochs": 2,
            "prompts_per_batch": 2,
            "group_size": 4,
            "max_attempts": args.groups,
            "budget_mode": "samples",
            "max_sampled_tokens": args.groups * 4 * SETTINGS["max_output_tokens"],
            "temperature": 1.0,
            "learning_rate": 1e-6,
            "clip_low": 0.2,
            "beta": 0.02,
            "overlong_buffer": 32,
            "error_alpha": 0.02,
            **SETTINGS,
        }
        (run / f"{variant}.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    order = list(tasks["train"])
    random.Random(42).shuffle(order)
    selected = {t["id"] for t in order[: args.groups]}
    control = data / "continued"
    control.mkdir()
    rr = [r for r in load_rows(data / "sft/train.jsonl") if r["_meta"]["episode"] in selected]
    (control / "train.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rr)
    )
    (control / "valid.jsonl").write_text((data / "sft/valid.jsonl").read_text())
    continued = configuration(MODEL, control, run / "continued", 8, 8, 1, args.groups, 4096)
    continued.update(
        resume_adapter_file=str(run / "sft/adapter/adapters.safetensors"), val_batches=-1
    )
    (run / "continued.yaml").write_text(yaml.safe_dump(continued, sort_keys=False))
    source = run_source_hashes(qp)
    files = {str(p.relative_to(run)): digest(p) for p in sorted(data.rglob("*")) if p.is_file()}
    plan = {
        "status": "prepared",
        "model": str(MODEL),
        "quantpilot": str(qp),
        "scope": SCOPE,
        "task_counts": {k: len(v) for k, v in tasks.items()},
        "sft_rows": {s: len(load_rows(data / "sft" / f"{s}.jsonl")) for s in ["train", "valid"]},
        "sft_updates": args.updates,
        "raw_rl_groups_per_condition": args.groups,
        "group_size": 4,
        "settings": SETTINGS,
        "source_hashes": source,
        "data_files": files,
        "config_files": {p.name: digest(p) for p in sorted(run.glob("*.yaml"))},
        "reused_snapshot_provenance": reused,
        "note": "Quick pilot only. Same metric/templates across disjoint symbol sets; dev shares validation symbol. No hidden LLM.",
    }
    save(run / "plan.json", plan)
    print(
        json.dumps(
            {
                k: plan[k]
                for k in [
                    "status",
                    "model",
                    "task_counts",
                    "sft_rows",
                    "sft_updates",
                    "raw_rl_groups_per_condition",
                    "reused_snapshot_provenance",
                ]
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    print(f"Full hashes and provenance saved to {run / 'plan.json'}", flush=True)


def plan_for(run):
    plan = json.loads((run / "plan.json").read_text())
    if Path(plan["model"]).resolve() != MODEL.resolve():
        raise ValueError("Only Qwen3-1.7B-4bit is allowed")
    if run_source_hashes(Path(plan["quantpilot"])) != plan["source_hashes"]:
        raise ValueError("Implementation changed; prepare a fresh pilot")
    if any(digest(run / f) != h for f, h in plan["data_files"].items()):
        raise ValueError("Prepared data changed")
    if any(digest(run / f) != h for f, h in plan["config_files"].items()):
        raise ValueError("Prepared experiment configs changed; use a fresh run/protocol")
    return plan


def checkpoint(run, name):
    if name == "base":
        return None
    if name in ["sft", "continued"]:
        path = run / name / "adapter"
        report = json.loads((run / name / "summary.json").read_text())
        if report["status"] != "complete":
            raise ValueError("SFT run is incomplete")
        saved = json.loads((run / f"{name}-identity.json").read_text())
        if saved["sha256"] != digest(path / "adapters.safetensors"):
            raise ValueError("Completed supervised checkpoint changed")
    else:
        report = json.loads((run / name / "summary.json").read_text())
        if report["status"] != "complete" or (run / name / "error.json").exists():
            raise ValueError("RL run invalid/incomplete")
        path = Path(report["selected_checkpoint"])
    if not (path / "adapters.safetensors").exists():
        raise ValueError("Checkpoint missing")
    return path


def freeze(run, plan, count=8, ablations=False):
    if count not in [4, 8, 12]:
        raise ValueError("Freeze 4, 8 or 12 held-out pilot tasks")
    names = ["base", "sft", "continued", "grpo", "dapo"]
    if ablations:
        names += ["clip_higher", "dynamic", "token_loss", "overlong"]
    identities = {
        n: digest(p / "adapters.safetensors") if (p := checkpoint(run, n)) else None for n in names
    }
    record = {
        "scope": SCOPE,
        "settings": plan["settings"],
        "test_sha256": digest(run / "data/acceptance.json"),
        "candidates": identities,
        "base_weights": {p.name: digest(p) for p in sorted(MODEL.glob("*.safetensors"))},
        "base_config": digest(MODEL / "config.json"),
        "test_count": count,
        "comparison_kind": "single_mechanism_ablations" if ablations else "core_comparison",
    }
    if not record["base_weights"]:
        raise ValueError("Download 1.7B model first")
    with (run / "freeze.json").open("x") as f:
        json.dump(record, f, indent=2)


def evaluate(run, plan, name, split, limit):
    path = checkpoint(run, name)
    target = run / f"eval-{split}-{name}"
    if target.exists():
        raise ValueError("Evaluation exists; retain original result")
    available_tasks = json.loads((run / "data" / f"{split}.json").read_text())
    if not 0 < limit <= len(available_tasks):
        raise ValueError("Requested task count exceeds available split")
    frozen = None
    if split == "acceptance":
        frozen = json.loads((run / "freeze.json").read_text())
        identity = digest(path / "adapters.safetensors") if path else None
        if (
            limit != frozen["test_count"]
            or frozen["candidates"][name] != identity
            or frozen["settings"] != plan["settings"]
            or frozen["test_sha256"] != digest(run / "data/acceptance.json")
            or frozen["base_config"] != digest(MODEL / "config.json")
            or frozen["base_weights"]
            != {p.name: digest(p) for p in sorted(MODEL.glob("*.safetensors"))}
        ):
            raise ValueError("Frozen acceptance candidate/budget/count mismatch")
    import mlx.core as mx
    from mlx_lm import load

    target.mkdir()
    started = time.monotonic()
    model, tokenizer = load(str(MODEL), adapter_path=str(path) if path else None)
    model.eval()
    mx.random.seed(42)
    rows = []
    env = FinanceEnvironment(
        plan["quantpilot"],
        target / "episodes",
        run / "data" / f"{split}.json",
        run / "data/snapshots.json",
    )
    try:
        tasks = available_tasks[:limit]
        for task in tasks:
            t0 = time.monotonic()
            result = rollout(
                model, tokenizer, task, plan["settings"], env, temperature=0, rollout_id=task["id"]
            )
            row = {
                "id": task["id"],
                "family": task["family"],
                "recovery": task["recovery"],
                "initial_state_sha256": result["initial_state_sha256"],
                "output_tokens": result["length"],
                "stop": result["stop"],
                "execution_seconds": time.monotonic() - t0,
                **result["score"],
            }
            rows.append(row)
            save(target / "episodes" / task["id"] / "policy-output.json", result["events"])
            print(
                json.dumps(
                    {"name": name, "done": len(rows), "passed": row["passed"], "stop": row["stop"]}
                ),
                flush=True,
            )
            mx.clear_cache()
    except BaseException as e:
        save(target / "error.json", {"status": "incomplete", "error": str(e)})
        raise
    finally:
        env.close()
    report = {
        "status": "complete",
        "name": name,
        "scope": SCOPE,
        "split": split,
        "n": len(rows),
        "settings": plan["settings"],
        "data_sha256": digest(run / "data" / f"{split}.json"),
        "checkpoint_sha256": digest(path / "adapters.safetensors") if path else None,
        "metrics": aggregate(rows),
        "results": rows,
        "wall_seconds": time.monotonic() - started,
        "mlx_peak_memory_bytes": mx.get_peak_memory(),
    }
    save(target / "summary.json", report)
    print(json.dumps(report["metrics"], indent=2))


def report(run):
    frozen = json.loads((run / "freeze.json").read_text())
    reports = [
        json.loads((run / f"eval-acceptance-{n}/summary.json").read_text())
        for n in frozen["candidates"]
    ]
    base = reports[0]
    ids = [(r["id"], r["initial_state_sha256"]) for r in base["results"]]
    for r in reports:
        if (
            r["status"] != "complete"
            or r["n"] != frozen["test_count"]
            or r["settings"] != base["settings"]
            or r["data_sha256"] != base["data_sha256"]
            or r["checkpoint_sha256"] != frozen["candidates"][r["name"]]
            or len(r["results"]) != r["n"]
            or r["metrics"] != aggregate(r["results"])
            or [(x["id"], x["initial_state_sha256"]) for x in r["results"]] != ids
        ):
            raise ValueError("Unpaired/incomplete evaluation")
    common = set.intersection(*[{r["id"] for r in x["results"] if r["passed"]} for x in reports])
    out = []
    sft_report = next(r for r in reports if r["name"] == "sft")
    sft_results = {r["id"]: r for r in sft_report["results"]}
    for r in reports:
        name = r["name"]
        m = {
            "name": name,
            **r["metrics"],
            "common_success_tasks": len(common),
            "mean_calls_common_success": statistics.mean(
                x["generatedCalls"] for x in r["results"] if x["id"] in common
            )
            if common
            else None,
            "eval_wall_seconds": r["wall_seconds"],
            "eval_mlx_peak_memory_bytes": r["mlx_peak_memory_bytes"],
            "success_change_vs_base_pp": 100
            * (r["metrics"]["task_success_rate"] - base["metrics"]["task_success_rate"]),
            "success_change_vs_sft_pp": 100
            * (r["metrics"]["task_success_rate"] - sft_report["metrics"]["task_success_rate"]),
            "recovery_change_vs_sft_pp": 100
            * (
                r["metrics"]["recovery_success_rate"]
                - sft_report["metrics"]["recovery_success_rate"]
            ),
            "fixed_vs_sft": sum(
                not sft_results[x["id"]]["passed"] and x["passed"] for x in r["results"]
            ),
            "regressed_vs_sft": sum(
                sft_results[x["id"]]["passed"] and not x["passed"] for x in r["results"]
            ),
            "mean_model_errors_all": statistics.mean(x["modelErrors"] for x in r["results"]),
        }
        if name in ["sft", "continued"]:
            training = json.loads((run / name / "summary.json").read_text())
            m.update(
                training_seconds=training["wall_seconds_including_validation"],
                training_mlx_peak_memory_bytes=training["mlx_peak_memory_bytes"],
                actual_updates=training["optimizer_updates"],
                supervised_output_tokens_per_second=supervised_throughput(training),
            )
        elif name != "base":
            training = json.loads((run / name / "summary.json").read_text())
            m.update(
                training_seconds=training["wall_seconds"],
                training_mlx_peak_memory_bytes=training["mlx_peak_memory_bytes"],
                actual_updates=training["updates"],
                sampled_tokens=training["sampled_tokens"],
                raw_groups=training["attempted_groups"],
                checkpoint_is_unchanged_sft=training["checkpoint_is_unchanged_sft"],
            )
        out.append(m)
    target = run / "comparison"
    target.mkdir(exist_ok=False)
    save(
        target / "comparison.json",
        {
            "scope": SCOPE,
            "metrics": out,
            "comparison_kind": frozen["comparison_kind"],
            "note": f"{frozen['test_count']} authored symbol-held-out pilot tasks, half seeded schema recovery. No guarantee of improvement. Zero updates is unchanged SFT; no-success means are null.",
        },
    )
    columns = sorted(set().union(*(r.keys() for r in out)))
    with (target / "metrics.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        w.writerows(out)
    print(json.dumps(out, ensure_ascii=False, indent=2))


def supervised_throughput(summary):
    previous, seconds = 0, 0.0
    for item in summary["reports"]["train"]:
        if item.get("tokens_per_second", 0) <= 0 or "trained_tokens" not in item:
            return None
        cumulative = item["trained_tokens"]
        seconds += (cumulative - previous) / item["tokens_per_second"]
        previous = cumulative
    return previous / seconds if seconds > 0 else None


def ensure_model_identity(run):
    files = sorted(MODEL.glob("*.safetensors"))
    if not files:
        raise ValueError("1.7B weights missing; run parser_lab_cli.py download --model 1.7b")
    spec = json.loads((ROOT / "experiments/parser-lab-v1/models.json").read_text())["1.7b"]
    if json.loads((MODEL / "posttrain-source.json").read_text()) != spec:
        raise ValueError("Expected pinned 1.7B download provenance")
    identity = {
        "config": digest(MODEL / "config.json"),
        "weights": {p.name: digest(p) for p in files},
    }
    recorded = run / "model-identity.json"
    if recorded.exists():
        if json.loads(recorded.read_text()) != identity:
            raise ValueError("Base weights changed during pilot")
    else:
        save(recorded, identity)


def suite(args):
    if args.run.exists():
        raise ValueError("Use a fresh --run directory; completed stages are never overwritten")
    if not args.reuse_data:
        check_market_service()
    start = time.monotonic()

    def command(*extra):
        cmd = [sys.executable, "-u", str(Path(__file__).resolve()), *extra, "--run", str(args.run)]
        print("Running:", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)

    command(
        "prepare",
        "--quantpilot",
        str(args.quantpilot.resolve()),
        "--end",
        args.end,
        "--updates",
        str(args.updates),
        "--groups",
        str(args.groups),
        *(["--reuse-data", str(args.reuse_data.resolve())] if args.reuse_data else []),
    )
    command("profile")
    command("evaluate", "--name", "base", "--split", "dev", "--limit", "4")
    command("sft")
    command("evaluate", "--name", "sft", "--split", "dev", "--limit", "4")
    dev = json.loads((args.run / "eval-dev-sft/summary.json").read_text())
    if dev["metrics"]["passed"] == 0:
        save(
            args.run / "suite-status.json",
            {
                "status": "stopped_at_sft_dev",
                "reason": "0/4 development tasks passed; fix data/training before RL. Acceptance not consumed.",
            },
        )
        raise ValueError(
            "SFT dev is 0/4; inspect traces before paying for RL and five-way acceptance"
        )
    command("continued")
    command("rl", "--variant", "grpo")
    command("rl", "--variant", "dapo")
    names = ["base", "sft", "continued", "grpo", "dapo"]
    if args.ablations:
        for variant in ["clip_higher", "dynamic", "token_loss", "overlong"]:
            command("rl", "--variant", variant)
            names.append(variant)
    command("freeze", "--limit", str(args.limit), *(["--ablations"] if args.ablations else []))
    for name in names:
        command("evaluate", "--name", name, "--split", "acceptance", "--limit", str(args.limit))
    command("report")
    save(
        args.run / "suite-status.json",
        {"status": "complete", "wall_seconds": time.monotonic() - start, "scope": SCOPE},
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "command",
        choices=[
            "prepare",
            "profile",
            "sft",
            "continued",
            "rl",
            "evaluate",
            "freeze",
            "report",
            "suite",
        ],
    )
    p.add_argument("--run", type=Path, required=True)
    p.add_argument(
        "--reuse-data",
        type=Path,
        help="Reuse unconsumed captured snapshots from a previous run; re-export projected observations without network",
    )
    p.add_argument("--quantpilot", type=Path, default=ROOT.parent / "QuantPilot")
    p.add_argument(
        "--end",
        default=(datetime.now(ZoneInfo("Asia/Shanghai")).date() - timedelta(days=1)).isoformat(),
    )
    p.add_argument("--updates", type=int, default=16)
    p.add_argument("--groups", type=int, default=2)
    p.add_argument(
        "--variant",
        choices=["grpo", "clip_higher", "dynamic", "token_loss", "overlong", "dapo"],
        default="grpo",
    )
    p.add_argument(
        "--name",
        choices=[
            "base",
            "sft",
            "continued",
            "grpo",
            "dapo",
            "clip_higher",
            "dynamic",
            "token_loss",
            "overlong",
        ],
        default="base",
    )
    p.add_argument("--split", choices=["dev", "acceptance"], default="dev")
    p.add_argument("--limit", type=int, choices=[4, 8, 12], default=4)
    p.add_argument(
        "--ablations",
        action="store_true",
        help="Also train/evaluate four DAPO components; nine candidates total",
    )
    a = p.parse_args()
    a.run = a.run.resolve()
    if a.groups < 2 or a.groups % 2 or a.groups > 16 or a.updates < 1:
        raise ValueError("Use even groups 2..16 and positive SFT updates")
    if a.command == "prepare":
        prepare(a)
        return
    if a.command == "suite":
        suite(a)
        return
    plan = plan_for(a.run)
    ensure_model_identity(a.run)
    if a.command in ["sft", "continued", "profile"]:
        cfg = yaml.safe_load(
            (a.run / ("continued.yaml" if a.command == "continued" else "sft.yaml")).read_text()
        )
        output = a.run / a.command
        if Path(cfg["model"]).resolve() != MODEL.resolve():
            raise ValueError("Only the pinned 1.7B base is allowed")
        if a.command == "continued":
            checkpoint(a.run, "sft")
        if a.command == "profile":
            from parser_lab.data import preflight
            from transformers import AutoTokenizer

            profile_data = a.run / "profile-data"
            profile_data.mkdir()
            tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
            for split, count in [("train", 8), ("valid", 2)]:
                rows = load_rows(Path(cfg["data"]) / f"{split}.jsonl")
                lengths = preflight(rows, tok, cfg["max_seq_length"])
                chosen = sorted(zip(lengths, rows, strict=True), key=lambda x: x[0], reverse=True)[
                    :count
                ]
                (profile_data / f"{split}.jsonl").write_text(
                    "".join(json.dumps(r, ensure_ascii=False) + "\n" for _, r in chosen)
                )
            cfg.update(
                data=str(profile_data),
                iters=2 * cfg["grad_accumulation_steps"],
                steps_per_report=1,
                steps_per_eval=2 * cfg["grad_accumulation_steps"],
                save_every=2 * cfg["grad_accumulation_steps"],
                val_batches=1,
                adapter_path=str(output / "adapter"),
            )
        summary = sft_train(cfg, output)
        if a.command != "profile":
            save(
                a.run / f"{a.command}-identity.json",
                {"sha256": digest(output / "adapter/adapters.safetensors")},
            )
        print(json.dumps(summary, indent=2))
    elif a.command == "rl":
        from parser_lab.trainer import train

        checkpoint(a.run, "sft")
        config = yaml.safe_load((a.run / f"{a.variant}.yaml").read_text())
        if Path(config["model"]).resolve() != MODEL.resolve():
            raise ValueError("Only the pinned 1.7B base is allowed")
        print(json.dumps(train(config), indent=2))
    elif a.command == "evaluate":
        evaluate(a.run, plan, a.name, a.split, a.limit)
    elif a.command == "freeze":
        freeze(a.run, plan, a.limit, a.ablations)
    else:
        report(a.run)


if __name__ == "__main__":
    try:
        main()
    except MarketServiceUnavailable as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2) from None
    except subprocess.CalledProcessError as error:
        print(
            f"Experiment stage exited with code {error.returncode}; inspect the stage error above. Completed outputs were retained.",
            file=sys.stderr,
        )
        raise SystemExit(error.returncode) from None
