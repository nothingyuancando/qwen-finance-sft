"""Formal 1.7B finance experiments. No result targets or hidden model fallback."""

import argparse
import copy
import json
import platform
import random
import shutil
import statistics
import subprocess
import time
from pathlib import Path

import yaml
from agentic_benchmark import aggregate
from agentic_tools import rollout
from finance_formal_data import audit, catalog, collect
from finance_formal_env import CONTEXT_VERSION, Environment
from finance_quick import (
    MODEL,
    check_market_service,
    ensure_model_identity,
    run_source_hashes,
    supervised_throughput,
)
from finance_quick_env import digest, save
from parser_lab.data import load_rows, preflight
from parser_lab.protocol import VARIANTS
from parser_lab.sft import configuration
from parser_lab.sft import train as sft_train

SETTINGS = {
    "max_turns": 16,
    "max_new_tokens": 384,
    "max_output_tokens": 4096,
    "max_calls": 32,
    "max_seq_length": 8192,
}
SEEDS = [42, 123, 2026]
CORE = ["sft", "continued", "grpo", "dapo"]
SCOPE = (
    "Two-security financial/market retrieval, deterministic calculation and constrained "
    "HTML/Next compilation; production QuantPilot API validator, custom context/execution loop. "
    "Not unrestricted TSX editing, production Mission integration, or historical PIT certification."
)


def read(path):
    return json.loads(Path(path).read_text())


def sources(qp):
    result = run_source_hashes(qp)
    for name in [
        "finance_formal.py",
        "finance_formal_data.py",
        "finance_formal_env.py",
        "finance_formal_bridge.mts",
    ]:
        p = Path(__file__).with_name(name)
        result[str(p)] = digest(p)
    return result


def reference_episode(env, task, rid):
    """Ten necessary successful tool actions; no copying validation rows into training."""
    state = env.rpc(op="reset", rollout=rid, task=task["id"])
    rows, observed, analyses = [], {}, []
    contract = task["contract"]

    def act(name, args):
        call = {"name": name, "arguments": args}
        row = {
            "messages": copy.deepcopy(state["messages"])
            + [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"id": f"reference-{len(rows)}", "type": "function", "function": call}
                    ],
                }
            ],
            "tools": state["tools"],
            "_meta": {
                "episode": task["id"],
                "split": task["split"],
                "family": task["family"],
                "source": "scripted_reference_real_tool_execution",
                "context_version": CONTEXT_VERSION,
                "verified": False,
            },
        }
        result = env.rpc(op="step", rollout=rid, call=call)
        if not result["result"]["ok"]:
            raise ValueError(f"Reference rejected: {task['id']}: {result['result']}")
        state["messages"] = result["messages"]
        rows.append(row)
        return result["result"].get("data", {})

    for symbol in contract["symbols"]:
        for kind in ["financial", "market"]:
            path = (
                f"/api/v1/fundamentals/financials/{symbol}"
                if kind == "financial"
                else f"/api/v1/quotes/history/{symbol}"
            )
            data = act("quant_api_get", {"path": path, "query": contract[f"{kind}_query"]})
            observed[symbol, kind] = data["source_id"]
    for symbol in contract["symbols"]:
        data = act(
            "analyze_asset",
            {
                "financial_source_id": observed[symbol, "financial"],
                "market_source_id": observed[symbol, "market"],
                "report_date": contract["report_date"],
                "financial_metric": contract["financial_metric"],
                "market_metric": contract["market_metric"],
            },
        )
        analyses.append(data["analysis_id"])
    compared = act(
        "compare_assets",
        {"analysis_ids": analyses, "rank_by": contract["rank_by"], "order": contract["order"]},
    )
    act(
        "render_dashboard",
        {
            "compare_id": compared["compare_id"],
            "layout": contract["layout"],
            "sections": ["financial", "market", "sources", "quality"],
        },
    )
    act("validate_report", {})
    act(
        "submit_result",
        {
            "summary": "已核验财务、行情、来源与页面",
            "artifacts": ["report.html", "app/page.tsx", "app/globals.css"],
        },
    )
    score = env.rpc(op="score", rollout=rid)
    if not score["passed"] or len(rows) != 10:
        raise ValueError(f"Reference artifact failed: {score}")
    for row in rows:
        row["_meta"]["verified"] = True
    return rows, score


def prepare(args):
    run, qp = args.run, args.quantpilot.resolve()
    if (run / "plan.json").exists():
        print(json.dumps(plan_for(run)["audit"], ensure_ascii=False, indent=2))
        return
    check_market_service()
    data = run / "data"
    data.mkdir(parents=True, exist_ok=True)
    captures = collect(data / "captures", args.end)
    save(data / "snapshots.json", captures)
    tasks = catalog(captures)
    for split, rr in tasks.items():
        save(data / f"{split}.json", rr)
    summary = audit(tasks, captures)
    (data / "sft").mkdir(exist_ok=True)
    for split, target in [("train", "train"), ("dev", "valid")]:
        folder = data / f"reference-{split}"
        if folder.exists():
            # Preparation can restart deterministic reference validation; retain interrupted evidence.
            folder.rename(data / f"reference-{split}-incomplete-{time.time_ns()}")
        env = Environment(
            qp, folder, data / f"{split}.json", data / "snapshots.json", next_build=False
        )
        rows = []
        try:
            for task in tasks[split]:
                rr, _ = reference_episode(env, task, task["id"])
                rows.extend(rr)
                print(
                    json.dumps({"reference_split": split, "verified_tasks": len(rows) // 10}),
                    flush=True,
                )
        finally:
            env.close()
        (data / "sft" / f"{target}.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        )
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(MODEL), local_files_only=True)
    summary["sft_actions"] = {}
    summary["token_preflight"] = {}
    for split in ["train", "valid"]:
        rr = load_rows(data / "sft" / f"{split}.jsonl")
        lengths = preflight(rr, tokenizer, SETTINGS["max_seq_length"])
        summary["sft_actions"][split] = len(rr)
        summary["token_preflight"][split] = {
            "max_tokens": max(lengths),
            "rows_checked": len(lengths),
            "truncated_rows": 0,
            "assistant_prefix_verified": True,
        }
    ensure_model_identity(run)
    (run / "configs").mkdir(exist_ok=True)
    for seed in SEEDS:
        target = run / f"seed-{seed}"
        cfg = configuration(
            MODEL, data / "sft", target / "sft", 8, 8, 1, 375, SETTINGS["max_seq_length"]
        )
        cfg["seed"] = seed
        (run / "configs" / f"{seed}-sft.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
        order = list(tasks["train"])
        random.Random(seed).shuffle(order)
        selected = {t["id"] for t in order[:100]}
        control = data / f"continued-{seed}"
        control.mkdir(exist_ok=True)
        rr = [r for r in load_rows(data / "sft/train.jsonl") if r["_meta"]["episode"] in selected]
        (control / "train.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rr)
        )
        shutil.copyfile(data / "sft/valid.jsonl", control / "valid.jsonl")
        cfg = configuration(
            MODEL, control, target / "continued", 8, 8, 1, 100, SETTINGS["max_seq_length"]
        )
        cfg.update(seed=seed, resume_adapter_file=str(target / "sft/adapter/adapters.safetensors"))
        (run / "configs" / f"{seed}-continued.yaml").write_text(
            yaml.safe_dump(cfg, sort_keys=False)
        )
        for name in [*VARIANTS, "grpo-alpha0", "grpo-alpha010"]:
            variant = name.split("-")[0]
            cfg = {
                "environment": "finance_formal",
                "model": str(MODEL),
                "initial_adapter": str(target / "sft/adapter"),
                "tasks": str(data / "train.json"),
                "snapshots": str(data / "snapshots.json"),
                "output": str(target / name),
                "quantpilot": str(qp),
                "build_cache": str(run / "build-cache"),
                "next_build": True,
                "variant": variant,
                "seed": seed,
                "batches": 50,
                "policy_epochs": 2,
                "prompts_per_batch": 2,
                "group_size": 4,
                "max_attempts": 100,
                "budget_mode": "samples",
                "max_sampled_tokens": 100 * 4 * SETTINGS["max_output_tokens"],
                "temperature": 1.0,
                "learning_rate": 1e-6,
                "clip_low": 0.2,
                "beta": 0.02,
                "overlong_buffer": 64,
                "error_alpha": 0
                if name == "grpo-alpha0"
                else 0.10
                if name == "grpo-alpha010"
                else 0.02,
                **SETTINGS,
            }
            (run / "configs" / f"{seed}-{name}.yaml").write_text(
                yaml.safe_dump(cfg, sort_keys=False)
            )
    summary["reference_validation"] = (
        "Actual tool execution + independent numeric/artifact contracts; Next build runs during policy training/evaluation, not SFT reference export."
    )
    plan = {
        "status": "prepared_not_trained",
        "model": str(MODEL),
        "quantpilot": str(qp),
        "scope": SCOPE,
        "audit": summary,
        "seeds": SEEDS,
        "settings": SETTINGS,
        "source_hashes": sources(qp),
        "data_files": {
            str(p.relative_to(run)): digest(p) for p in sorted(data.rglob("*")) if p.is_file()
        },
        "config_files": {
            str(p.relative_to(run)): digest(p) for p in (run / "configs").glob("*.yaml")
        },
        "hardware": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "physical_memory_bytes": int(
                subprocess.check_output(["sysctl", "-n", "hw.memsize"]).strip()
            ),
        },
        "budgets": {
            "sft_updates": 375,
            "continued_updates": 100,
            "raw_rl_groups": 100,
            "group_size": 4,
            "raw_rl_trajectories": 400,
            "max_rl_updates": 100,
        },
        "comparison_note": "Raw trajectory caps equal across RL methods; generated tokens and costs measured, not forced equal. Continued SFT matched on update ceiling, not tokens/FLOPs.",
    }
    save(run / "plan.json", plan)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def plan_for(run):
    plan = read(run / "plan.json")
    if Path(plan["model"]).resolve() != MODEL.resolve():
        raise ValueError("1.7B only")
    if sources(Path(plan["quantpilot"])) != plan["source_hashes"]:
        raise ValueError("Source changed; prepare a new versioned run")
    for field in ["data_files", "config_files"]:
        if any(digest(run / f) != h for f, h in plan[field].items()):
            raise ValueError(f"{field} changed")
    ensure_model_identity(run)
    return plan


def checkpoint(run, seed, name):
    if name == "base":
        return None
    target = run / f"seed-{seed}" / name
    summary = read(target / "summary.json")
    if summary["status"] != "complete" or (target / "error.json").exists():
        raise ValueError("Incomplete checkpoint")
    path = (
        target / "adapter" if name in ["sft", "continued"] else Path(summary["selected_checkpoint"])
    )
    if name not in ["sft", "continued"] and summary["attempted_groups"] != 100:
        raise ValueError("Formal RL requires all 100 raw groups")
    if not (path / "adapters.safetensors").exists():
        raise ValueError("Weights missing")
    identity = read(target / "checkpoint-identity.json")
    if (
        digest(path / "adapters.safetensors") != identity["weights"]
        or digest(path / "adapter_config.json") != identity["config"]
    ):
        raise ValueError("Completed checkpoint changed")
    return path


def fit(run, seed, name):
    plan_for(run)
    target = run / f"seed-{seed}" / name
    if (target / "summary.json").exists() and read(target / "summary.json")["status"] == "complete":
        checkpoint(run, seed, name)
        print(f"Skipped completed {seed}/{name}", flush=True)
        return
    if (run / "freeze.json").exists():
        raise ValueError("Acceptance frozen; no further training in this run")
    if target.exists():
        # No optimizer-state resume is claimed. Archive partial run, restart from same SFT.
        target.rename(target.with_name(name + f"-interrupted-{time.time_ns()}"))
    cfg = yaml.safe_load((run / "configs" / f"{seed}-{name}.yaml").read_text())
    if name != "sft":
        checkpoint(run, seed, "sft")
    if name not in ["sft", "continued"]:
        development = read(run / f"eval-dev-{seed}-sft/summary.json")
        successful = [r for r in development["results"] if r["passed"]]
        if len(successful) < 8 or len({r["family"] for r in successful}) < 3:
            raise ValueError(
                "RL readiness failed: SFT must pass >=8/40 dev tasks across >=3 metric families. Inspect failures and improve SFT in a new run; do not tune on acceptance."
            )
    if name in ["sft", "continued"]:
        sft_train(cfg, target)
    else:
        from parser_lab.trainer import train

        train(cfg)
    summary = read(target / "summary.json")
    selected = (
        target / "adapter" if name in ["sft", "continued"] else Path(summary["selected_checkpoint"])
    )
    save(
        target / "checkpoint-identity.json",
        {
            "weights": digest(selected / "adapters.safetensors"),
            "config": digest(selected / "adapter_config.json"),
        },
    )


def evaluate(run, seed, name, split):
    plan = plan_for(run)
    path = checkpoint(run, seed, name)
    key = "base" if name == "base" else f"{seed}-{name}"
    target = run / f"eval-{split}-{key}"
    identity = digest(path / "adapters.safetensors") if path else None
    if split == "acceptance":
        frozen = read(run / "freeze.json")
        if frozen["candidates"].get(key, False) != identity or frozen["test_sha256"] != digest(
            run / "data/acceptance.json"
        ):
            raise ValueError("Candidate not frozen")
    if (target / "summary.json").exists():
        if read(target / "summary.json")["checkpoint_sha256"] != identity:
            raise ValueError("Evaluation checkpoint changed")
        print(f"Skipped completed evaluation {split}/{key}", flush=True)
        return
    if target.exists():
        # Partial evaluations may resume only under identical dataset/settings/checkpoint.
        started_identity = read(target / "identity.json")
        if started_identity != {"checkpoint": identity, "plan": digest(run / "plan.json")}:
            raise ValueError("Partial evaluation identity differs")
    else:
        target.mkdir()
        save(target / "identity.json", {"checkpoint": identity, "plan": digest(run / "plan.json")})
    import mlx.core as mx
    from mlx_lm import load

    started = time.monotonic()
    model, tokenizer = load(str(MODEL), adapter_path=str(path) if path else None)
    model.eval()
    mx.random.seed(seed)
    attempt = target / f"attempt-{time.time_ns()}"
    env = Environment(
        plan["quantpilot"],
        attempt,
        run / f"data/{split}.json",
        run / "data/snapshots.json",
        next_build=True,
        cache=run / "build-cache",
    )
    rows = (
        read(target / "partial-results.json") if (target / "partial-results.json").exists() else []
    )
    done = {r["id"] for r in rows}
    try:
        for task in read(run / f"data/{split}.json"):
            if task["id"] in done:
                continue
            t0 = time.monotonic()
            result = rollout(
                model, tokenizer, task, SETTINGS, env, temperature=0, rollout_id=task["id"]
            )
            rows.append(
                {
                    "id": task["id"],
                    "family": task["family"],
                    "recovery": task["recovery"],
                    "initial_state_sha256": result["initial_state_sha256"],
                    "output_tokens": result["length"],
                    "stop": result["stop"],
                    "execution_seconds": time.monotonic() - t0,
                    **result["score"],
                }
            )
            save(attempt / task["id"] / "policy-output.json", result["events"])
            save(target / "partial-results.json", rows)
            print(
                json.dumps(
                    {
                        "candidate": key,
                        "split": split,
                        "done": len(rows),
                        "passed": rows[-1]["passed"],
                    }
                ),
                flush=True,
            )
            mx.clear_cache()
    finally:
        env.close()
    metrics = aggregate(rows)
    metrics["parseable_output_episode_rate"] = sum(
        r["stop"] != "invalid_tool_output" for r in rows
    ) / len(rows)
    metrics["tool_error_rate"] = sum(r["toolErrors"] for r in rows) / max(
        1, sum(r["generatedCalls"] for r in rows)
    )
    metrics["contract_pass_rates"] = {
        k: sum(r["checks"][k] for r in rows) / len(rows) for k in rows[0]["checks"]
    }
    save(
        target / "summary.json",
        {
            "status": "complete",
            "name": key,
            "seed": seed,
            "split": split,
            "scope": SCOPE,
            "checkpoint_sha256": identity,
            "metrics": metrics,
            "results": rows,
            "wall_seconds_this_attempt": time.monotonic() - started,
            "mlx_peak_memory_bytes": mx.get_peak_memory(),
            "settings": SETTINGS,
            "data_sha256": digest(run / f"data/{split}.json"),
        },
    )


def freeze(run, seeds, names):
    plan_for(run)
    candidates = {"base": None}
    for seed in seeds:
        for name in names:
            evaluate_path = run / f"eval-dev-{seed}-{name}/summary.json"
            if not evaluate_path.exists():
                raise ValueError(f"Complete dev evaluation first: {seed}/{name}")
            path = checkpoint(run, seed, name)
            candidates[f"{seed}-{name}"] = digest(path / "adapters.safetensors")
    if not (run / "eval-dev-base/summary.json").exists():
        raise ValueError("Base dev evaluation missing")
    value = {
        "candidates": candidates,
        "test_sha256": digest(run / "data/acceptance.json"),
        "settings": SETTINGS,
        "plan_sha256": digest(run / "plan.json"),
        "primary_seed": 42,
        "rule": "All predeclared candidates, no best-seed selection; acceptance not used for tuning.",
    }
    if (run / "freeze.json").exists():
        if read(run / "freeze.json") != value:
            raise ValueError("Acceptance already frozen with other candidates")
    else:
        save(run / "freeze.json", value)


def pair(before, after):
    a = {r["id"]: r for r in before["results"]}
    b = {r["id"]: r for r in after["results"]}
    if a.keys() != b.keys():
        raise ValueError("Unpaired task set")
    if any(a[k].get("initial_state_sha256") != b[k].get("initial_state_sha256") for k in a):
        raise ValueError("Compared models did not receive identical initial environments")
    common = [k for k in a if a[k]["passed"] and b[k]["passed"]]
    mean = lambda rows: statistics.mean(rows) if rows else None
    aa = mean([a[k]["generatedCalls"] for k in common])
    bb = mean([b[k]["generatedCalls"] for k in common])
    return {
        "task_success_delta_pp": 100
        * (after["metrics"]["task_success_rate"] - before["metrics"]["task_success_rate"]),
        "recovery_success_delta_pp": 100
        * (after["metrics"]["recovery_success_rate"] - before["metrics"]["recovery_success_rate"]),
        "fixed": sum(not a[k]["passed"] and b[k]["passed"] for k in a),
        "regressed": sum(a[k]["passed"] and not b[k]["passed"] for k in a),
        "common_success_count": len(common),
        "common_success_mean_calls_before": aa,
        "common_success_mean_calls_after": bb,
        "common_success_call_reduction_pct": 100 * (1 - bb / aa) if aa else None,
    }


def report(run):
    plan = plan_for(run)
    evaluations = {
        p.parent.name.removeprefix("eval-acceptance-"): read(p)
        for p in run.glob("eval-acceptance-*/summary.json")
    }
    comparisons = {}
    for seed in SEEDS:
        for a, b in [
            ("base", f"{seed}-sft"),
            (f"{seed}-sft", f"{seed}-grpo"),
            (f"{seed}-continued", f"{seed}-grpo"),
            (f"{seed}-grpo", f"{seed}-dapo"),
            *[
                (f"{seed}-grpo", f"{seed}-{v}")
                for v in [
                    "clip_higher",
                    "dynamic",
                    "token_loss",
                    "overlong",
                    "grpo-alpha0",
                    "grpo-alpha010",
                ]
            ],
        ]:
            if a in evaluations and b in evaluations:
                comparisons[a + " -> " + b] = pair(evaluations[a], evaluations[b])
    training = {}
    for p in run.glob("seed-*/*/summary.json"):
        if "-interrupted-" in str(p):
            continue
        summary = read(p)
        name = str(p.parent.relative_to(run))
        training[name] = {
            k: summary.get(k)
            for k in [
                "status",
                "updates",
                "optimizer_updates",
                "wall_seconds",
                "wall_seconds_including_validation",
                "mlx_peak_memory_bytes",
                "sampled_tokens",
                "attempted_groups",
                "raw_trajectories",
                "reward_varying_groups",
                "zero_reward_variance_fraction",
                "checkpoint_is_unchanged_sft",
            ]
        }
        if "reports" in summary:
            training[name]["supervised_tokens_per_second"] = supervised_throughput(summary)
        elif summary.get("wall_seconds"):
            training[name]["rollout_tokens_per_wall_second_including_updates"] = (
                summary["sampled_tokens"] / summary["wall_seconds"]
            )
            batches = read(p.parent / "metrics.json")

            def trace(values):
                return (
                    {"first": values[0], "last": values[-1], "min": min(values), "max": max(values)}
                    if values
                    else None
                )

            training[name]["diagnostics"] = {
                "entropy": trace([b["entropy"] for b in batches if "entropy" in b]),
                **{
                    key: trace([e[key] for b in batches for e in b["epochs"]])
                    for key in ["kl", "clip_fraction", "gradient_norm"]
                },
            }
    multiseed = {}
    for name in CORE:
        rr = [evaluations[f"{s}-{name}"]["metrics"] for s in SEEDS if f"{s}-{name}" in evaluations]
        if rr:
            multiseed[name] = {
                "seeds_completed": len(rr),
                "task_success_mean": statistics.mean(r["task_success_rate"] for r in rr),
                "task_success_sample_std": statistics.stdev(r["task_success_rate"] for r in rr)
                if len(rr) > 1
                else None,
                "recovery_success_mean": statistics.mean(r["recovery_success_rate"] for r in rr),
                "recovery_success_sample_std": statistics.stdev(
                    r["recovery_success_rate"] for r in rr
                )
                if len(rr) > 1
                else None,
            }
    result = {
        "status": "measured_only",
        "scope": SCOPE,
        "data": plan["audit"],
        "hardware": plan["hardware"],
        "metrics": {k: v["metrics"] for k, v in evaluations.items()},
        "paired_comparisons": comparisons,
        "training": training,
        "multiseed": multiseed,
        "limits": [
            "Raw trajectory budget fixed, actual sampled tokens reported; not equal-token/FLOP experiments.",
            "No unmeasured improvement figures. 25 recovery tasks are a subset of 100, not 125.",
            "Financial protection structurally enforced by tools; zero damage does not prove learned protection.",
            "Constrained dashboard compilation; no free-form TSX editing or full production Mission integration.",
        ],
    }
    save(run / "report.json", result)
    lines = [
        "# Formal 1.7B measured results",
        "",
        SCOPE,
        "",
        "| Condition | Success | Recovery | Calls/success | All calls / successful tasks |",
        "|---|---:|---:|---:|---:|",
    ]
    for k, v in evaluations.items():
        m = v["metrics"]
        fmt = lambda x: f"{x:.2f}" if x is not None else "N/A"
        lines.append(
            f"| {k} | {m['passed']}/{m['tasks']} | {m['recovery_passed']}/{m['recovery_tasks']} | {fmt(m['mean_calls_success'])} | {fmt(m['total_calls_per_success_including_failures'])} |"
        )
    if not evaluations:
        lines.append("\nNo completed held-out evaluations yet.")
    lines += [
        "",
        "Pairwise improvements, regressions, common-success costs, training time and memory: report.json.",
        "Only completed measurements may be cited. No target success rate is guaranteed.",
    ]
    (run / "report.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=["prepare", "profile", "train", "evaluate", "freeze", "report", "all"]
    )
    parser.add_argument("--run", type=Path, default=Path("outputs/finance-17-formal-01"))
    parser.add_argument(
        "--quantpilot", type=Path, default=Path("/Users/tsaiyuan/Desktop/projects/QuantPilot")
    )
    parser.add_argument("--end", default="2026-12-02")
    parser.add_argument("--seed", type=int, choices=SEEDS, default=42)
    parser.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=[42])
    parser.add_argument(
        "--names",
        nargs="+",
        choices=["base", *CORE, *VARIANTS, "grpo-alpha0", "grpo-alpha010"],
        default=CORE,
    )
    parser.add_argument("--split", choices=["dev", "acceptance"], default="dev")
    parser.add_argument("--ablations", action="store_true")
    parser.add_argument("--reward-grid", action="store_true")
    args = parser.parse_args()
    args.run = args.run.resolve()
    run = args.run
    if args.stage == "prepare":
        prepare(args)
    elif args.stage == "profile":
        plan_for(run)
        cfg = yaml.safe_load((run / "configs" / f"{args.seed}-sft.yaml").read_text())
        target = run / f"profile-{args.seed}-{time.time_ns()}"
        cfg.update(
            iters=8,
            steps_per_report=4,
            steps_per_eval=8,
            val_batches=2,
            save_every=8,
            adapter_path=str(target / "adapter"),
        )
        sft_train(cfg, target)
        print("Diagnostic only: two updates, excluded from formal metrics.")
    elif args.stage == "train":
        for name in args.names:
            if name != "base":
                fit(run, args.seed, name)
    elif args.stage == "evaluate":
        for name in args.names:
            evaluate(run, args.seed, name, args.split)
    elif args.stage == "freeze":
        freeze(run, args.seeds, [n for n in args.names if n != "base"])
    elif args.stage == "report":
        report(run)
    else:
        plan_for(run)
        names = list(CORE)
        if args.ablations:
            names += ["clip_higher", "dynamic", "token_loss", "overlong"]
        if args.reward_grid:
            names += ["grpo-alpha0", "grpo-alpha010"]
        evaluate(run, 42, "base", "dev")
        for seed in args.seeds:
            for name in names:
                # Only core conditions on supplemental seeds.
                if seed != 42 and name not in CORE:
                    continue
                fit(run, seed, name)
                evaluate(run, seed, name, "dev")
        # Freeze all declared candidates before any held-out execution.
        candidates = {"base": None}
        for seed in args.seeds:
            for name in names:
                if seed != 42 and name not in CORE:
                    continue
                p = checkpoint(run, seed, name)
                candidates[f"{seed}-{name}"] = digest(p / "adapters.safetensors")
        value = {
            "candidates": candidates,
            "test_sha256": digest(run / "data/acceptance.json"),
            "settings": SETTINGS,
            "plan_sha256": digest(run / "plan.json"),
            "primary_seed": 42,
            "rule": "Predeclared conditions/seeds; no best-seed selection.",
        }
        if (run / "freeze.json").exists():
            if read(run / "freeze.json") != value:
                raise ValueError("Frozen conditions differ; retain original acceptance")
        else:
            save(run / "freeze.json", value)
        evaluate(run, 42, "base", "acceptance")
        for key in candidates:
            if key == "base":
                continue
            seed, name = key.split("-", 1)
            evaluate(run, int(seed), name, "acceptance")
        report(run)


if __name__ == "__main__":
    main()
