"""Frozen, multi-checkpoint real-tool task evaluation; never starts training."""

import argparse
import csv
import hashlib
import json
import re
import statistics
import time
from pathlib import Path

from grpo_math import parse_calls
from make_posttraining_v4 import tasks as artifact_tasks
from train_quantpilot_grpo import Environment

SCOPE = (
    "Authored synthetic artifact tasks, real QuantPilot tools, Next build and static HTML. "
    "Custom bounded model loop, not PiAgentRunEngine or complete financial research. "
    "Shared author/templates; not an independent human or production benchmark."
)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def author_tasks():
    result = artifact_tasks("acceptance", 50)
    for i, task in enumerate(result):
        task.update(id=f"grpo-acceptance-bench-v2-{i:02d}", split="acceptance")
        # Each family has ordinary and pre-seeded recovery episodes, on different queries.
        task["recovery"] = (
            ["missing_selector", "unknown_selector", "stale_digest"][i % 3]
            if (i // 10 + i) % 2
            else None
        )
        task["warmRead"] = {"path": "app/globals.css", "anchors": ["."]}
        task["annotation"]["benchmark"] = "agentic-artifact-v2"
    return result


def runtime_hashes(quantpilot):
    local = Path(__file__).parent
    paths = {
        str(p.relative_to(local)): sha(p)
        for p in [
            local / "quantpilot_grpo_env.mts",
            local / "transfer_contracts.mts",
            local / "agentic_benchmark.py",
            local / "grpo_math.py",
            local / "train_quantpilot_grpo.py",
        ]
    }
    for name in [
        "tools/semantic-edit.ts",
        "tools/structured-read.ts",
        "tools/submit-result.ts",
        "core/tool-executor.ts",
    ]:
        paths["quantpilot/" + name] = sha(quantpilot / "src/lib/agent" / name)
    paths["quantpilot/pi-agent-prompts.ts"] = sha(
        quantpilot / "src/lib/services/pi-agent-prompts.ts"
    )
    for folder in ["tools", "core"]:
        for p in sorted((quantpilot / "src/lib/agent" / folder).rglob("*.ts")):
            paths["quantpilot/" + str(p.relative_to(quantpilot))] = sha(p)
    for name in ["package.json", "package-lock.json"]:
        if (quantpilot / name).exists():
            paths["quantpilot/" + name] = sha(quantpilot / name)
    return paths


def candidates(values):
    parsed = {}
    for value in values:
        name, sep, raw = value.partition("=")
        if not sep or not re.fullmatch(r"[a-z][a-z0-9_-]*", name) or name in parsed:
            raise ValueError("Candidates must be unique name=/absolute/checkpoint/path")
        path = Path(raw).resolve()
        config = json.loads((path / "adapter_config.json").read_text())
        parsed[name] = {
            "path": str(path),
            "weights_sha256": sha(path / "adapters.safetensors"),
            "config_sha256": sha(path / "adapter_config.json"),
            "config": config,
        }
    return parsed


def aggregate(rows):
    if not rows:
        raise ValueError("No task results")
    passed = [r for r in rows if r["passed"]]
    recovery = [r for r in rows if r["recovery"]]
    return {
        "tasks": len(rows),
        "passed": len(passed),
        "task_success_rate": len(passed) / len(rows),
        "recovery_tasks": len(recovery),
        "recovery_passed": sum(r["passed"] for r in recovery),
        "recovery_success_rate": sum(r["passed"] for r in recovery) / len(recovery)
        if recovery
        else None,
        "financial_data_damage_rate": sum(not r["checks"]["financial_data_unchanged"] for r in rows)
        / len(rows),
        "mean_calls_success": statistics.mean(r["generatedCalls"] for r in passed)
        if passed
        else None,
        "mean_calls_all": statistics.mean(r["generatedCalls"] for r in rows),
        "mean_tokens_success": statistics.mean(r["output_tokens"] for r in passed)
        if passed
        else None,
        "total_calls_per_success_including_failures": sum(r["generatedCalls"] for r in rows)
        / len(passed)
        if passed
        else None,
        "total_output_tokens": sum(r["output_tokens"] for r in rows),
        "median_execution_seconds": statistics.median(r["execution_seconds"] for r in rows),
    }


def freeze(args):
    tasks = json.loads(args.tasks.read_text())
    if len(tasks) != 50 or len({t["id"] for t in tasks}) != 50:
        raise ValueError("Expected all 50 distinct benchmark tasks")
    specs = candidates(args.candidate)
    model = args.model.resolve()
    for spec in specs.values():
        if Path(spec["config"]["model"]).resolve() != model:
            raise ValueError("Checkpoint was trained on a different base model")
    settings = {
        "max_turns": args.max_turns,
        "max_new_tokens": args.max_new_tokens,
        "max_output_tokens": args.max_output_tokens,
        "max_calls": args.max_calls,
        "max_seq_length": args.max_seq_length,
        "temperature": 0,
        "seed": 42,
    }
    if min(v for k, v in settings.items() if k not in ["temperature"]) < 1:
        raise ValueError("Positive budgets required")
    if settings["max_new_tokens"] >= settings["max_seq_length"]:
        raise ValueError("Output must fit context")
    record = {
        "scope": SCOPE,
        "tasks": str(args.tasks.resolve()),
        "tasks_sha256": sha(args.tasks),
        "model": str(model),
        "model_files": {p.name: sha(p) for p in sorted(model.glob("*.safetensors"))},
        "model_config_sha256": sha(model / "config.json"),
        "quantpilot": str(args.quantpilot.resolve()),
        "runtime_hashes": runtime_hashes(args.quantpilot.resolve()),
        "candidates": specs,
        "settings": settings,
        "selection_rule": "Select candidates on separate development tasks before freeze; no tuning on these results.",
    }
    if not record["model_files"]:
        raise ValueError("Model weights are missing")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as f:
        json.dump(record, f, ensure_ascii=False, indent=2)
    print("Frozen candidates and evaluation caps. No model loaded; no inference or training.")


def check_protocol(protocol, name):
    spec = protocol["candidates"][name]
    for filename, expected in [
        ("adapters.safetensors", spec["weights_sha256"]),
        ("adapter_config.json", spec["config_sha256"]),
    ]:
        if sha(Path(spec["path"]) / filename) != expected:
            raise ValueError("Frozen checkpoint changed")
    if sha(protocol["tasks"]) != protocol["tasks_sha256"]:
        raise ValueError("Frozen tasks changed")
    if runtime_hashes(Path(protocol["quantpilot"])) != protocol["runtime_hashes"]:
        raise ValueError("Runtime changed since freeze")
    model = Path(protocol["model"])
    if sha(model / "config.json") != protocol["model_config_sha256"]:
        raise ValueError("Model config changed")
    if {p.name: sha(p) for p in sorted(model.glob("*.safetensors"))} != protocol["model_files"]:
        raise ValueError("Model weights changed")
    return spec


def evaluate(args):
    # Validate all paths/provenance before importing MLX or loading any weights.
    args.output = args.output.resolve()
    protocol = json.loads(args.freeze.read_text())
    spec = check_protocol(protocol, args.name)
    receipt = args.freeze.with_name(args.freeze.stem + "-" + args.name + ".receipt.json")
    if receipt.exists():
        raise ValueError("Candidate acceptance already consumed; retain result, do not tune on it")
    tasks = json.loads(Path(protocol["tasks"]).read_text())
    settings = protocol["settings"]
    args.output.mkdir(parents=True, exist_ok=False)
    write(args.output / "protocol.json", protocol)
    import mlx.core as mx
    from mlx_lm import load, stream_generate
    from mlx_lm.sample_utils import make_sampler

    rows = []
    env = None
    started = time.monotonic()
    try:
        model, tokenizer = load(protocol["model"], adapter_path=spec["path"])
        model.eval()
        mx.random.seed(settings["seed"])
        env = Environment(
            Path(protocol["quantpilot"]),
            args.output / "episodes",
            Path(protocol["tasks"]),
            "acceptance",
        )
        for task in tasks:
            rid = task["id"]
            state = env.rpc(op="reset", rollout=rid, task=task["id"], startMode="task")
            initial_sha = hashlib.sha256(
                json.dumps(state, sort_keys=True, ensure_ascii=False).encode()
            ).hexdigest()
            trace, stop, total_tokens, attempted, terminal = [], "turn_limit", 0, 0, False
            t0 = time.monotonic()
            for _ in range(settings["max_turns"]):
                prompt = tokenizer.apply_chat_template(
                    state["messages"],
                    tools=state["tools"],
                    tokenize=True,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                limit = min(
                    settings["max_new_tokens"], settings["max_output_tokens"] - total_tokens
                )
                if limit <= 0:
                    stop = "total_token_limit"
                    break
                if len(prompt) + limit > settings["max_seq_length"]:
                    stop = "context_limit"
                    break
                tokens = []
                for response in stream_generate(
                    model, tokenizer, prompt=prompt, max_tokens=limit, sampler=make_sampler(temp=0)
                ):
                    tokens.append(response.token)
                total_tokens += len(tokens)
                text = tokenizer.decode(
                    tokens[:-1] if tokens[-1] in tokenizer.eos_token_ids else tokens
                )
                trace.append(
                    {
                        "text": text,
                        "output_tokens": len(tokens),
                        "finish_reason": response.finish_reason,
                    }
                )
                if response.finish_reason != "stop":
                    stop = "truncated"
                    break
                try:
                    calls = parse_calls(text)
                except (ValueError, TypeError):
                    stop = "invalid_tool_output"
                    break
                for call in calls:
                    if attempted >= settings["max_calls"]:
                        stop = "call_limit"
                        break
                    attempted += 1
                    result = env.rpc(op="step", rollout=rid, call=call)
                    state["messages"] = result["messages"]
                    terminal = result["terminal"]
                    if terminal:
                        stop = "submitted"
                        break
                if terminal or stop == "call_limit":
                    break
            execution_seconds = time.monotonic() - t0
            score = env.rpc(op="score", rollout=rid)
            if task["recovery"] and not score.get("recoveryError"):
                raise ValueError("Recovery fault not witnessed; run invalid")
            if score["generatedCalls"] != attempted:
                raise ValueError("Tool-call accounting mismatch")
            row = {
                "id": rid,
                "family": task["family"],
                "recovery": task["recovery"],
                "initial_state_sha256": initial_sha,
                "stop": stop,
                "output_tokens": total_tokens,
                "execution_seconds": execution_seconds,
                **score,
            }
            rows.append(row)
            write(args.output / "episodes" / rid / "policy-output.json", trace)
            with (args.output / "results.jsonl").open("a") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(
                json.dumps(
                    {
                        "candidate": args.name,
                        "done": len(rows),
                        "task": rid,
                        "passed": row["passed"],
                    }
                ),
                flush=True,
            )
            mx.clear_cache()
        write(
            args.output / "summary.json",
            {
                "status": "complete",
                "name": args.name,
                "freeze_sha256": sha(args.freeze),
                "settings": settings,
                "scope": SCOPE,
                "metrics": aggregate(rows),
                "results": rows,
                "wall_seconds_including_load_build": time.monotonic() - started,
                "mlx_peak_memory_bytes": mx.get_peak_memory(),
            },
        )
        with receipt.open("x") as f:
            json.dump(
                {
                    "output": str(args.output.resolve()),
                    "summary_sha256": sha(args.output / "summary.json"),
                },
                f,
                indent=2,
            )
    except BaseException as error:
        write(
            args.output / "run-error.json", {"status": "invalid_or_incomplete", "error": str(error)}
        )
        raise
    finally:
        if env is not None:
            env.close()


def compare(paths):
    runs = [(Path(p), json.loads((Path(p) / "summary.json").read_text())) for p in paths]
    if len(runs) < 2:
        raise ValueError("Need at least two runs; first is reference")
    reference = runs[0][1]
    identity = [(r["id"], r["initial_state_sha256"]) for r in reference["results"]]
    for path, run in runs:
        if run["status"] != "complete" or (path / "run-error.json").exists():
            raise ValueError("Incomplete or invalid run")
        if (
            run["freeze_sha256"] != reference["freeze_sha256"]
            or run["settings"] != reference["settings"]
        ):
            raise ValueError("Different frozen experiment or budgets")
        if [(r["id"], r["initial_state_sha256"]) for r in run["results"]] != identity:
            raise ValueError("Paired task states differ")
        if len(run["results"]) != 50:
            raise ValueError("Expected all 50 tasks")
        recomputed = aggregate(run["results"])
        if run["metrics"] != recomputed:
            raise ValueError("Summary metrics disagree with task records")
    common = set.intersection(
        *[{r["id"] for r in run["results"] if r["passed"]} for _, run in runs]
    )
    reports = []
    before = {r["id"]: r for r in reference["results"]}
    for path, run in runs:
        paired = [r for r in run["results"] if r["id"] in common]
        delta = lambda key, run=run: (
            (run["metrics"][key] - reference["metrics"][key]) * 100
            if run["metrics"][key] is not None and reference["metrics"][key] is not None
            else None
        )
        reports.append(
            {
                "name": run["name"],
                "run": str(path),
                **run["metrics"],
                "task_success_change_pp": delta("task_success_rate"),
                "recovery_success_change_pp": delta("recovery_success_rate"),
                "financial_damage_change_pp": delta("financial_data_damage_rate"),
                "fixed": sum(not before[r["id"]]["passed"] and r["passed"] for r in run["results"]),
                "regressed": sum(
                    before[r["id"]]["passed"] and not r["passed"] for r in run["results"]
                ),
                "common_success_tasks": len(common),
                "mean_calls_common_success": statistics.mean(r["generatedCalls"] for r in paired)
                if paired
                else None,
                "mean_tokens_common_success": statistics.mean(r["output_tokens"] for r in paired)
                if paired
                else None,
            }
        )
    return {
        "reference": reference["name"],
        "metrics": reports,
        "definitions": {
            "task_success_rate": "All artifact contracts, required reads, submission, build and static HTML pass / 50 tasks.",
            "recovery_success_rate": "Final full task pass / tasks starting with a real failed tool call; not recovery over self-generated failures.",
            "mean_calls_success": "Mean policy tool attempts including rejected calls and submit over each model own successful tasks; excludes environment setup.",
            "mean_calls_common_success": "Same definition, restricted to tasks passed by every candidate; use for paired efficiency claims.",
            "sampling_budget": "Evaluation uses identical greedy turn/token/call/context caps, not identical actual tokens. It does NOT establish equal RL training sampling budgets.",
        },
        "scope": SCOPE,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--output", type=Path, required=True)
    fr = sub.add_parser("freeze")
    fr.add_argument("--model", type=Path, required=True)
    fr.add_argument("--tasks", type=Path, required=True)
    fr.add_argument("--quantpilot", type=Path, required=True)
    fr.add_argument("--candidate", action="append", required=True)
    fr.add_argument("--max-turns", type=int, default=8)
    fr.add_argument("--max-new-tokens", type=int, default=512)
    fr.add_argument("--max-output-tokens", type=int, default=4096)
    fr.add_argument("--max-calls", type=int, default=16)
    fr.add_argument("--max-seq-length", type=int, default=8192)
    fr.add_argument("--output", type=Path, required=True)
    ev = sub.add_parser("evaluate")
    ev.add_argument("--freeze", type=Path, required=True)
    ev.add_argument("--name", required=True)
    ev.add_argument("--output", type=Path, required=True)
    co = sub.add_parser("compare")
    co.add_argument("--runs", nargs="+", type=Path, required=True)
    co.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.command == "prepare":
        rows = author_tasks()
        args.output.mkdir(parents=True, exist_ok=False)
        write(args.output / "acceptance.json", rows)
        write(
            args.output / "manifest.json",
            {
                "scope": SCOPE,
                "tasks": len(rows),
                "recovery_tasks": sum(bool(r["recovery"]) for r in rows),
                "families": len({r["family"] for r in rows}),
                "source": "make_posttraining_v4 acceptance structure templates; not independent new families.",
                "tasks_sha256": sha(args.output / "acceptance.json"),
            },
        )
    elif args.command == "freeze":
        freeze(args)
    elif args.command == "evaluate":
        evaluate(args)
    else:
        result = compare(args.runs)
        args.output.mkdir(parents=True, exist_ok=False)
        write(args.output / "comparison.json", result)
        with (args.output / "metrics.csv").open("w") as f:
            writer = csv.DictWriter(f, fieldnames=list(result["metrics"][0]))
            writer.writeheader()
            writer.writerows(result["metrics"])
        print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
