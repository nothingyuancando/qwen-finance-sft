"""Own the local MLX server, evaluate a full pair, invalidate transport failures, retain evidence."""
import argparse
import json
import os
import shutil
import signal
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from release_doctor import ROOT, verify_runtime


def assert_no_transport_failure(directory):
    summary = json.loads((directory / "summary.json").read_text())
    for task in summary["results"]:
        result = json.loads((directory / task["id"] / "result.json").read_text())
        error = result.get("error") or {}
        if error.get("code") in {"PROVIDER_ERROR", "HARNESS_EXCEPTION"}:
            raise ValueError(f"Infrastructure failure invalidates entire pair: {task['id']}: {error}")
    return summary


def performance(directory):
    summary = json.loads((directory / "summary.json").read_text())
    durations, output_tokens, cache_tokens = [], 0, 0
    for row in summary["results"]:
        result = json.loads((directory / row["id"] / "result.json").read_text())
        duration = row.get("timing", {}).get("engine_seconds")
        if duration is None and "finishedAt" in result:
            duration = (result["finishedAt"] - result["startedAt"]) / 1000
        if duration is not None:
            durations.append(duration)
        usage = result.get("usage") or {}
        output_tokens += usage.get("outputTokens", 0)
        cache_tokens += usage.get("cachedInputTokens", 0)
    return {"tasks": summary["n"], "execution_seconds_total": sum(durations),
            "execution_seconds_median": statistics.median(durations) if durations else None,
            "output_tokens": output_tokens, "cached_input_tokens": cache_tokens,
            "note": "Execution stage excludes Next build; includes tool/runtime overhead. Early failures can be faster."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quantpilot", required=True, type=Path)
    parser.add_argument("--adapter", required=True, type=Path)
    parser.add_argument("--model", default="models/Qwen3-8B-4bit")
    parser.add_argument("--suite", choices=["regression", "transfer"], default="regression")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--manifest", type=Path, help="Explicit frozen task manifest; uses manifest runner")
    parser.add_argument("--reuse-base", type=Path, help="Copy a complete paired baseline; comparison still checks identical inputs/runtime")
    args = parser.parse_args()
    if args.model != "models/Qwen3-8B-4bit" and not args.manifest:
        raise ValueError('Small models require the explicit manifest runner; legacy runners pin 8B')
    qp, adapter, output = args.quantpilot.resolve(), args.adapter.resolve(), args.output.resolve()
    verify_runtime(qp)
    for name in ["adapter_config.json", "adapters.safetensors"]:
        if not (adapter / name).is_file():
            raise ValueError(f"Missing {name}")
    try:
        urllib.request.urlopen("http://127.0.0.1:18089/v1/models", timeout=1).close()
    except (urllib.error.URLError, TimeoutError):
        pass
    else:
        raise ValueError("Port 18089 already serves a model; stop that server first. No unrelated process will be killed.")
    output.mkdir(parents=True, exist_ok=False)
    server_command = [str(Path(sys.executable).parent / "mlx_lm.server"),
                      "--model", args.model, "--adapter-path", str(adapter),
                      "--host", "127.0.0.1", "--port", "18089", "--chat-template-args", '{"enable_thinking":false}']
    started = time.monotonic()
    with (output / "server.log").open("w") as log:
        server = subprocess.Popen(server_command, cwd=ROOT / "finetune", stdout=log,
                                  stderr=subprocess.STDOUT, start_new_session=True)
        try:
            deadline = time.monotonic() + 60
            while True:
                if server.poll() is not None:
                    raise RuntimeError("Model server exited; inspect server.log")
                try:
                    urllib.request.urlopen("http://127.0.0.1:18089/v1/models", timeout=1).close()
                    break
                except (urllib.error.URLError, TimeoutError):
                    if time.monotonic() > deadline:
                        raise TimeoutError("Model server startup timeout")
                    time.sleep(0.5)
            suite = ("run_manifest_eval.mts" if args.manifest else
                     "run_transfer_eval.mts" if args.suite == "transfer" else "collect_execution_v2.mts")
            for mode in ["base", "adapter"]:
                if mode == "base" and args.reuse_base:
                    assert_no_transport_failure(args.reuse_base)
                    shutil.copytree(args.reuse_base, output / 'base', symlinks=True)
                    continue
                command = ["node", "--import", "tsx", str(ROOT / "finetune/scripts" / suite),
                           str(qp), str(output / mode), mode]
                if args.manifest:
                    command.append(str(args.manifest.resolve()))
                    command.append(args.model)
                elif args.suite == "regression":
                    command.append("holdout")
                subprocess.run(command, cwd=qp, check=True)
                assert_no_transport_failure(output / mode)
            subprocess.run([sys.executable, str(ROOT / "finetune/scripts/compare_execution_runs.py"),
                            "--base", str(output / "base"), "--adapter", str(output / "adapter"),
                            "--output", str(output / "comparison.json")], check=True)
            (output / "performance.json").write_text(json.dumps({
                "base": performance(output / "base"), "adapter": performance(output / "adapter"),
                "pair_wall_seconds": time.monotonic() - started}, indent=2) + "\n")
            (output / "run-status.json").write_text(json.dumps({"status": "complete", "suite": args.suite,
                                                                "server_owned_by_runner": True}, indent=2) + "\n")
        except BaseException as error:
            (output / "run-status.json").write_text(json.dumps({"status": "invalid_or_incomplete",
                                                                "reason": str(error)}, indent=2) + "\n")
            raise
        finally:
            if server.poll() is None:
                os.killpg(server.pid, signal.SIGINT)
                try:
                    server.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(server.pid, signal.SIGTERM)
                    server.wait(timeout=10)


if __name__ == "__main__":
    main()
