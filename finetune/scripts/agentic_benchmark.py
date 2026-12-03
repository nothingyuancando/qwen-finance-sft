"""Shared finance evaluation metrics and production runtime fingerprints."""

import hashlib
import statistics
from pathlib import Path


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def runtime_hashes(quantpilot):
    paths = {}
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
