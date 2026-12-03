"""Compare paired, complete real-tool task runs under identical source and inputs."""
import argparse
import json
from pathlib import Path


def load_run(directory):
    summary = json.loads((directory / "summary.json").read_text())
    results = {r["id"]: r for r in summary["results"]}
    if len(results) != summary["n"]:
        raise ValueError("Duplicate or inconsistent result count")
    splits = {r["split"] for r in results.values()}
    if len(splits) != 1 or not splits <= {"dev", "holdout"}:
        raise ValueError("Compare one evaluation split at a time")
    tasks = json.loads((directory / "task-manifest.json").read_text())
    expected = {t["id"] for t in tasks if t["split"] in splits}
    if set(results) != expected:
        raise ValueError("Run is incomplete; wait for all tasks")
    initial_inputs = {}
    for task_id, result in results.items():
        validation = json.loads((directory / task_id / "validation.json").read_text())
        if validation["passed"] != result["passed"]:
            raise ValueError("Task validation differs from summary")
        with (directory / task_id / "boundaries.jsonl").open() as stream:
            request = next(json.loads(line)["payload"] for line in stream
                           if json.loads(line)["type"] == "model_request")
        initial_inputs[task_id] = {"messages": request["messages"], "tools": request["tools"]}
    provenance = json.loads((directory / "provenance.json").read_text())
    return summary, results, initial_inputs, provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--adapter", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    base, before, inputs_before, provenance_before = load_run(args.base)
    adapter, after, inputs_after, provenance_after = load_run(args.adapter)
    if base["mode"] != "base" or adapter["mode"] != "adapter":
        raise ValueError("Expected base vs adapter modes")
    if (inputs_before != inputs_after or set(before) != set(after)
            or provenance_before.get('baseModel') != provenance_after.get('baseModel')
            or provenance_before["sourceHashes"] != provenance_after["sourceHashes"]
            or provenance_before["taskManifestSha256"] != provenance_after["taskManifestSha256"]):
        raise ValueError("Inputs, task manifest or implementation changed; rerun a paired baseline")
    n = len(before)
    fixes = [i for i in before if not before[i]["passed"] and after[i]["passed"]]
    regressions = [i for i in before if before[i]["passed"] and not after[i]["passed"]]
    counts = {"base": sum(r["passed"] for r in before.values()),
              "adapter": sum(r["passed"] for r in after.values())}
    metrics = {name: {"passed": count, "total": n, "failure_rate": 1 - count / n}
               for name, count in counts.items()}
    report = {"scope": base["scope"], "split": next(iter(before.values()))["split"],
              "metrics": metrics, "fixed_tasks": fixes, "regressed_tasks": regressions,
              "pass_rate_delta_pp": (counts["adapter"] - counts["base"]) / n * 100,
              "checks": {name: {"base": sum(r["checks"].get(name, False) for r in before.values()),
                                "adapter": sum(r["checks"].get(name, False) for r in after.values())}
                         for name in next(iter(before.values()))["checks"]},
              "sources": {"base": str(args.base.resolve()), "adapter": str(args.adapter.resolve())}}
    with args.output.open("x") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(f"{'任务':28} {'底座':6} {'微调后':6}")
    for task_id in before:
        print(f"{before[task_id]['kind']:28} "
              f"{'通过' if before[task_id]['passed'] else '失败':6} "
              f"{'通过' if after[task_id]['passed'] else '失败':6}")
    for name, label in [("base", "底座"), ("adapter", "微调后")]:
        print(f"{label}: {counts[name]}/{n} 通过，失败率 {metrics[name]['failure_rate']:.2%}")
    print(f"修复 {len(fixes)} 题，回退 {len(regressions)} 题；"
          f"通过率变化 {report['pass_rate_delta_pp']:+.2f} 个百分点")
    print(f"对比报告：{args.output}")


if __name__ == "__main__":
    main()
