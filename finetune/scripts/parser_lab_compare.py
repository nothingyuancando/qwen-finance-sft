"""Compare completed parser evaluations under matched data and generation settings."""

import argparse
import csv
import json
import math
from pathlib import Path


def wilson(successes, total):
    # Descriptive interval only: paired synthetic cases are not independent user traffic.
    z = 1.96
    p = successes / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    radius = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return [center - radius, center + radius]


def compare(directories):
    runs = []
    identity = None
    for directory in map(Path, directories):
        summary = json.loads((directory / "summary.json").read_text())
        rows = [json.loads(s) for s in (directory / "predictions.jsonl").read_text().splitlines()]
        current = (summary["data_sha256"], summary["settings"], summary["production_source_sha256"])
        if identity is not None and current != identity:
            raise ValueError("Data, runtime or generation budget differs; compare separately")
        if not rows or len(rows) != summary["n"]:
            raise ValueError("Incomplete predictions")
        if runs and [(r["query"], r["gold"]) for r in rows] != [
            (r["query"], r["gold"]) for r in runs[0][2]
        ]:
            raise ValueError("Paired queries or annotations differ")
        identity = current
        runs.append((directory, summary, rows))
    if len(runs) < 2:
        raise ValueError("At least two completed evaluations required; first is reference")
    metrics, changes = [], []
    reference = runs[0][2]
    for directory, summary, rows in runs:
        fixed, regressed = [], []
        for before, after in zip(reference, rows, strict=True):
            a, b = before["greedy"]["correct"], after["greedy"]["correct"]
            if a != b:
                (fixed if b else regressed).append(after["query"])
        keys = [
            "greedy_exact",
            "format_valid",
            "literal_safe",
            "wrongly_accepted",
            "target_micro_f1",
            "focus_macro_f1",
            "greedy_truncation_rate",
            "mean_greedy_output_tokens",
            "warm_median_seconds",
            "mlx_peak_memory_bytes",
        ]
        record = {
            "run": str(directory),
            "n": summary["n"],
            **{k: summary[k] for k in keys},
            "fixed": len(fixed),
            "regressed": len(regressed),
        }
        metrics.append(record)
        successes = sum(r["greedy"]["correct"] for r in rows)
        changes.append(
            {
                "run": str(directory),
                "fixed_queries": fixed,
                "regressed_queries": regressed,
                "exact_wilson_95_descriptive": wilson(successes, len(rows)),
                "field_accuracy": summary["field_accuracy"],
                "by_difficulty": summary["by_difficulty"],
                "stochastic_pass_at_k": summary.get("stochastic_pass_at_k"),
            }
        )
    return {
        "reference": str(runs[0][0]),
        "metrics": metrics,
        "changes": changes,
        "scope": "Matched synthetic parser tasks. Intervals are descriptive; paired cases are not independent production observations.",
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    result = compare(args.runs)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "comparison.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    )
    with (args.output / "metrics.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(result["metrics"][0]))
        writer.writeheader()
        writer.writerows(result["metrics"])
    print(json.dumps(result["metrics"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
