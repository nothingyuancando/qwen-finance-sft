"""Compare v3 against a recorded adapter only after matching task/input/runtime identities."""
import argparse
import json
from pathlib import Path

from compare_execution_runs import load_run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--current", required=True, type=Path, help="New paired evaluation root")
    parser.add_argument("--old-base", required=True, type=Path)
    parser.add_argument("--old-adapter", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    runs = {"base": load_run(args.current / "base"), "v3": load_run(args.current / "adapter"),
            "old_base": load_run(args.old_base), "v2": load_run(args.old_adapter)}
    reference = runs["base"]
    for name, run in runs.items():
        if (run[2] != reference[2] or run[3]["sourceHashes"] != reference[3]["sourceHashes"]
                or run[3]["taskManifestSha256"] != reference[3]["taskManifestSha256"]):
            raise ValueError(f"Cannot reuse historical results with changed input/runtime: {name}")
    old_baseline = runs["old_base"][1]
    baseline_stable = all(r["passed"] == old_baseline[i]["passed"] for i, r in reference[1].items())
    old, new = runs["v2"][1], runs["v3"][1]
    fixes = [i for i in old if not old[i]["passed"] and new[i]["passed"]]
    regressions = [i for i in old if old[i]["passed"] and not new[i]["passed"]]
    report = {"historical_input_and_runtime_match": True, "baseline_case_outcomes_reproduced": baseline_stable,
              "total": len(new), "passed": {name: run[0]["passed"] for name, run in runs.items()},
              "v2_to_v3_fixed": fixes, "v2_to_v3_regressed": regressions,
              "case_results": [{"id": i, "kind": old[i]["kind"], "base": reference[1][i]["passed"],
                                "v2": old[i]["passed"], "v3": new[i]["passed"]} for i in old],
              "scope": "Historical/development regression; these tasks informed the v3 curriculum, not fresh acceptance.",
              "historical_adapter_results_reused": True}
    with args.output.open("x") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
