"""Paired validation analysis; preserves all original scoring artifacts."""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from diagnose_parser_compatibility import diagnose


def analyze(before_dir, after_dir, aliases, train_data):
    bs = json.loads((before_dir / "summary.json").read_text())
    ts = json.loads((after_dir / "summary.json").read_text())
    for key in ["test_sha256", "selected_sha256", "model", "settings"]:
        if bs[key] != ts[key]:
            raise ValueError(f"Unpaired evaluation: {key}")
    if bs["smoke_subset"] or ts["smoke_subset"]:
        raise ValueError("Use the full validation set, not smoke subsets")
    before = [json.loads(x) for x in (before_dir / "predictions.jsonl").read_text().splitlines()]
    after = [json.loads(x) for x in (after_dir / "predictions.jsonl").read_text().splitlines()]
    if len(before) != len(after):
        raise ValueError("Different row counts")
    train = [json.loads(x) for x in train_data.read_text().splitlines()]
    train_queries = {r["_meta"]["query_sha256"] for r in train}
    train_families = {r["_meta"]["family"] for r in train}
    overlap = {"exact_query": 0, "family": 0}
    groups = defaultdict(list)
    transitions = Counter()
    examples = []
    compatibility = [0, 0]
    for b, a in zip(before, after, strict=True):
        if b["meta"]["query_sha256"] != a["meta"]["query_sha256"]:
            raise ValueError("Different query order")
        expected = a["expected"]["tool_calls"][0]["function"]["arguments"]
        overlap["exact_query"] += a["meta"]["query_sha256"] in train_queries
        overlap["family"] += a["meta"]["family"] in train_families
        names = ["overall", f"intent:{a['meta']['intent']}"]
        if (expected["timeRange"] or {}).get("unit") == "date_range":
            names.append("explicit_date_range")
        if expected["broadUniverse"]:
            names.append("universe_selection")
        for name in names:
            groups[name].append((b, a))
        bc, ac = b["scores"]["correct"], a["scores"]["correct"]
        transitions[f"{int(bc)}->{int(ac)}"] += 1
        compatibility[0] += diagnose(b, aliases)["compatible_correct"]
        compatibility[1] += diagnose(a, aliases)["compatible_correct"]
        if bc != ac or not ac:
            examples.append({"query": a["meta"]["query"], "before_correct": bc, "after_correct": ac,
                             "failed_fields_after": [k for k, v in a["scores"].items() if not v]})
    results = {}
    for name, pairs in groups.items():
        metrics = {}
        for key in pairs[0][0]["scores"]:
            b = sum(x["scores"].get(key, False) for x, _ in pairs)
            a = sum(x["scores"].get(key, False) for _, x in pairs)
            metrics[key] = {"before_count": b, "after_count": a,
                            "delta_pp": round((a-b) / len(pairs) * 100, 3)}
        results[name] = {"n": len(pairs), "metrics": metrics}
    return {"scope": "Paired synthetic validation, not independent production performance",
            "before_adapter": bs["adapter"], "after_adapter": ts["adapter"],
            "before_adapter_sha256": bs["adapter_sha256"], "after_adapter_sha256": ts["adapter_sha256"],
            "strict_transitions": dict(transitions), "groups": results,
            "compatible_correct_counts": compatibility, "exact_training_overlap": overlap,
            "limitations": ["Zero exact overlap does not exclude semantic/template similarity",
                            "Repeated slot variants are correlated; do not treat all rows as independent",
                            "Single seed; no statistical significance or unique causal attribution"],
            "cases_to_review": examples}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--before", type=Path, required=True)
    p.add_argument("--after", type=Path, required=True)
    p.add_argument("--train-data", type=Path, default=Path("data/processed/quantpilot-parser-v3/train.jsonl"))
    p.add_argument("--aliases", type=Path, default=Path("../datasets/contracts/diagnostic-aliases.json"))
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    report = analyze(args.before, args.after, json.loads(args.aliases.read_text())["aliases"], args.train_data)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    for name in ["overall", "explicit_date_range", "universe_selection"]:
        if name in report["groups"]:
            print(name, json.dumps(report["groups"][name], ensure_ascii=False))
    print("Transitions", report["strict_transitions"], "Overlap", report["exact_training_overlap"])


if __name__ == "__main__":
    main()
