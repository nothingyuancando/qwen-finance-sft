"""Mix old capability retention with verified v3 training; stratify mixed validation."""
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from export_execution_sft import verify_observable_action
from merge_execution_sft import combine, read_rows


def main():
    from mlx_lm.tuner.datasets import ChatDataset
    from transformers import AutoTokenizer

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--original", type=Path, required=True)
    p.add_argument("--new", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--max-tokens", type=int, default=6144)
    p.add_argument("--filter-unobservable", action="store_true")
    args = p.parse_args()
    if args.output.exists():
        raise ValueError("Choose a new output directory")
    base = read_rows(args.original / "train.jsonl")
    extra = read_rows(args.new / "train.jsonl")
    valid = read_rows(args.original / "valid.jsonl") + read_rows(args.new / "valid.jsonl")
    exclusions = []
    original_rows = len(base)
    def grounded(rows, source):
        kept = []
        for row in rows:
            try:
                verify_observable_action(row)
            except ValueError as error:
                if not args.filter_unobservable:
                    raise
                exclusions.append({"source": source, "episode": row["_meta"]["episode"], "reason": str(error)})
                continue
            kept.append(row)
        return kept
    base, extra, valid = grounded(base, "original"), grounded(extra, "new"), grounded(valid, "validation")
    # Viewed evaluation requests are excluded; these suites are now regression only.
    root = Path(__file__).resolve().parents[2]
    forbidden = set()
    for f in [root / "benchmarks/quantpilot-transfer-v1/task-manifest.json",
              root / "finetune/outputs/execution-v2-frozen-03/task-manifest.json"]:
        if f.exists():
            forbidden.update(t["user"] for t in json.loads(f.read_text()) if t["split"] != "train")
    train, duplicates = combine(base, extra, valid, forbidden)
    rng = random.Random(20261202)
    rng.shuffle(train)
    families = defaultdict(list)
    for row in valid:
        families[row["_meta"]["kind"]].append(row)
    for rows in families.values():
        rng.shuffle(rows)
    mixed_valid = []
    while any(families.values()):
        for name in sorted(families):
            if families[name]:
                mixed_valid.append(families[name].pop())
    tokenizer = AutoTokenizer.from_pretrained("models/Qwen3-8B-4bit", local_files_only=True)
    lengths = []
    for row in train + mixed_valid:
        tokens, offset = ChatDataset([row], tokenizer, mask_prompt=True).process(row)
        if not 0 < offset < len(tokens) <= args.max_tokens:
            raise ValueError("Never truncate complete tool histories")
        lengths.append(len(tokens))
    args.output.mkdir(parents=True)
    for split, rows in [("train", train), ("valid", mixed_valid)]:
        (args.output / f"{split}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    from collections import Counter
    report = {"rows": {"train": len(train), "valid": len(mixed_valid)},
              "training_kinds": dict(Counter(r["_meta"]["kind"] for r in train)),
              "validation_kinds": dict(Counter(r["_meta"]["kind"] for r in mixed_valid)),
              "old_training_rows_retained": len(base), "new_training_rows": len(train) - len(base),
              "original_training_source_rows": original_rows, "grounding_exclusions": exclusions,
              "duplicates_in_merge": duplicates, "max_tokens": max(lengths),
              "suggested_max_seq_length": max(3072, ((max(lengths) + 255) // 256) * 256),
              "validation_prefix_kinds_diagnostic": sorted({r["_meta"]["kind"] for r in mixed_valid[:16]}),
              "split_by_task": True, "history_errors_masked": True,
              "limitations": ["Synthetic expert trajectories", "Transfer16 is development regression after curriculum design",
                              "No new efficacy claim before training; next acceptance must be separately authored"]}
    (args.output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
