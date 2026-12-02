"""Combine verified execution training data while preserving the frozen validation bytes."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import jsonschema


def digest(data):
    return hashlib.sha256(data).hexdigest()


def key(row, target=True):
    messages = row["messages"] if target else row["messages"][:-1]
    return digest(json.dumps({"messages": messages, "tools": row["tools"]},
                             sort_keys=True, ensure_ascii=False).encode())


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def combine(base_rows, extra_rows, validation_rows, forbidden_users):
    training = []
    seen = set()
    duplicate_count = 0
    actions_by_input = {}
    validation_inputs = {key(row, target=False) for row in validation_rows}
    validation_episodes = {row["_meta"]["episode"] for row in validation_rows}
    for origin, rows in [("original", base_rows), ("expansion", extra_rows)]:
        for i, row in enumerate(rows, 1):
            meta = row["_meta"]
            if (meta["split"] != "train" or meta["injected_fault_supervised"]
                    or meta["episode"] in validation_episodes
                    or "holdout" in meta["episode"] or "-dev-" in meta["episode"]):
                raise ValueError("Evaluation episode or injected fault found in training")
            if key(row, target=False) in validation_inputs:
                raise ValueError("Frozen validation input overlaps training")
            if any(m["role"] == "user" and m["content"] in forbidden_users for m in row["messages"]):
                raise ValueError("Frozen evaluation request found in training")
            target = row["messages"][-1]
            if target["role"] != "assistant" or len(target["tool_calls"]) != 1:
                raise ValueError("Missing single final action target")
            call = target["tool_calls"][0]["function"]
            schemas = {t["function"]["name"]: t["function"]["parameters"] for t in row["tools"]}
            jsonschema.validate(call["arguments"], schemas[call["name"]])
            prompt_key = key(row, target=False)
            action_key = json.dumps(call, sort_keys=True, ensure_ascii=False)
            if prompt_key in actions_by_input and actions_by_input[prompt_key] != action_key:
                raise ValueError("Conflicting action labels for the same complete input")
            actions_by_input[prompt_key] = action_key
            row_key = key(row)
            if row_key in seen:
                duplicate_count += 1
                continue
            seen.add(row_key)
            meta["merge_origin"] = {"dataset": origin, "line": i}
            training.append(row)
    return training, duplicate_count


def main():
    from mlx_lm.tuner.datasets import ChatDataset
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--extra", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frozen-manifest", type=Path, required=True)
    parser.add_argument("--model", default="models/Qwen3-8B-4bit")
    parser.add_argument("--max-tokens", type=int, default=4096)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Preserve existing dataset; choose a new output")
    if read_rows(args.extra / "valid.jsonl"):
        raise ValueError("Expansion must be training-only")
    validation = read_rows(args.base / "valid.jsonl")
    frozen_tasks = json.loads(args.frozen_manifest.read_text())
    forbidden_users = {t["user"] for t in frozen_tasks if t["split"] != "train"}
    train, duplicates = combine(read_rows(args.base / "train.jsonl"),
                                read_rows(args.extra / "train.jsonl"), validation, forbidden_users)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    lengths = []
    for row in train + validation:
        tokens, offset = ChatDataset([row], tokenizer, mask_prompt=True).process(row)
        if not 0 < offset < len(tokens) <= args.max_tokens:
            raise ValueError("Mask or length check failed; never silently truncate")
        lengths.append(len(tokens))
    train_bytes = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in train).encode()
    valid_bytes = (args.base / "valid.jsonl").read_bytes()
    report = {"rows": {"train": len(train), "valid": len(validation)},
              "training_episodes": len({r["_meta"]["episode"] for r in train}),
              "new_rows": sum(r["_meta"]["merge_origin"]["dataset"] == "expansion" for r in train),
              "duplicates_removed_in_merge": duplicates, "tokens_min": min(lengths),
              "tokens_max": max(lengths), "mask_prompt_checked": True,
              "valid_bytes_preserved": True, "dev_holdout_in_training": False,
              "kind_counts": dict(Counter(r["_meta"]["kind"] for r in train)),
              "dataset_sha256": {"train.jsonl": digest(train_bytes), "valid.jsonl": digest(valid_bytes)},
              "source_sha256": {"base_train": digest((args.base / "train.jsonl").read_bytes()),
                                "extra_train": digest((args.extra / "train.jsonl").read_bytes()),
                                "frozen_manifest": digest(args.frozen_manifest.read_bytes())},
              "limitations": ["Authored synthetic fixtures and deterministic expert labels",
                              "Expansion increases coverage within six existing task families",
                              "Same families across splits; no broad production efficacy claim",
                              "No execution model has been trained by this preparation step"]}
    args.output.mkdir(parents=True)
    (args.output / "train.jsonl").write_bytes(train_bytes)
    (args.output / "valid.jsonl").write_bytes(valid_bytes)
    (args.output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    review = ["# 扩充数据审核", "", "合成业务场景，标签经真实工具执行与产物检查；必须 mask_prompt: true。", ""]
    for i, row in enumerate(train, 1):
        meta = row["_meta"]
        function = row["messages"][-1]["tool_calls"][0]["function"]
        review += [f"## train:{i} — {meta['episode']}", "", "- [ ] 动作与完整输入、真实工具回包一致。",
                   meta.get("action_reason", "结合任务请求与回包检查此动作。"), "",
                   "```json", json.dumps(function, ensure_ascii=False, indent=2), "```", ""]
    (args.output / "审核清单.md").write_text("\n".join(review))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
