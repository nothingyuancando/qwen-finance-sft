"""Compact adapter prompt; preserve all semantic labels, source schema, and split identities."""

import copy
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from parser_lab.acceptance import cases
from parser_lab.environment import Contract
from parser_lab.protocol import SYSTEM, NonThinkingTokenizer, messages
from parser_lab.rewards import grade


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def render_target(row):
    f = row["messages"][-1]["tool_calls"][0]["function"]
    return (
        "<tool_call>\n"
        + json.dumps({"name": f["name"], "arguments": f["arguments"]}, ensure_ascii=False)
        + "\n</tool_call>"
    )


def stratified(rows, count):
    buckets = {}
    for row in rows:
        buckets.setdefault(row["_meta"]["family"], []).append(row)
    chosen = []
    while len(chosen) < count and any(buckets.values()):
        for key in sorted(buckets):
            if buckets[key] and len(chosen) < count:
                chosen.append(buckets[key].pop(0))
    return chosen


def recovery_context(parent, index, bridge):
    # Neutral malformed state contains no answer copied from the gold annotation.
    bad = {
        "targetCandidates": [],
        "timeRange": None,
        "analysisFocusId": "comprehensive",
        "outputIntent": "dashboard",
        "answerOnlyEvidence": None,
        "broadUniverse": False,
        "broadUniverseEvidence": None,
        "confidence": 0.5,
    }
    if index % 4 == 0:
        del bad["targetCandidates"]
    elif index % 4 == 1:
        bad["timeRange"] = "latest"
    elif index % 4 == 2:
        bad["outputIntent"] = "plain_text"
    else:
        bad["targetCandidates"] = [99]
    rejection = bridge.check(parent, bad)
    if rejection.get("ok"):
        raise ValueError("Production parser unexpectedly accepted injected fault")
    row = copy.deepcopy(parent)
    cid = f"seed-error-{index}"
    row["messages"] = row["messages"][:-1] + [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": cid,
                    "type": "function",
                    "function": {"name": "emit_query_rewrite_semantics", "arguments": bad},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": cid,
            "content": json.dumps({"runtime": rejection}, ensure_ascii=False),
        },
        row["messages"][-1],
    ]
    row["_meta"].update(
        difficulty="recovery",
        injected_fault_supervised=False,
        injected_fault_type=["missing_targets", "time_type", "output_enum", "target_type"][
            index % 4
        ],
        recovery_parent_query_sha256=hashlib.sha256(parent["_meta"]["query"].encode()).hexdigest(),
    )
    return row


def prepare(source, output, quantpilot):
    source, output = Path(source), Path(output)
    if output.exists():
        raise ValueError("Choose a new dataset directory")
    bridge = Contract(quantpilot)
    try:
        c = bridge.snapshot
        tool = c["tool"]
        wire = {
            "type": "function",
            "function": {
                "name": tool["name"],
                "description": tool["description"],
                "parameters": tool["inputSchema"],
            },
        }
        splits, rejected = {}, []
        for split in ["train", "valid"]:
            data = []
            for original in load_rows(source / f"{split}.jsonl"):
                row = copy.deepcopy(original)
                row["_meta"]["source_verbose_tokens"] = row["_meta"].pop("tokens", None)
                reference = row["_meta"]["referenceTime"]
                row["messages"] = messages(row["_meta"]["query"], reference) + [row["messages"][-1]]
                row["tools"] = [wire]
                row["_meta"].update(
                    contract_sha256=c["sourceSha256"], split=split, prompt_variant="compact-v1"
                )
                scored = grade(row, render_target(row))
                if not scored["correct"]:
                    rejected.append(
                        {
                            "split": split,
                            "query": row["_meta"]["query"],
                            "reason": scored["feedback"],
                        }
                    )
                    continue
                runtime = bridge.check(
                    row, row["messages"][-1]["tool_calls"][0]["function"]["arguments"]
                )
                if not runtime.get("ok"):
                    rejected.append(
                        {
                            "split": split,
                            "query": row["_meta"]["query"],
                            "reason": "production_parser_rejected_gold",
                        }
                    )
                    continue
                data.append(row)
            splits[split] = data
        # Families stay in their original split; seed errors are never supervision targets.
        for split, count in [("train", 64), ("valid", 16)]:
            parents = stratified(list(splits[split]), count)
            splits[split].extend(recovery_context(r, i, bridge) for i, r in enumerate(parents))
        for row in splits["train"] + splits["valid"]:
            value = row["messages"][-1]["tool_calls"][0]["function"]["arguments"]
            count = (
                bool(value["timeRange"])
                + bool(value["broadUniverse"])
                + (value["outputIntent"] == "answer")
                + (len(value["targetCandidates"]) > 1)
            )
            row["_meta"].setdefault(
                "difficulty",
                "compound"
                if count >= 2
                else "contrast"
                if value["broadUniverse"] or value["analysisFocusId"] in ["strategy", "backtest"]
                else "basic",
            )
        # Family-disjoint source development split remains development, not unseen acceptance.
        family_train = {r["_meta"]["family"] for r in splits["train"]}
        family_valid = {r["_meta"]["family"] for r in splits["valid"]}
        if family_train & family_valid:
            raise ValueError("Source wording families overlap")
        queries = {r["_meta"]["query"] for rr in splits.values() for r in rr}
        acceptance = []
        for item in cases():
            if item["query"] in queries:
                raise ValueError("Authored acceptance query overlaps development")
            target = {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "type": "function",
                        "function": {
                            "name": "emit_query_rewrite_semantics",
                            "arguments": item["gold"],
                        },
                    }
                ],
            }
            row = {
                "messages": messages(item["query"], "2026-12-03T10:00:00+08:00") + [target],
                "tools": [wire],
                "_meta": {
                    **{k: v for k, v in item.items() if k != "gold"},
                    "source": "quantpilot_template_synthetic",
                    "referenceTime": "2026-12-03T10:00:00+08:00",
                    "contract_sha256": c["sourceSha256"],
                    "split": "acceptance",
                    "annotation_method": "separately_authored_by_same_agent_not_independent_human",
                },
            }
            if not grade(row, render_target(row))["correct"]:
                raise ValueError("Invalid authored acceptance label")
            if not bridge.check(row, item["gold"]).get("ok"):
                raise ValueError("Production parser rejects authored acceptance label")
            if 16 <= len(acceptance) < 22:
                row = recovery_context(row, len(acceptance), bridge)
            acceptance.append(row)
        splits["acceptance"] = acceptance
        # Small, stratified development subset for cheap iterative diagnostics; never final metrics.
        normal = [r for r in splits["valid"] if r["_meta"]["difficulty"] != "recovery"]
        repair = [r for r in splits["valid"] if r["_meta"]["difficulty"] == "recovery"]
        dev = stratified(normal, 48) + repair[:16]
        splits["dev64"] = dev
        normalized = lambda r: re.sub(r"\d+", "<N>", r["_meta"]["query"])
        train_norm = {normalized(r) for r in splits["train"]}
        exact = {r["_meta"]["query"] for r in splits["train"]}
        if any(r["_meta"]["query"] in exact for r in splits["valid"]):
            raise ValueError("Exact train/validation query overlap")
        output.mkdir(parents=True)
        for split, rows in splits.items():
            (output / f"{split}.jsonl").write_text(
                "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
            )
        report = {
            "rows": {s: len(rr) for s, rr in splits.items()},
            "contract_sha256": c["sourceSha256"],
            "prompt_sha256": hashlib.sha256(SYSTEM.encode()).hexdigest(),
            "rejected_labels": rejected,
            "normalized_validation_queries_in_train": sum(
                normalized(r) in train_norm for r in splits["valid"]
            ),
            "train_families": len(family_train),
            "valid_families": len(family_valid),
            "all_retained_labels_checked_by_production_parser": True,
            "recovery_train_rows": sum(
                r["_meta"].get("difficulty") == "recovery" for r in splits["train"]
            ),
            "recovery_validation_rows": sum(
                r["_meta"].get("difficulty") == "recovery" for r in splits["valid"]
            ),
            "acceptance_difficulty": dict(Counter(r["_meta"]["difficulty"] for r in acceptance)),
            "training_difficulty": dict(Counter(r["_meta"]["difficulty"] for r in splits["train"])),
            "intent_distribution": dict(Counter(r["_meta"].get("intent") for r in splits["train"])),
            "files": {s: digest(output / f"{s}.jsonl") for s in splits},
            "limitations": [
                "Synthetic same-domain tasks; no online user logs.",
                "Compact prompt is an adapter; deploy with identical prompt transformation.",
                "Acceptance authored by the same agent, no independent annotator.",
                "Confidence excluded from semantic correctness; not calibrated.",
                "No tokenizer length or capacity claim until preflight/profile.",
                "Historical 8B scores used a different prompt and are not matched model-size evidence.",
            ],
        }
        (output / "manifest.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n"
        )
        return report
    finally:
        bridge.close()


def preflight(rows, tokenizer, maximum):
    from mlx_lm.tuner.datasets import ChatDataset

    tokenizer = NonThinkingTokenizer(tokenizer)
    lengths = []
    for row in rows:
        tokens, offset = ChatDataset([row], tokenizer, mask_prompt=True).process(row)
        if not 0 < offset < len(tokens) <= maximum:
            raise ValueError(
                f"Invalid mask or {len(tokens)} tokens exceeds {maximum}; do not truncate"
            )
        prefix = tokenizer.apply_chat_template(
            row["messages"][:-1],
            tools=row.get("tools"),
            add_generation_prompt=True,
            return_dict=False,
        )
        if tokens[:offset] != prefix:
            raise ValueError("Training/inference assistant prefix mismatch")
        lengths.append(len(tokens))
    return lengths
