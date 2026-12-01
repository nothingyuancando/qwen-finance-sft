"""Conservative public-data SFT preparation; never execute dataset call strings."""

import ast
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "datasets/processed/research-v1"
LIMIT = 2048


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def schema(node):
    if not isinstance(node, dict):
        raise TypeError("invalid_schema")
    out = dict(node)
    out["type"] = {
        "dict": "object",
        "list": "array",
        "int": "integer",
        "float": "number",
        "str": "string",
        "bool": "boolean",
    }.get(out.get("type"), out.get("type"))
    if out.get("type") not in {"object", "array", "integer", "number", "string", "boolean", "null"}:
        raise ValueError("unsupported_schema_type")
    if "properties" in out:
        out["properties"] = {k: schema(v) for k, v in out["properties"].items()}
    if out["type"] == "array":
        if not isinstance(out.get("items"), dict):
            raise ValueError("array_missing_items")
        out["items"] = schema(out["items"])
    if not isinstance(out.get("required", []), list):
        raise TypeError("invalid_required")
    return out


def validate(value, spec):
    types = {
        "object": dict,
        "array": list,
        "string": str,
        "boolean": bool,
        "integer": int,
        "number": (int, float),
        "null": type(None),
    }
    if not isinstance(value, types[spec["type"]]) or (
        isinstance(value, bool) and spec["type"] in {"integer", "number"}
    ):
        raise ValueError("argument_type")
    if "enum" in spec and value not in spec["enum"]:
        raise ValueError("argument_enum")
    if isinstance(value, dict):
        props = spec.get("properties", {})
        if not set(spec.get("required", [])) <= value.keys() or not value.keys() <= props.keys():
            raise ValueError("argument_keys")
        for k, v in value.items():
            validate(v, props[k])
    if isinstance(value, list):
        for v in value:
            validate(v, spec["items"])


def toolace(row):
    raw = row["system"]
    start = raw.index("[{")
    functions, _ = json.JSONDecoder().raw_decode(raw[start:])
    names = {}
    tools = []
    for f in functions:
        original = f["name"]
        alias = (
            (re.sub(r"[^a-zA-Z0-9_]", "_", original).strip("_")[:48] or "function")
            + "_"
            + digest(original)[:6]
        )
        names[original] = alias
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": alias,
                    "description": f.get("description", ""),
                    "parameters": schema(f["parameters"]),
                },
            }
        )
    convo = row["conversations"]
    # Keep only the first decision, avoiding ambiguous multi-tool result alignment.
    if len(convo) < 2 or convo[0]["from"] != "user" or convo[1]["from"] != "assistant":
        raise ValueError("unsupported_first_turn")
    answer = convo[1]["value"].strip()
    assistant = {"role": "assistant", "content": answer}
    if answer.startswith("["):
        replaced = answer
        for original, alias in sorted(names.items(), key=lambda x: -len(x[0])):
            replaced = re.sub(re.escape(original) + r"\s*\(", alias + "(", replaced)
        tree = ast.parse(replaced, mode="eval").body
        if not isinstance(tree, ast.List) or not tree.elts:
            raise ValueError("unsupported_call_syntax")
        calls = []
        specs = {t["function"]["name"]: t["function"]["parameters"] for t in tools}
        for node in tree.elts:
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name) or node.args:
                raise ValueError("unsupported_call_syntax")
            name = node.func.id
            if name not in specs:
                raise ValueError("unknown_tool")
            args = {k.arg: ast.literal_eval(k.value) for k in node.keywords}
            if None in args or len(args) != len(node.keywords):
                raise ValueError("invalid_keywords")
            validate(args, specs[name])
            calls.append({"type": "function", "function": {"name": name, "arguments": args}})
        assistant = {"role": "assistant", "content": "", "tool_calls": calls}
    return {
        "messages": [
            {
                "role": "system",
                "content": "Use the supplied tools when needed. Ask for missing required information. Do not invent tool results.",
            },
            {"role": "user", "content": convo[0]["value"]},
            assistant,
        ],
        "tools": tools,
    }


def main():
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUT}")
    tokenizer = AutoTokenizer.from_pretrained(ROOT / "models/Qwen3-4B-4bit")
    rng = random.Random(42)
    records = {"train": [], "valid": [], "test": []}
    rejected = Counter()
    seen = set()

    def add(sample, source, group, index, split):
        prompt = sample["messages"][:-1]
        key = digest(json.dumps(prompt, ensure_ascii=False, sort_keys=True))
        if key in seen:
            rejected["duplicate_prompt"] += 1
            return
        tokens = tokenizer.apply_chat_template(
            sample["messages"], tools=sample.get("tools"), return_dict=False
        )
        if len(tokens) > LIMIT:
            rejected["over_2048_tokens"] += 1
            return
        seen.add(key)
        sample["_meta"] = {
            "source": source,
            "group": group,
            "source_index": index,
            "tokens": len(tokens),
            "prompt_sha256": key,
        }
        records[split].append(sample)

    raw = json.loads((ROOT / "datasets/raw/tool-use/toolace/data.json").read_text())
    # Group identical initial user requests before splitting; full conversations never cross splits.
    for i, row in enumerate(raw):
        try:
            sample = toolace(row)
            group = digest(sample["messages"][1]["content"].strip())
            bucket = int(group[:8], 16) % 100
            split = "test" if bucket < 10 else "valid" if bucket < 20 else "train"
            add(sample, "toolace", group, i, split)
        except (ValueError, KeyError, TypeError, SyntaxError) as exc:
            rejected["toolace_" + re.sub(r"0x[0-9a-fA-F]+", "ADDRESS", str(exc)).split("\n")[0][:70]] += 1
    conv = ROOT / "datasets/raw/finance/convfinqa/extracted/data"
    dev = json.loads((conv / "dev.json").read_text())
    held_docs = {r["filename"] for r in dev}
    for official in ["dev", "train"]:
        rows = dev if official == "dev" else json.loads((conv / "train.json").read_text())
        for i, row in enumerate(rows):
            doc = row["filename"]
            if official == "train" and doc in held_docs:
                rejected["conv_train_document_overlaps_dev"] += 1
                continue
            bucket = int(digest(doc)[:8], 16) % 10
            split = "test" if official == "dev" else ("valid" if bucket == 0 else "train")
            a = row["annotation"]
            questions = a["dialogue_break"]
            answers = a["exe_ans_list"]
            if len(questions) != len(answers):
                raise ValueError("unaligned ConvFinQA turns")
            context = json.dumps(
                {"pre_text": row["pre_text"], "table": row["table"], "post_text": row["post_text"]},
                ensure_ascii=False,
            )
            messages = [
                {
                    "role": "system",
                    "content": "Answer the financial question from the supplied report. Output only the numeric result (or yes/no). Express ratios as decimals, not percentages.",
                }
            ]
            for turn, (question, answer) in enumerate(zip(questions, answers, strict=True)):
                messages.append(
                    {
                        "role": "user",
                        "content": (context + "\nQuestion: " if turn == 0 else "") + question,
                    }
                )
                messages.append({"role": "assistant", "content": str(answer)})
                add({"messages": messages.copy()}, "convfinqa", doc, f"{i}:{turn}", split)
    # Caps are independent per source; no test sample is selected using model performance.
    caps = {
        "train": {"toolace": 1500, "convfinqa": 500},
        "valid": {"toolace": 100, "convfinqa": 50},
        "test": {"toolace": 100, "convfinqa": 50},
    }
    OUT.mkdir(parents=True)
    report = {
        "seed": 42,
        "max_tokens": LIMIT,
        "rejected": dict(rejected),
        "splits": {},
        "notes": [
            "Public-data pilot, not QuantPilot business validation.",
            "ToolACE uses first decision only; function names are normalized deterministically.",
            "ConvFinQA uses gold prior answers (teacher-forced), not autonomous rollout.",
            "BFCL and xLAM are not read.",
            "ConvFinQA official dev is local test; test_private is unused.",
        ],
    }
    for split, items in records.items():
        rng.shuffle(items)
        counts = Counter()
        selected = []
        for item in items:
            source = item["_meta"]["source"]
            if counts[source] < caps[split][source]:
                selected.append(item)
                counts[source] += 1
        with (OUT / f"{split}.jsonl").open("w") as f:
            for item in selected:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        report["splits"][split] = {
            "eligible": len(items),
            "selected": len(selected),
            "sources": dict(counts),
            "max_tokens": max(x["_meta"]["tokens"] for x in selected),
        }
    (OUT / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
