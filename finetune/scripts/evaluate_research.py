"""Frozen-test evaluation for public research-v1 data; not an Agent E2E benchmark."""

import argparse
import hashlib
import json
import math
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def clean(text):
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def number(text):
    text = clean(str(text)).strip().lower()
    if text in ("yes", "no"):
        return text
    if not re.fullmatch(
        r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+|\d*\.\d+)(?:\.\d+)?(?:e[+-]?\d+)?%?", text
    ):
        raise ValueError("not a standalone numeric answer")
    value = float(text.rstrip("%").replace(",", ""))
    if not math.isfinite(value):
        raise ValueError("nonfinite answer")
    return value / 100 if text.endswith("%") else value


def calls(text):
    blocks = re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", clean(text), re.DOTALL)
    if not blocks:
        raise ValueError("missing tool_call blocks")
    result = []
    for block in blocks:
        obj = json.loads(block)
        name = obj["name"]
        args = obj["arguments"]
        if isinstance(args, str):
            args = json.loads(args)
        if not isinstance(name, str) or not isinstance(args, dict):
            raise TypeError("invalid tool call")
        result.append({"name": name, "arguments": args})
    remaining = re.sub(r"<tool_call>.*?</tool_call>", "", clean(text), flags=re.DOTALL).strip()
    if remaining:
        raise ValueError("unexpected text outside tool calls")
    return result


def canonical(items):
    return Counter(
        json.dumps(x, sort_keys=True, ensure_ascii=False, allow_nan=False) for x in items
    )


def score(row, response, rtol, atol):
    target = row["messages"][-1]
    if row["_meta"]["source"] == "quantpilot_template_synthetic":
        import jsonschema

        metrics = dict.fromkeys([
            "format_valid", "targets_correct", "time_correct", "focus_correct",
            "output_correct", "universe_correct", "correct",
        ], False)
        gold = target["tool_calls"][0]["function"]["arguments"]
        try:
            actual_calls = calls(response)
            if len(actual_calls) != 1 or actual_calls[0]["name"] != "emit_query_rewrite_semantics":
                return "quantpilot_parser_synthetic", metrics
            actual = actual_calls[0]["arguments"]
            jsonschema.validate(actual, row["tools"][0]["function"]["parameters"])
            metrics.update(
                format_valid=True,
                targets_correct=actual["targetCandidates"] == gold["targetCandidates"],
                time_correct=actual["timeRange"] == gold["timeRange"],
                focus_correct=actual["analysisFocusId"] == gold["analysisFocusId"],
                output_correct=all(actual[k] == gold[k] for k in ["outputIntent", "answerOnlyEvidence"]),
                universe_correct=all(actual[k] == gold[k] for k in ["broadUniverse", "broadUniverseEvidence"]),
                correct={k: v for k, v in actual.items() if k != "confidence"}
                == {k: v for k, v in gold.items() if k != "confidence"},
            )
        except (ValueError, KeyError, TypeError, jsonschema.ValidationError):
            pass
        return "quantpilot_parser_synthetic", metrics
    if row["_meta"]["source"] == "convfinqa":
        try:
            actual, expected = number(response), number(target["content"])
            correct = (
                actual == expected
                if isinstance(expected, str) or isinstance(actual, str)
                else math.isclose(actual, expected, rel_tol=rtol, abs_tol=atol)
            )
            return "convfinqa_numeric", {"format_valid": True, "correct": correct}
        except ValueError:
            return "convfinqa_numeric", {"format_valid": False, "correct": False}
    expected = target.get("tool_calls")
    if not expected:
        # Abstaining from tools is measurable; free-text correctness requires review.
        return "toolace_no_call", {
            "no_tool_call": bool(clean(response)) and "<tool_call>" not in response,
            "text_exact_match": clean(response) == target["content"].strip(),
        }
    gold = [t["function"] for t in expected]
    try:
        actual = calls(response)
        return "toolace_call", {
            "format_valid": True,
            "tool_names_correct": Counter(x["name"] for x in actual)
            == Counter(x["name"] for x in gold),
            "correct": canonical(actual) == canonical(gold),
        }
    except (ValueError, KeyError, TypeError):
        return "toolace_call", {
            "format_valid": False,
            "tool_names_correct": False,
            "correct": False,
        }


def summary(results):
    groups = defaultdict(list)
    for row in results:
        groups[row["category"]].append(row)
    output = {}
    for category, rows in groups.items():
        keys = set().union(*(r["scores"] for r in rows))
        output[category] = {
            "n": len(rows),
            "errors": sum("error" in r for r in rows),
            **{
                key: sum(bool(r["scores"].get(key)) for r in rows) / len(rows)
                for key in sorted(keys)
            },
        }
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/processed/research-v1/test.jsonl")
    parser.add_argument("--model", default="models/Qwen3-4B-4bit")
    parser.add_argument("--adapter")
    parser.add_argument("--compare-adapter")
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--limit-per-source",
        type=int,
        default=0,
        help="0 = full test; positive = smoke subset, never final metrics",
    )
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--rtol", type=float, default=1e-4)
    parser.add_argument("--atol", type=float, default=1e-6)
    args = parser.parse_args()
    if args.limit_per_source < 0 or args.max_tokens < 1 or args.rtol < 0 or args.atol < 0:
        parser.error("invalid limit, token budget or tolerance")
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    if args.compare_adapter:
        if args.adapter:
            parser.error("choose --adapter or --compare-adapter")
        common = [
            "--data",
            args.data,
            "--model",
            args.model,
            "--limit-per-source",
            str(args.limit_per_source),
            "--max-tokens",
            str(args.max_tokens),
            "--rtol",
            str(args.rtol),
            "--atol",
            str(args.atol),
        ]
        for variant in ("base", "adapter"):
            command = [sys.executable, __file__, *common, "--output", str(out / variant)]
            if variant == "adapter":
                command.extend(["--adapter", args.compare_adapter])
            subprocess.run(command, check=True)
        base = json.loads((out / "base/summary.json").read_text())
        tuned = json.loads((out / "adapter/summary.json").read_text())
        if (
            base["test_sha256"] != tuned["test_sha256"]
            or base["selected_sha256"] != tuned["selected_sha256"]
        ):
            raise ValueError("test data changed between variants")
        delta = {}
        for category, metrics in base["metrics"].items():
            delta[category] = {
                key: round((tuned["metrics"][category][key] - value) * 100, 3)
                for key, value in metrics.items()
                if key not in ("n", "errors")
            }
        report = {"base": base, "adapter": tuned, "delta_percentage_points": delta}
        (out / "comparison.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n"
        )
        print(json.dumps(delta, ensure_ascii=False, indent=2))
        return
    import mlx.core as mx
    from mlx_lm import generate, load
    from mlx_lm.sample_utils import make_sampler

    rows = [json.loads(line) for line in Path(args.data).read_text().splitlines() if line.strip()]
    selected, counts = [], Counter()
    for row in rows:
        source = row["_meta"]["source"]
        if source not in ("toolace", "convfinqa", "quantpilot_template_synthetic"):
            raise ValueError(f"Unsupported source: {source}")
        if not args.limit_per_source or counts[source] < args.limit_per_source:
            selected.append(row)
            counts[source] += 1
    if not selected:
        raise ValueError("empty test data")
    test_hash = sha(args.data)
    selected_hash = hashlib.sha256(json.dumps(selected, sort_keys=True).encode()).hexdigest()
    adapter_hash = sha(Path(args.adapter) / "adapters.safetensors") if args.adapter else None
    model, tokenizer = load(args.model, adapter_path=args.adapter)
    results = []
    with (out / "predictions.jsonl").open("w") as handle:
        for index, row in enumerate(selected):
            category, empty_scores = score(row, "", args.rtol, args.atol)
            result = {
                "index": index,
                "meta": row["_meta"],
                "expected": row["messages"][-1],
                "category": category,
            }
            start = time.perf_counter()
            try:
                prompt = tokenizer.apply_chat_template(
                    row["messages"][:-1],
                    tools=row.get("tools"),
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                response = generate(
                    model,
                    tokenizer,
                    prompt=prompt,
                    max_tokens=args.max_tokens,
                    sampler=make_sampler(temp=0),
                    verbose=False,
                )
                category, scores = score(row, response, args.rtol, args.atol)
                result.update(
                    response=response,
                    scores=scores,
                    generated_tokens_estimate=len(
                        tokenizer.encode(response, add_special_tokens=False)
                    ),
                )
            except Exception as exc:  # noqa: BLE001 - preserve per-case failures in denominator
                result.update(
                    error=f"{type(exc).__name__}: {exc}", scores={k: False for k in empty_scores}
                )
            result["elapsed_seconds"] = round(time.perf_counter() - start, 3)
            results.append(result)
            handle.write(json.dumps(result, ensure_ascii=False) + "\n")
            handle.flush()
            print(f"{index + 1}/{len(selected)} {category}: {result['scores']}", flush=True)
    report = {
        "test_sha256": test_hash,
        "selected_sha256": selected_hash,
        "model": args.model,
        "adapter": args.adapter,
        "adapter_sha256": adapter_hash,
        "settings": {
            "temperature": 0,
            "enable_thinking": False,
            "max_tokens": args.max_tokens,
            "rtol": args.rtol,
            "atol": args.atol,
        },
        "smoke_subset": bool(args.limit_per_source),
        "metrics": summary(results),
        "peak_memory_gb": mx.get_peak_memory() / 1e9,
        "scope": (
            "Template-synthetic QuantPilot parser development evaluation; strict field matching except confidence. "
            "Not independent generalization, calibrated confidence, or QuantPilot E2E."
            if "quantpilot_template_synthetic" in counts else
            "Public-data first-decision and gold-history numeric evaluation; not QuantPilot E2E."
        ) + " Tool calls are not executed. Latency includes prefill, excludes loading; first request is cold.",
    }
    (out / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report["metrics"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
