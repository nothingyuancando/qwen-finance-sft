"""Greedy business metrics and stochastic pass@k, reported separately."""

import json
import statistics
import time
from pathlib import Path

from parser_lab.algorithms import pass_at_k
from parser_lab.data import digest, load_rows, preflight
from parser_lab.environment import Contract, rollout


def evaluate(model_path, adapter, data, split, output, quantpilot, samples=0, maximum=2048):
    import mlx.core as mx
    from mlx_lm import load

    if split not in ["dev64", "valid", "acceptance"] or samples not in [0, 4, 8]:
        raise ValueError("Choose dev64/valid/acceptance; stochastic samples 0,4,8")
    output = Path(output)
    if output.exists():
        raise ValueError("Choose fresh output directory")
    rows = load_rows(Path(data) / f"{split}.jsonl")
    if not rows:
        raise ValueError("Empty evaluation split")
    output.mkdir(parents=True)
    model, tokenizer = load(str(model_path), adapter_path=str(adapter) if adapter else None)
    model.eval()
    preflight(rows, tokenizer, maximum)
    mx.random.seed(42)
    config = {"max_turns": 2, "max_seq_length": maximum, "max_new_tokens": 384}
    bridge = Contract(quantpilot)
    records = []
    try:
        for index, row in enumerate(rows):
            start = time.monotonic()
            greedy = rollout(model, tokenizer, row, config, bridge, temperature=0)
            elapsed = time.monotonic() - start
            sampled = [rollout(model, tokenizer, row, config, bridge) for _ in range(samples)]
            record = {
                "query": row["_meta"]["query"],
                "family": row["_meta"]["family"],
                "difficulty": row["_meta"].get("difficulty", "unknown"),
                "gold": row["messages"][-1]["tool_calls"][0]["function"]["arguments"],
                "greedy": greedy,
                "greedy_seconds": elapsed,
                "sampled_correct": sum(t["correct"] for t in sampled),
                "sampled_n": samples,
                "sampled": sampled,
            }
            records.append(record)
            with (output / "predictions.jsonl").open("a") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(
                json.dumps({"index": index, "correct": greedy["correct"], "stop": greedy["stop"]}),
                flush=True,
            )
            mx.clear_cache()
    finally:
        bridge.close()
    n = len(records)
    rate = lambda predicate: sum(predicate(r) for r in records) / n
    labels = sorted({r["gold"]["analysisFocusId"] for r in records})
    f1s = []
    tp = fp = fn = 0
    for r in records:
        g = set(r["gold"]["targetCandidates"])
        p = (
            set(r["greedy"]["grade"]["payload"]["targetCandidates"])
            if r["greedy"]["grade"]["format_valid"]
            else set()
        )
        tp += len(g & p)
        fp += len(p - g)
        fn += len(g - p)
    for label in labels:

        def pred(r):
            scored = r["greedy"]["grade"]
            return (
                scored["payload"].get("analysisFocusId")
                if scored["format_valid"]
                else "__INVALID__"
            )

        a = sum(r["gold"]["analysisFocusId"] == label and pred(r) == label for r in records)
        b = sum(r["gold"]["analysisFocusId"] != label and pred(r) == label for r in records)
        c = sum(r["gold"]["analysisFocusId"] == label and pred(r) != label for r in records)
        f1s.append(2 * a / (2 * a + b + c) if 2 * a + b + c else 0)
    report = {
        "model": str(model_path),
        "adapter": str(adapter) if adapter else None,
        "split": split,
        "n": n,
        "data_sha256": digest(Path(data) / f"{split}.jsonl"),
        "adapter_sha256": digest(Path(adapter) / "adapters.safetensors") if adapter else None,
        "production_source_sha256": bridge.snapshot["sourceSha256"],
        "settings": {
            **config,
            "greedy_temperature": 0,
            "sampling_temperature": 1,
            "sampling_seed": 42,
            "samples": samples,
        },
        "greedy_exact": rate(lambda r: r["greedy"]["correct"]),
        "format_valid": rate(lambda r: r["greedy"]["grade"]["format_valid"]),
        "literal_safe": rate(lambda r: r["greedy"]["grade"]["literal_safe"]),
        "production_parser_accepted": rate(lambda r: r["greedy"]["runtime_accepted"]),
        "guarded_accepted": rate(lambda r: r["greedy"]["accepted"]),
        "wrongly_accepted": rate(lambda r: r["greedy"]["accepted"] and not r["greedy"]["correct"]),
        "target_micro_f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0,
        "focus_macro_f1": sum(f1s) / len(f1s),
        "field_accuracy": {
            k: rate(lambda r, k=k: r["greedy"]["grade"]["fields"][k])
            for k in records[0]["greedy"]["grade"]["fields"]
        },
        "greedy_truncation_rate": rate(lambda r: r["greedy"]["truncated"]),
        "mean_greedy_output_tokens": statistics.mean(r["greedy"]["length"] for r in records),
        "warm_median_seconds": statistics.median(r["greedy_seconds"] for r in records[1:])
        if n > 1
        else None,
        "mlx_peak_memory_bytes": mx.get_peak_memory(),
        "scope": "Compact-prompt semantic parsing and pure production parser. No resolver, live market data, Mission or full research.",
        "latency_definition": "Includes prefill, decode and local parser validation; excludes model loading; first request excluded from warm median.",
    }
    if samples:
        report["stochastic_pass_at_k"] = {
            str(k): statistics.mean(pass_at_k(samples, r["sampled_correct"], k) for r in records)
            for k in [1, 4, 8]
            if k <= samples
        }
    report["by_difficulty"] = {}
    for difficulty in sorted({r["difficulty"] for r in records}):
        subset = [r for r in records if r["difficulty"] == difficulty]
        report["by_difficulty"][difficulty] = {
            "n": len(subset),
            "greedy_exact": sum(r["greedy"]["correct"] for r in subset) / len(subset),
        }
        if samples:
            report["by_difficulty"][difficulty]["stochastic_pass_at_k"] = {
                str(k): statistics.mean(pass_at_k(samples, r["sampled_correct"], k) for r in subset)
                for k in [1, 4, 8]
                if k <= samples
            }
    (output / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return report
