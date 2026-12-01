"""Sidecar diagnostics only: never rewrite predictions or strict scores."""
import argparse
import copy
import json
from collections import Counter
from pathlib import Path

import jsonschema
from evaluate_research import calls, sha

EDGE_PUNCTUATION = " \t\r\n。.!！?？,，;；:："


def diagnose(row, aliases):
    query = row["meta"]["query"]
    gold = row["expected"]["tool_calls"][0]["function"]["arguments"]
    strict = bool(row["scores"].get("correct"))
    result = {"query": query, "strict_correct": strict, "compatible_correct": False,
              "changes": [], "review_fields": []}
    try:
        items = calls(row["response"])
        if len(items) != 1 or items[0]["name"] != "emit_query_rewrite_semantics":
            return result
        if not row["scores"].get("format_valid"):
            return result
        actual = copy.deepcopy(items[0]["arguments"])
        expected = copy.deepcopy(gold)
        for obj in [actual, expected]:
            obj.pop("confidence", None)
        for obj in [actual, expected]:
            for key in ["answerOnlyEvidence", "broadUniverseEvidence"]:
                value = obj.get(key)
                if isinstance(value, str) and value in query:
                    obj[key] = value.strip(EDGE_PUNCTUATION)
            if isinstance(obj.get("timeRange"), dict):
                value = obj["timeRange"].get("evidence")
                if isinstance(value, str) and value in query:
                    obj["timeRange"]["evidence"] = value.strip(EDGE_PUNCTUATION)
        if actual == expected and not strict:
            result["changes"].append("evidence_edge_punctuation")
        for obj in [actual, expected]:
            obj["targetCandidates"] = [aliases.get(t, t) if t in query else t
                                       for t in obj["targetCandidates"]]
        result["compatible_correct"] = actual == expected
        if result["compatible_correct"] and not strict and not result["changes"]:
            result["changes"].append("explicit_alias_fixture")
        for key in actual:
            if actual[key] != expected.get(key):
                result["review_fields"].append(key)
        return result
    except (ValueError, KeyError, TypeError, jsonschema.ValidationError):
        return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--predictions", type=Path, required=True)
    p.add_argument("--aliases", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    alias_data = json.loads(args.aliases.read_text())
    rows = [json.loads(x) for x in args.predictions.read_text().splitlines()]
    results = [diagnose(r, alias_data["aliases"]) for r in rows]
    report = {"scope": "Offline compatibility diagnostic, not a replacement score or live resolver",
              "predictions_sha256": sha(args.predictions), "aliases_sha256": sha(args.aliases),
              "n": len(rows), "strict_correct": sum(r["strict_correct"] for r in results),
              "compatible_correct": sum(r["compatible_correct"] for r in results),
              "recovered_reasons": dict(Counter(x for r in results for x in r["changes"])),
              "unresolved_fields": dict(Counter(x for r in results for x in r["review_fields"])),
              "cases": results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in report.items() if k != "cases"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
