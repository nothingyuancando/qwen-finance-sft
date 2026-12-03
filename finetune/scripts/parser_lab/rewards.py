"""Semantic labels stay private to the grader; runtime feedback never contains gold answers."""

import json
import re

import jsonschema
from evaluate_research import calls

FIELDS = [
    "targetCandidates",
    "timeRange",
    "analysisFocusId",
    "outputIntent",
    "answerOnlyEvidence",
    "broadUniverse",
    "broadUniverseEvidence",
]


def semantic_signature(payload):
    if not isinstance(payload, dict):
        return "__INVALID__"
    return json.dumps({k: payload.get(k) for k in FIELDS}, sort_keys=True, ensure_ascii=False)


def grade(row, text):
    result = {
        "format_valid": False,
        "literal_safe": False,
        "correct": False,
        "fields": {k: False for k in FIELDS},
        "payload": None,
        "feedback": None,
    }
    try:
        emitted = calls(text)
        if len(emitted) != 1 or emitted[0]["name"] != "emit_query_rewrite_semantics":
            raise ValueError("Exactly one emit_query_rewrite_semantics call is required")
        value = emitted[0]["arguments"]
        result["payload"] = value
        jsonschema.validate(value, row["tools"][0]["function"]["parameters"])
        result["format_valid"] = True
        query = row["_meta"]["query"]
        if any(not name for name in value["targetCandidates"]):
            raise ValueError("Empty target names are not valid evidence")
        if value["broadUniverse"] and not value["broadUniverseEvidence"]:
            raise ValueError("Explicit universe evidence required")
        if value["outputIntent"] == "answer" and not re.search(
            r"(不用|不做|不要|不需要|不生成|无需).*(看板|可视化)|只.*(文字|文本|回答)",
            value["answerOnlyEvidence"] or "",
        ):
            raise ValueError("answer requires literal negative-dashboard evidence")
        evidence = list(value["targetCandidates"])
        evidence += [value["answerOnlyEvidence"], value["broadUniverseEvidence"]]
        if value["timeRange"]:
            evidence += [value["timeRange"]["evidence"], value["timeRange"]["label"]]
        if any(v and v not in query for v in evidence):
            raise ValueError("Names/evidence must be copied literally from normalizedQuery")
        if value["outputIntent"] == "dashboard" and value["answerOnlyEvidence"] is not None:
            raise ValueError("dashboard requires null answerOnlyEvidence")
        if not value["broadUniverse"] and value["broadUniverseEvidence"] is not None:
            raise ValueError("broadUniverse=false requires null evidence")
        result["literal_safe"] = True
        expected = row["messages"][-1]["tool_calls"][0]["function"]["arguments"]
        result["fields"] = {k: value[k] == expected[k] for k in FIELDS}
        result["correct"] = all(result["fields"].values())
    except (ValueError, KeyError, TypeError, jsonschema.ValidationError) as e:
        # Validation details contain field/type problems, never expected semantic labels.
        result["feedback"] = str(e).split("\n")[0][:500]
    return result
