"""Export only successful, executed expert actions from verified fixture episodes."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import jsonschema


def verify_observable_action(row):
    """A reference-only identifier must not become a target before it is observed."""
    evidence = "\n".join(m.get("content", "") for m in row["messages"][:-1]
                         if m["role"] in {"user", "tool"})
    function = row["messages"][-1]["tool_calls"][0]["function"]
    args = function["arguments"]
    generic = {"export", "const", "function", ".", "body", "import", "return", "h1", "<h1"}
    if function["name"] == "query_text_file":
        for anchor in args.get("anchors", []):
            if anchor not in generic and anchor not in evidence:
                raise ValueError(f"Unobserved query anchor: {anchor}")
    if function["name"] == "semantic_edit" and args.get("symbol") and args["symbol"] not in evidence:
        raise ValueError(f"Unobserved edit symbol: {args['symbol']}")


def verify_target(row, trace):
    """Tie a label to its complete request and successful real tool invocation."""
    target = row["messages"][-1]["tool_calls"][0]
    index = int(target["id"].removeprefix("label-"))
    requests = [i for i, event in enumerate(trace) if event["type"] == "model_request"]
    start = requests[index]
    end = requests[index + 1] if index + 1 < len(requests) else len(trace)
    segment = trace[start:end]
    request = segment[0]["payload"]
    if request.get("source") != "expert_label":
        raise ValueError("Injected or model-generated action cannot become an expert label")
    messages = []
    for message in request["messages"]:
        if message.get("reasoningContent"):
            raise ValueError("Private reasoning is not training data")
        if message["role"] == "tool":
            messages.append({"role": "tool", "content": message["content"],
                             "tool_call_id": message["toolCallId"]})
        else:
            converted = {"role": message["role"], "content": message.get("content") or ""}
            if message.get("toolCalls"):
                converted["tool_calls"] = [
                    {"id": c["id"], "type": "function", "function": {
                        "name": c["name"], "arguments": json.loads(c["arguments"])}}
                    for c in message["toolCalls"]]
            messages.append(converted)
    if row["messages"][:-1] != messages:
        raise ValueError("Incomplete request history")
    tools = [{"type": "function", "function": {"name": t["name"],
              "description": t["description"], "parameters": t["inputSchema"]}}
             for t in request.get("tools", [])]
    if row["tools"] != tools:
        raise ValueError("Tool schemas differ from captured request")
    function = target["function"]
    emitted = {}
    for event in segment:
        if event["type"] == "model_event" and event["payload"]["type"] == "tool_call_delta":
            payload = event["payload"]
            call = emitted.setdefault(payload.get("index", 0), {"id": "", "name": "", "arguments": ""})
            call["id"] = payload.get("id") or call["id"]
            call["name"] += payload.get("nameDelta", "")
            call["arguments"] += payload.get("argumentsDelta", "")
    emitted_ids = {call["id"] for call in emitted.values()
                   if call["name"] == function["name"]
                   and json.loads(call["arguments"]) == function["arguments"]}
    for event in segment:
        payload = event["payload"]
        if event["type"] != "tool_request":
            continue
        if payload["toolCallId"] not in emitted_ids or payload["name"] != function["name"]:
            continue
        # Production parsers may add defaults; every supplied field must agree.
        if any(payload["input"].get(k) != v for k, v in function["arguments"].items()):
            continue
        if any(e["type"] == "tool_result"
               and e["payload"]["toolCallId"] == payload["toolCallId"]
               and e["payload"]["result"].get("ok") is True for e in segment):
            return payload["toolCallId"]
    raise ValueError("No matching successful real tool execution")


def verify_recovery_evidence(kind, trace):
    expected_errors = {"selector_ambiguity": "SEMANTIC_TARGET_AMBIGUOUS",
                       "export_identity": "SEMANTIC_REPLACEMENT_IDENTITY_MISMATCH",
                       "stale_read": "WORKSPACE_WRITE_CONFLICT",
                       "selector_missing": "SEMANTIC_TARGET_NOT_FOUND"}
    if kind in expected_errors and not any(
        e["type"] == "tool_result" and e["payload"]["result"].get("error", {}).get("code")
        == expected_errors[kind] for e in trace
    ):
        raise ValueError(f"Missing real recovery evidence: {expected_errors[kind]}")
    if kind == "schema_repair":
        witnessed = any(e["type"] == "model_request" and any(
            m["role"] == "tool" and m.get("toolCallId") == "call-1"
            and 'Validation failed for tool "semantic_edit"' in m["content"]
            and "kind: must be equal to one of the allowed values" in m["content"]
            for m in e["payload"]["messages"]) for e in trace)
        if not witnessed:
            raise ValueError("Schema recovery requires an observed real validation error")
    if kind == "edit_recovery" and not any(
        e["type"] == "tool_result" and e["payload"]["result"].get("error", {}).get("code")
        == "WORKSPACE_WRITE_CONFLICT" for e in trace
    ):
        raise ValueError("Edit recovery requires an observed real write conflict")


def main():
    from transformers import AutoTokenizer
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--episodes", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--tokenizer", default="models/Qwen3-8B-4bit")
    p.add_argument("--max-tokens", type=int, default=8192)
    p.add_argument("--historical-unobserved-ok", action="store_true",
                   help="Historical reproduction only; preserve known defective discovery targets")
    args = p.parse_args()
    if args.output.exists():
        raise SystemExit("Output exists; preserve the experiment")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    summary = json.loads((args.episodes / "summary.json").read_text())
    if summary["mode"] != "teacher":
        raise ValueError("Only verified expert episodes may become supervised labels")
    rows = {"train": [], "valid": []}
    rejected = []
    lengths = []
    seen = {"train": set(), "valid": set()}
    duplicates = []
    for episode in summary["results"]:
        directory = args.episodes / episode["id"]
        validation = json.loads((directory / "validation.json").read_text())
        if (not validation["passed"] or not validation["build"]["passed"]
                or not all(validation["checks"].values())
                or ("rendered" in validation and not validation["rendered"])):
            rejected.append({"episode": episode["id"], "reason": "verification_failed"})
            continue
        if not (directory / "boundaries.jsonl").exists():
            raise ValueError("Missing full request/tool trace")
        trace = [json.loads(line) for line in (directory / "boundaries.jsonl").read_text().splitlines()]
        verify_recovery_evidence(episode["kind"], trace)
        for line in (directory / "sft.jsonl").read_text().splitlines():
            row = json.loads(line)
            target = row["messages"][-1]
            assert target["role"] == "assistant" and len(target["tool_calls"]) == 1
            call = target["tool_calls"][0]["function"]
            if not args.historical_unobserved_ok:
                verify_observable_action(row)
            schemas = {t["function"]["name"]: t["function"]["parameters"] for t in row["tools"]}
            jsonschema.validate(call["arguments"], schemas[call["name"]])
            count = len(tokenizer.apply_chat_template(row["messages"], tools=row["tools"], return_dict=False))
            if count > args.max_tokens:
                rejected.append({"episode": episode["id"], "reason": "too_long", "tokens": count})
                continue
            meta = row["_meta"]
            task_path = directory / "task.json"
            if task_path.exists():
                annotation = json.loads(task_path.read_text()).get("annotation")
                if annotation:
                    meta["task_annotation"] = annotation
            meta["action_reason"] = (
                "读取当前源码和真实 SHA，为限定范围的编辑提供证据。" if call["name"] == "query_text_file"
                else "仅替换指定标题，保留声明身份、源码结构与冻结财务内容。"
                if call["name"] == "semantic_edit" and call["arguments"].get("kind") == "typescript_symbol"
                else "按真实读取的行区间原位修改，保留其他规则，不追加多余覆盖。"
                if call["name"] == "semantic_edit" and call["arguments"].get("kind") == "line_range"
                else "按用户要求限定媒体查询范围，保留窄屏、原样式和其他选择器。"
                if call["name"] == "semantic_edit"
                else "提交实际产物作为候选，仍需独立验收。")
            meta["executed_tool_call_id"] = verify_target(row, trace)
            assert not meta["injected_fault_supervised"]
            assert meta["split"] == episode["split"]
            meta["tokens"] = count
            meta["trace_sha256"] = hashlib.sha256((directory / "boundaries.jsonl").read_bytes()).hexdigest()
            meta["verification_sha256"] = hashlib.sha256((directory / "validation.json").read_bytes()).hexdigest()
            key = hashlib.sha256(json.dumps({"messages": row["messages"], "tools": row["tools"]},
                                           sort_keys=True, ensure_ascii=False).encode()).hexdigest()
            if key in seen[meta["split"]]:
                duplicates.append({"episode": episode["id"], "split": meta["split"], "sha256": key})
                continue
            seen[meta["split"]].add(key)
            rows[meta["split"]].append(row)
            lengths.append(count)
    if not lengths:
        raise ValueError("No eligible samples; never publish an empty success claim")
    families = [{r["_meta"]["episode"] for r in rows[s]} for s in ["train", "valid"]]
    assert not families[0] & families[1]
    prompt_hashes = [{hashlib.sha256(json.dumps(
        {"messages": r["messages"][:-1], "tools": r["tools"]},
        sort_keys=True, ensure_ascii=False).encode()).hexdigest() for r in rows[s]}
        for s in ["train", "valid"]]
    if prompt_hashes[0] & prompt_hashes[1]:
        raise ValueError("Exact train/validation prompt overlap")
    args.output.mkdir(parents=True)
    for split, samples in rows.items():
        (args.output / f"{split}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in samples))
    review = ["# 执行 SFT 逐条审核", "", "待人工审核；未启动训练。标签来自确定性专家策略与真实工具执行。",
              "完整输入、工具定义及历史在 JSONL 中。必须 mask_prompt: true，避免监督历史错误。", ""]
    reasons = {"query_text_file": "读取现有源码和真实 SHA，为后续编辑提供证据。",
               "semantic_edit": "按请求修改目标，保持其余源码、财务内容和响应式样式约束。",
               "submit_result": "提交候选，仍需平台独立验收。",
               "apply_dashboard_spec": "执行冻结合同的生产看板编译器。"}
    for split, samples in rows.items():
        for i, row in enumerate(samples, 1):
            meta = row["_meta"]
            target = row["messages"][-1]["tool_calls"][0]["function"]
            evidence = args.episodes.resolve() / meta["episode"]
            review += [f"## {split}:{i} — {meta['episode']}", "",
                       "- [ ] 输入完整、动作合理、实际执行与任务验证通过。",
                       reasons.get(target["name"], "检查动作与输入、工具回包是否一致。"),
                       f"调用 `{meta['executed_tool_call_id']}`；{meta['tokens']} token。",
                       f"[完整轨迹]({evidence / 'boundaries.jsonl'}) · [验证]({evidence / 'validation.json'})", "",
                       "```json", json.dumps(target, ensure_ascii=False, indent=2), "```", ""]
    (args.output / "审核清单.md").write_text("\n".join(review))
    report = {"source": "real production tools and engine, deterministic expert actions in fixture workspaces",
              "episode_summary_sha256": hashlib.sha256((args.episodes / "summary.json").read_bytes()).hexdigest(),
              "rows": {s: len(v) for s, v in rows.items()}, "tokens_min": min(lengths), "tokens_max": max(lengths),
              "kinds": {s: dict(Counter(r["_meta"]["kind"] for r in v)) for s, v in rows.items()},
              "rejected": rejected, "exact_duplicates_removed": duplicates,
              "observation_grounding_enforced": not args.historical_unobserved_ok,
              "limitations": ["Tiny executed seed, not production user distribution",
                              "No efficacy claim for this dataset until trained and evaluated",
                              "Fixture financial data and local commit callback, not full Mission acceptance",
                              "Same tool families across splits; different fixture instances, not broad OOD generalization",
                              "No truncation; inspect lengths and memory before training",
                              "Heldout model episodes are not included in SFT"]}
    (args.output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
