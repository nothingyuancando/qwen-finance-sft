"""Small frozen-quote financial task environment; production API validator, bounded HTML compiler."""

import copy
import hashlib
import html
import json
import statistics
import subprocess
from decimal import Decimal
from pathlib import Path

import jsonschema

METRICS = {
    "return_pct": "区间涨跌幅",
    "mean_close": "平均收盘价",
    "max_drawdown_pct": "最大回撤幅度",
    "last_close": "末日收盘价",
}
SYSTEM = """你是QuantPilot金融执行Agent，使用工具完成任务，不输出思考或解释。
按需调用quant_api_get取得冻结行情，path=/api/v1/quotes/history/证券代码，query={"limit":6}。平台自动约束任务日期、daily与none复权，必须保留质量警告。
从成功响应取得source_id，再调用calculate_metric(source_id,metric)。metric仅有return_pct、mean_close、max_drawdown_pct、last_close。
使用计算返回的result_id调用render_report(result_id,layout)，layout按用户要求为cards或table。最后调用submit_result，artifacts=["report.html"]。
同轮可并行发出独立调用，但有依赖的参数必须等工具反馈，禁止猜source_id和result_id。收到报错后修正，不能重复无效调用。"""


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def metric_value(payload, metric):
    prices = [Decimal(str(r["close"])) for r in payload["bars"]]
    if len(prices) != 6 or any(not v.is_finite() or v <= 0 for v in prices):
        raise ValueError("Quick pilot requires exactly six finite positive closing prices")
    if metric == "return_pct":
        value = (prices[-1] / prices[0] - 1) * 100
    elif metric == "mean_close":
        value = sum(prices) / len(prices)
    elif metric == "last_close":
        value = prices[-1]
    elif metric == "max_drawdown_pct":
        peak, value = prices[0], Decimal(0)
        for p in prices:
            peak = max(peak, p)
            value = max(value, (peak - p) / peak * 100)
    else:
        raise ValueError("Unknown metric")
    return float(value.quantize(Decimal("0.0001")))


def reference_value(payload, metric):
    # Separate float implementation for task verification, not the Decimal tool implementation.
    p = [float(r["close"]) for r in payload["bars"]]
    if metric == "return_pct":
        result = 100 * (p[-1] - p[0]) / p[0]
    elif metric == "mean_close":
        result = statistics.mean(p)
    elif metric == "last_close":
        result = p[-1]
    else:
        result = max(100 * (max(p[: i + 1]) - x) / max(p[: i + 1]) for i, x in enumerate(p))
    return result


def extra_tools():
    def tool(name, description, properties, required):
        return {
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    "required": required,
                    "additionalProperties": False,
                },
            },
        }

    return [
        tool(
            "calculate_metric",
            "Compute one exact metric from an observed source_id; output 4 decimals. Drawdown is positive peak-to-trough magnitude.",
            {"source_id": {"type": "string"}, "metric": {"type": "string", "enum": list(METRICS)}},
            ["source_id", "metric"],
        ),
        tool(
            "render_report",
            "Compile a verified result_id into a self-contained HTML financial page with source, unit, data table and line chart.",
            {
                "result_id": {"type": "string"},
                "layout": {"type": "string", "enum": ["cards", "table"]},
            },
            ["result_id", "layout"],
        ),
        tool(
            "submit_result",
            "Submit generated report.html for independent verification.",
            {
                "summary": {"type": "string"},
                "artifacts": {"type": "array", "items": {"type": "string"}},
            },
            ["summary", "artifacts"],
        ),
    ]


def close_observation(result, snapshot, source_id, snapshot_sha):
    """Explicit task-specific projection; preserve prices, provenance and quality metadata."""
    payload = snapshot["payload"]
    quality = {}

    def visit(value, path="$"):
        if isinstance(value, dict):
            for key, item in value.items():
                at = path + "." + key
                if key in {
                    "warnings",
                    "issues",
                    "limitations",
                    "missing_fields",
                    "data_quality",
                    "stale",
                }:
                    quality[at] = item
                else:
                    visit(item, at)
        elif isinstance(value, list):
            for i, item in enumerate(value):
                visit(item, f"{path}[{i}]")

    visit(payload)
    omitted = sorted({k for b in payload["bars"] for k in b if k not in {"date", "close"}})
    visible = {
        k: payload[k]
        for k in [
            "symbol",
            "name",
            "market",
            "source",
            "currency",
            "timezone",
            "period",
            "adjustment",
            "as_of",
            "fetched_at",
        ]
        if k in payload
    }
    visible["bars"] = [{"date": b["date"], "close": b["close"]} for b in payload["bars"]]
    return {
        "ok": True,
        "data": {
            **result["data"],
            "source_id": source_id,
            "market_data": visible,
            "quality_metadata": quality,
            "projection": {
                "kind": "close_only_v1",
                "omitted_bar_fields": omitted,
                "omitted_payload_fields": sorted(set(payload) - set(visible) - {"data_quality"}),
                "full_snapshot_sha256": snapshot_sha,
                "full_production_result_in_trace": True,
            },
        },
    }


class ApiBridge:
    def __init__(self, quantpilot):
        self.process = subprocess.Popen(
            [
                "node",
                "--import",
                "tsx",
                str(Path(__file__).with_name("finance_quick_bridge.mts").resolve()),
                str(Path(quantpilot).resolve()),
            ],
            cwd=quantpilot,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
        self.tool = self.request(op="contract")["tool"]

    def request(self, **request):
        self.process.stdin.write(json.dumps(request, ensure_ascii=False) + "\n")
        self.process.stdin.flush()
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError("QuantPilot API bridge exited")
        value = json.loads(line)
        if not value["ok"]:
            raise RuntimeError(value.get("error"))
        return value

    def close(self):
        self.process.stdin.close()
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.process.terminate()
            self.process.wait(timeout=5)


class FinanceEnvironment:
    def __init__(self, quantpilot, directory, manifest, snapshots, alpha=0.02):
        self.directory = Path(directory).resolve()
        self.directory.mkdir(parents=True, exist_ok=False)
        self.tasks = {t["id"]: t for t in json.loads(Path(manifest).read_text())}
        self.snapshots = json.loads(Path(snapshots).read_text())
        self.bridge = ApiBridge(quantpilot)
        self.tools = [self.bridge.tool] + extra_tools()
        self.states, self.alpha = {}, alpha

    def rpc(self, op, rollout, **req):
        if op == "reset":
            if rollout in self.states:
                raise ValueError("Duplicate rollout")
            task = self.tasks[req["task"]]
            path = self.directory / rollout
            path.mkdir()
            s = {
                "task": task,
                "path": path,
                "messages": [
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": task["user"]},
                ],
                "calls": [],
                "sources": {},
                "results": {},
                "rendered": None,
                "terminal": False,
                "scored": False,
                "recoveryError": None,
            }
            self.states[rollout] = s
            if task.get("recovery"):
                result = self._invoke(
                    s, {"name": "quant_api_get", "arguments": {"path": 37}}, seed=True
                )
                if result["ok"]:
                    raise ValueError("Seed fault unexpectedly succeeded")
                s["recoveryError"] = result["error"]["code"]
            return {"ok": True, "messages": copy.deepcopy(s["messages"]), "tools": self.tools}
        s = self.states[rollout]
        if op == "step":
            if s["terminal"] or s["scored"]:
                raise ValueError("Terminal episode")
            result = self._invoke(s, req["call"])
            return {
                "ok": True,
                "result": result,
                "messages": copy.deepcopy(s["messages"]),
                "terminal": s["terminal"],
            }
        if op == "score":
            if s["scored"]:
                raise ValueError("Already scored")
            s["scored"] = True
            task, rendered = s["task"], s["rendered"]
            snapshot = self.snapshots[task["snapshot_id"]]
            expected = reference_value(snapshot["payload"], task["metric"])
            checks = {
                "financial_data_unchanged": digest(s["path"] / "snapshot.json") == s["snapshot_sha"]
                if "snapshot_sha" in s
                else True,
                "data_queried": bool(s["sources"]),
                "terminal_executed": s["terminal"],
                "metric_correct": bool(
                    rendered
                    and rendered["metric"] == task["metric"]
                    and abs(rendered["value"] - expected) <= 0.000051
                ),
                "layout_correct": bool(rendered and rendered["layout"] == task["layout"]),
                "page_valid": False,
                "source_correct": bool(rendered and rendered["source_id"] in s["sources"]),
            }
            if rendered and (s["path"] / "report.html").exists():
                page = (s["path"] / "report.html").read_text()
                checks["page_valid"] = digest(s["path"] / "report.html") == s["page_sha"] and all(
                    v in page
                    for v in [
                        "<!doctype html>",
                        "<svg",
                        "<table",
                        "</html>",
                        html.escape(task["symbol"]),
                        f"{rendered['value']:.4f}",
                        html.escape(rendered["source_id"]),
                    ]
                )
            passed = all(checks.values())
            calls = [c for c in s["calls"] if not c["seed"]]
            errors = sum(not c["result"]["ok"] for c in calls)
            errors += int(req.get("termination_reason") == "invalid_tool_output")
            reward = (
                -1.0
                if not checks["financial_data_unchanged"]
                else (1.0 - self.alpha * min(errors, 3) if passed else 0.0)
            )
            score = {
                "passed": passed,
                "reward": reward,
                "checks": checks,
                "generatedCalls": len(calls),
                "toolErrors": sum(not c["result"]["ok"] for c in calls),
                "modelErrors": errors,
                "recoveryError": s["recoveryError"],
                "scope": "Frozen quote API + exact metric + deterministic HTML compiler; no Next build or full Mission.",
            }
            save(s["path"] / "validation.json", score)
            return score
        raise ValueError(op)

    def _invoke(self, s, call, seed=False):
        name, args = call["name"], call["arguments"]
        raw_result = None
        try:
            tool = next((t for t in self.tools if t["function"]["name"] == name), None)
            if tool is None:
                raise ValueError("Unknown tool")
            if name == "quant_api_get":
                snap = self.snapshots[s["task"]["snapshot_id"]]
                result = self.bridge.request(op="check", arguments=args, snapshot=snap)["result"]
                if result["ok"]:
                    if result["data"]["truncated"] or not result["data"]["assessment"]["usable"]:
                        raise ValueError("Unusable or truncated snapshot")
                    sid = (
                        "source:"
                        + hashlib.sha256(
                            json.dumps(snap["payload"], sort_keys=True).encode()
                        ).hexdigest()[:12]
                    )
                    raw_result = copy.deepcopy(result)
                    s["sources"][sid] = snap
                    save(s["path"] / "snapshot.json", snap["payload"])
                    s["snapshot_sha"] = digest(s["path"] / "snapshot.json")
                    result = close_observation(result, snap, sid, s["snapshot_sha"])
            else:
                jsonschema.validate(args, tool["function"]["parameters"])
                if name == "calculate_metric":
                    if args["source_id"] not in s["sources"]:
                        raise ValueError(
                            "source_id must come from a successful observed API result"
                        )
                    snap = s["sources"][args["source_id"]]
                    value = metric_value(snap["payload"], args["metric"])
                    rid = (
                        "result:"
                        + hashlib.sha256(json.dumps(args, sort_keys=True).encode()).hexdigest()[:12]
                    )
                    record = {
                        **args,
                        "result_id": rid,
                        "value": value,
                        "unit": "%"
                        if args["metric"] in ["return_pct", "max_drawdown_pct"]
                        else snap["payload"].get("currency", "CNY"),
                        "symbol": snap["symbol"],
                        "source": snap["payload"].get("source", "unknown"),
                    }
                    s["results"][rid] = record
                    result = {"ok": True, "data": record}
                elif name == "render_report":
                    if args["result_id"] not in s["results"]:
                        raise ValueError("result_id must come from calculate_metric")
                    record = {**s["results"][args["result_id"]], "layout": args["layout"]}
                    snap = s["sources"][record["source_id"]]
                    s["rendered"] = record
                    render_html(s["path"] / "report.html", record, snap)
                    s["page_sha"] = digest(s["path"] / "report.html")
                    result = {
                        "ok": True,
                        "data": {"artifact": "report.html", "sha256": s["page_sha"]},
                    }
                elif name == "submit_result":
                    if (
                        args["artifacts"] != ["report.html"]
                        or not (s["path"] / "report.html").exists()
                    ):
                        raise ValueError("Submit exactly an existing report.html")
                    task = s["task"]
                    rendered = s["rendered"]
                    expected = reference_value(
                        self.snapshots[task["snapshot_id"]]["payload"], task["metric"]
                    )
                    if (
                        not rendered
                        or rendered["metric"] != task["metric"]
                        or rendered["layout"] != task["layout"]
                        or abs(rendered["value"] - expected) > 0.000051
                    ):
                        raise ValueError(
                            "Candidate metric/layout does not satisfy the user request; reread requirements and repair before resubmitting"
                        )
                    s["terminal"] = True
                    result = {"ok": True, "data": {"submitted": True}}
                else:
                    raise ValueError("Unknown tool")
        except (ValueError, TypeError, KeyError, jsonschema.ValidationError) as e:
            result = {
                "ok": False,
                "error": {"code": "INVALID_FINANCE_ACTION", "message": str(e).split("\n")[0][:350]},
            }
        cid = f"call-{len(s['calls'])}"
        s["calls"].append(
            {
                "call": call,
                "result": result,
                "seed": seed,
                **({"raw_result": raw_result} if raw_result is not None else {}),
            }
        )
        s["messages"] += [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": cid, "type": "function", "function": call}],
            },
            {
                "role": "tool",
                "tool_call_id": cid,
                "content": json.dumps(result, ensure_ascii=False),
            },
        ]
        with (s["path"] / "tools.jsonl").open("a") as f:
            f.write(json.dumps(s["calls"][-1], ensure_ascii=False) + "\n")
        return result

    def close(self):
        self.bridge.close()


def render_html(path, record, snapshot):
    esc = lambda v: html.escape(str(v))
    rows = "".join(
        f"<tr><td>{esc(b['date'])}</td><td>{esc(b['close'])}</td></tr>"
        for b in snapshot["payload"]["bars"]
    )
    prices = [float(b["close"]) for b in snapshot["payload"]["bars"]]
    low, high = min(prices), max(prices)
    points = " ".join(
        f"{i * 60},{100 - 90 * (v - low) / (high - low or 1)}" for i, v in enumerate(prices)
    )
    page = f'''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>{esc(record["symbol"])}</title>
<style>body{{font:16px sans-serif;margin:2rem;max-width:900px}}main{{display:grid;gap:16px}}.cards{{grid-template-columns:repeat(auto-fit,minmax(220px,1fr))}}section{{border:1px solid #ddd;padding:16px}}svg{{width:100%;height:140px}}td{{padding:4px 20px}}</style>
<body><h1>{esc(record["symbol"])} {esc(METRICS[record["metric"]])}</h1><main class="{record["layout"]}"><section><strong>{record["value"]:.4f} {esc(record["unit"])}</strong><p>来源：{esc(record["source"])}</p><p>{esc(record["source_id"])}</p></section>
<section><svg viewBox="0 0 310 110" role="img" aria-label="冻结收盘价"><polyline points="{points}" fill="none" stroke="blue"/></svg><table><thead><tr><th>日期</th><th>收盘价</th></tr></thead><tbody>{rows}</tbody></table></section></main>
<p>冻结快照窗口：{esc(snapshot["start"])} 至 {esc(snapshot["end"])}；仅使用其中六条日线，无复权，不证明历史数据当时可得性。</p>
<pre>{esc(json.dumps(snapshot["payload"].get("data_quality", {}), ensure_ascii=False))}</pre></body></html>'''
    path.write_text(page)


class TrainingEnvironment:
    def __init__(self, config, output):
        from agentic_tools import rollout

        self.rollout = rollout
        self.env = FinanceEnvironment(
            config["quantpilot"],
            output / "episodes",
            config["tasks"],
            config["snapshots"],
            config["error_alpha"],
        )
        self.counter = 0

    def sample(self, model, tokenizer, row, config):
        result = self.rollout(
            model, tokenizer, row, config, self.env, rollout_id=f"rollout-{self.counter:05d}"
        )
        self.counter += 1
        if not result["events"]:
            raise ValueError("Training initial prompt exceeds context cap")
        return result

    def close(self):
        self.env.close()
