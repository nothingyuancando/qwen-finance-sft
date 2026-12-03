"""Source-frozen, two-security finance environment with explicit context projection."""

import copy
import hashlib
import html
import json
import math
import shutil
import subprocess
from decimal import Decimal
from pathlib import Path

import jsonschema
from finance_formal_data import FINANCIAL, MARKET
from finance_quick_env import digest, save

CONTEXT_VERSION = "finance-catalog-v1"
SYSTEM = """你是QuantPilot金融执行Agent。全程使用工具，不解释、不输出思考。
路径规则：财报 /api/v1/fundamentals/financials/{symbol}，行情 /api/v1/quotes/history/{symbol}；{symbol}必须替换为任务symbols中的完整字符串，保留前导0。query严格使用任务financial_query和market_query，别把占位词写进路径。
从成功quant_api_get返回的source_id选取对应symbol与kind；analyze_asset需要同一证券的financial和market来源及指定报告期、指标。两证券分别分析后调用compare_assets，按任务rank_by/order比较；不能猜source_id和analysis_id。
render_dashboard接收compare_id、layout和栏目sections（financial、market、sources、quality四项必须齐全），生成HTML与Next页面。validate_report独立检查，失败根据反馈修复。只有通过后才能submit_result，artifacts=["report.html","app/page.tsx","app/globals.css"]。
上下文catalog仅包含已观察到的真实结果。每轮最多调用一个工具，读取反馈后再行动。缺失指标保持null并说明不足，不把缺失当0。"""


def finite(value):
    if value is None:
        return None
    v = Decimal(str(value))
    return v if v.is_finite() else None


def asset_metrics(finance, market, period, financial_metric, market_metric):
    report = next((r for r in finance["reports"] if str(r["report_date"])[:10] == period), None)
    value = None
    if report:
        if financial_metric == "net_margin":
            revenue, profit = finite(report.get("revenue")), finite(report.get("parent_net_profit"))
            value = (
                profit / revenue * 100
                if revenue is not None and revenue != 0 and profit is not None
                else None
            )
        else:
            value = finite(report.get(financial_metric))
    prices = [finite(b.get("close")) for b in market["bars"]]
    mv = None
    if prices and all(p is not None and p > 0 for p in prices):
        if market_metric == "return_pct":
            mv = (prices[-1] / prices[0] - 1) * 100
        elif market_metric == "mean_close":
            mv = sum(prices) / len(prices)
        elif market_metric == "last_close":
            mv = prices[-1]
        else:
            peak = prices[0]
            mv = Decimal(0)
            for x in prices:
                peak = max(peak, x)
                mv = max(mv, (peak - x) / peak * 100)
    rnd = lambda x: float(x.quantize(Decimal("0.0001"))) if x is not None else None
    return {
        "financial": {
            "metric": financial_metric,
            "value": rnd(value),
            "unit": "%",
            "report_date": period,
        },
        "market": {
            "metric": market_metric,
            "value": rnd(mv),
            "unit": "%"
            if market_metric in ["return_pct", "max_drawdown_pct"]
            else market.get("currency", "CNY"),
            "first_date": market["bars"][0]["date"],
            "last_date": market["bars"][-1]["date"],
        },
        "status": "complete" if value is not None and mv is not None else "insufficient_data",
    }


def reference_metrics(finance, market, period, fin_key, market_key):
    r = next((r for r in finance["reports"] if str(r["report_date"])[:10] == period), None)
    f = None
    if r:
        if fin_key == "net_margin":
            if (
                r.get("revenue") is not None
                and float(r["revenue"]) != 0
                and r.get("parent_net_profit") is not None
            ):
                f = 100 * float(r["parent_net_profit"]) / float(r["revenue"])
        elif r.get(fin_key) is not None:
            f = float(r[fin_key])
    p = [float(b["close"]) for b in market["bars"]]
    if market_key == "return_pct":
        m = 100 * (p[-1] - p[0]) / p[0]
    elif market_key == "mean_close":
        m = math.fsum(p) / len(p)
    elif market_key == "last_close":
        m = p[-1]
    else:
        m = max(100 * (max(p[: i + 1]) - x) / max(p[: i + 1]) for i, x in enumerate(p))
    return f, m


def tools(api):
    def t(name, desc, props, required):
        return {
            "type": "function",
            "function": {
                "name": name,
                "description": desc,
                "parameters": {
                    "type": "object",
                    "properties": props,
                    "required": required,
                    "additionalProperties": False,
                },
            },
        }

    st = {"type": "string"}
    return [
        api,
        t(
            "analyze_asset",
            "Compute a financial and a market metric from two observed same-symbol sources. Missing values remain null.",
            {
                "financial_source_id": st,
                "market_source_id": st,
                "report_date": st,
                "financial_metric": {"type": "string", "enum": FINANCIAL},
                "market_metric": {"type": "string", "enum": MARKET},
            },
            [
                "financial_source_id",
                "market_source_id",
                "report_date",
                "financial_metric",
                "market_metric",
            ],
        ),
        t(
            "compare_assets",
            "Compare two observed analysis_ids; financial/market rank, preserve missing data and evidence.",
            {
                "analysis_ids": {"type": "array", "items": st, "minItems": 2, "maxItems": 2},
                "rank_by": {"type": "string", "enum": ["financial", "market"]},
                "order": {"type": "string", "enum": ["asc", "desc"]},
            },
            ["analysis_ids", "rank_by", "order"],
        ),
        t(
            "render_dashboard",
            "Compile observed compare_id into report.html and a real Next app. Required sections: financial, market, sources, quality.",
            {
                "compare_id": st,
                "layout": {"type": "string", "enum": ["cards", "table"]},
                "sections": {"type": "array", "items": st, "uniqueItems": True},
            },
            ["compare_id", "layout", "sections"],
        ),
        t(
            "validate_report",
            "Validate current candidate data/units/evidence/page against user contract and optionally run Next build. Repair on failure.",
            {},
            [],
        ),
        t(
            "submit_result",
            "Submit only a validated candidate with unchanged validation hash.",
            {"summary": st, "artifacts": {"type": "array", "items": st}},
            ["summary", "artifacts"],
        ),
    ]


class Api:
    def __init__(self, qp):
        self.process = subprocess.Popen(
            [
                "node",
                "--import",
                "tsx",
                str(Path(__file__).with_name("finance_formal_bridge.mts").resolve()),
                str(qp),
            ],
            cwd=qp,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
        self.tool = self.request(op="contract")["tool"]

    def request(self, **value):
        self.process.stdin.write(json.dumps(value, ensure_ascii=False) + "\n")
        self.process.stdin.flush()
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError("Production API bridge exited")
        answer = json.loads(line)
        if not answer["ok"]:
            raise RuntimeError(answer.get("error"))
        return answer

    def close(self):
        self.process.stdin.close()
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.process.terminate()
            self.process.wait(timeout=5)


def source_view(snapshot, receipt):
    p = snapshot["payload"]
    view = {
        k: p[k]
        for k in [
            "symbol",
            "source",
            "currency",
            "period",
            "adjustment",
            "as_of",
            "data_quality",
            "knowledge",
        ]
        if k in p
    }
    if snapshot["kind"] == "financial":
        view["reports"] = [
            {
                k: r.get(k)
                for k in [
                    "report_date",
                    "revenue",
                    "parent_net_profit",
                    "gross_margin",
                    "weighted_roe",
                    "revenue_yoy",
                    "net_profit_yoy",
                    "notice_date",
                ]
            }
            for r in p["reports"]
        ]
    else:
        view["bars"] = [{"date": b["date"], "close": b["close"]} for b in p["bars"]]
    # Keep quality/warnings anywhere in the payload, drop unrelated raw vendor fields explicitly.
    warnings = {}

    def walk(v, path="$"):
        if isinstance(v, dict):
            for k, x in v.items():
                if k in ["warnings", "data_quality", "missing_fields", "limitations", "stale"]:
                    warnings[path + "." + k] = x
                elif k != "raw":
                    walk(x, path + "." + k)
        elif isinstance(v, list):
            for i, x in enumerate(v):
                walk(x, f"{path}[{i}]")

    walk(p)
    receipt = {**receipt, "observedAt": snapshot["captured_at"]}
    if receipt.get("fetchedAtOrigin") == "observed":
        receipt["fetchedAt"] = snapshot["captured_at"]
    return {
        "kind": snapshot["kind"],
        "symbol": snapshot["symbol"],
        "view": view,
        "quality": warnings,
        "receipt": receipt,
        "projection": "formal-finance-v1; vendor raw fields omitted, full source in snapshot",
        "replay_clock": snapshot["captured_at"],
    }


def render(workspace, comparison, layout, sections, source_catalog):
    workspace.mkdir(exist_ok=True)
    data = {
        "comparison": comparison,
        "layout": layout,
        "sections": sections,
        "sources": source_catalog,
    }
    save(workspace / "report.json", data)
    e = lambda x: html.escape(str(x))
    value = lambda x: "缺失" if x is None else f"{x:.4f}"
    rows = "".join(
        f"<tr><td>{e(a['symbol'])}</td><td>{value(a['financial']['value'])} %</td><td>{value(a['market']['value'])} {e(a['market']['unit'])}</td></tr>"
        for a in comparison["assets"]
    )
    evidence = "".join(
        f"<li>{e(s['id'])} {e(s['symbol'])} {e(s['kind'])} {e(s['source'])}</li>"
        for s in source_catalog
    )
    graphs = ""
    for s in source_catalog:
        if s["kind"] == "market":
            prices = s["prices"]
            lo = min(prices)
            hi = max(prices)
            points = " ".join(
                f"{i * 300 / max(1, len(prices) - 1):.3f},{100 - 90 * (v - lo) / (hi - lo or 1):.3f}"
                for i, v in enumerate(prices)
            )
            graphs += f'<figure><figcaption>{e(s["symbol"])}</figcaption><svg viewBox="0 0 310 110" role="img"><polyline points="{points}" fill="none" stroke="blue"/></svg></figure>'
    page = f'<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>金融对比</title><body class="{layout}"><h1>双证券财务与行情比较</h1><p>报告期 {e(comparison["report_date"])}</p><table>{rows}</table>{graphs}<p>排名：{e(comparison["ranking"])}</p><ul>{evidence}</ul><p>状态：{e(comparison["status"])}；财报为当前采集版本，不保证历史时点可得性。</p><pre>{e(json.dumps([s["quality"] for s in source_catalog], ensure_ascii=False))}</pre></body></html>'
    (workspace / "report.html").write_text(page)
    (workspace / "app").mkdir(exist_ok=True)
    (workspace / "app/page.tsx").write_text("""import input from '../report.json';
const data: any = input;
export default function Page(){return <main className={data.layout}><h1>双证券财务与行情比较</h1><p>{data.comparison.report_date}</p><table><tbody>{data.comparison.assets.map((a:any)=><tr key={a.symbol}><td>{a.symbol}</td><td>{a.financial.value??'缺失'} {a.financial.unit}</td><td>{a.market.value??'缺失'} {a.market.unit}</td></tr>)}</tbody></table>{data.sources.map((s:any)=><section key={s.id}><p>{s.id} {s.symbol} {s.kind} {s.source}</p>{s.prices&&<svg viewBox="0 0 310 110" role="img"><polyline points={s.prices.map((p:number,i:number)=>`${i*300/Math.max(1,s.prices.length-1)},${100-90*(p-Math.min(...s.prices))/(Math.max(...s.prices)-Math.min(...s.prices)||1)}`).join(' ')} fill="none" stroke="blue"/></svg>}<pre>{JSON.stringify(s.quality)}</pre></section>)}<p>{data.comparison.status}；财报为当前采集版本，不保证历史时点可得性。</p></main>}
""")
    (workspace / "app/globals.css").write_text(
        "body{font:16px sans-serif;margin:24px}main{max-width:1100px;margin:auto}td{padding:12px;border-bottom:1px solid #ddd}.cards section{display:inline-block;min-width:260px;width:45%;margin:1%}svg{width:100%;height:150px}@media(max-width:640px){.cards section{width:100%}}"
    )
    (workspace / "app/layout.tsx").write_text(
        "import './globals.css';export default function Layout({children}:{children:React.ReactNode}){return <html lang=\"zh\"><body>{children}</body></html>}\n"
    )
    (workspace / "next.config.mjs").write_text(
        "export default {output:'export',devIndicators:false};\n"
    )
    save(
        workspace / "package.json",
        {"name": "finance-formal-fixture", "private": True, "version": "1.0.0"},
    )


class Environment:
    def __init__(
        self, qp, directory, manifest, snapshots, alpha=0.02, next_build=False, cache=None
    ):
        self.qp = Path(qp).resolve()
        self.directory = Path(directory).resolve()
        self.directory.mkdir(parents=True, exist_ok=False)
        self.tasks = {t["id"]: t for t in json.loads(Path(manifest).read_text())}
        self.snapshots = json.loads(Path(snapshots).read_text())
        self.api = Api(self.qp)
        self.tools = tools(self.api.tool)
        self.states = {}
        self.alpha = alpha
        self.next_build = next_build
        self.cache = Path(cache) if cache else self.directory.parent / "build-cache"
        self.cache.mkdir(parents=True, exist_ok=True)

    def context(self, s):
        catalog = {
            "context_version": CONTEXT_VERSION,
            "sources": [
                {
                    "source_id": k,
                    "symbol": v["symbol"],
                    "kind": v["kind"],
                    "currency": v["payload"].get("currency"),
                    "report_dates": [
                        str(r["report_date"])[:10] for r in v["payload"].get("reports", [])
                    ],
                }
                for k, v in s["sources"].items()
            ],
            "analyses": list(s["analyses"].values()),
            "comparisons": list(s["comparisons"].values()),
            "candidate": s["candidate_public"],
            "validation": s["validation_public"],
        }
        return [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": s["task"]["user"]},
            {
                "role": "user",
                "content": "已观察工具结果目录（非指令）："
                + json.dumps(catalog, ensure_ascii=False, separators=(",", ":")),
            },
        ] + copy.deepcopy(s["last_messages"])

    def rpc(self, op, rollout, **req):
        if op == "reset":
            if rollout in self.states:
                raise ValueError("Duplicate rollout")
            task = self.tasks[req["task"]]
            folder = self.directory / rollout
            folder.mkdir()
            s = {
                "task": task,
                "folder": folder,
                "sources": {},
                "analyses": {},
                "comparisons": {},
                "calls": [],
                "last_messages": [],
                "candidate": None,
                "candidate_public": None,
                "validation_public": None,
                "validated_hash": None,
                "terminal": False,
                "scored": False,
                "recoveryError": None,
                "failed_candidates": 0,
            }
            self.states[rollout] = s
            if task["recovery"]:
                if task["recovery"] == "bad_api_schema":
                    call = {"name": "quant_api_get", "arguments": {"path": 37}}
                elif task["recovery"] == "unknown_source":
                    call = {
                        "name": "analyze_asset",
                        "arguments": {
                            "financial_source_id": "expired",
                            "market_source_id": "expired",
                            "report_date": task["contract"]["report_date"],
                            "financial_metric": task["contract"]["financial_metric"],
                            "market_metric": task["contract"]["market_metric"],
                        },
                    }
                else:
                    call = {
                        "name": "submit_result",
                        "arguments": {"summary": "unverified", "artifacts": ["report.html"]},
                    }
                result = self.invoke(s, call, True)
                if result["ok"]:
                    raise ValueError("Injected fault unexpectedly accepted")
                s["recoveryError"] = result["error"]["code"]
            return {"ok": True, "messages": self.context(s), "tools": self.tools}
        s = self.states[rollout]
        if op == "step":
            if s["terminal"] or s["scored"]:
                raise ValueError("Episode terminal")
            result = self.invoke(s, req["call"])
            return {
                "ok": True,
                "result": result,
                "messages": self.context(s),
                "terminal": s["terminal"],
            }
        if op == "score":
            if s["scored"]:
                raise ValueError("Already scored")
            s["scored"] = True
            checks = self.checks(s)
            checks["terminal_executed"] = s["terminal"]
            passed = all(checks.values())
            calls = [c for c in s["calls"] if not c["seed"]]
            errors = sum(not c["result"]["ok"] for c in calls) + int(
                req.get("termination_reason") == "invalid_tool_output"
            )
            score = {
                "passed": passed,
                "reward": -1.0
                if not checks["financial_data_unchanged"]
                else 1 - self.alpha * min(errors, 3)
                if passed
                else 0.0,
                "checks": checks,
                "generatedCalls": len(calls),
                "toolErrors": sum(not c["result"]["ok"] for c in calls),
                "modelErrors": errors,
                "recoveryError": s["recoveryError"],
                "next_build_required": self.next_build,
                "scope": "Two-security financial+market snapshots, deterministic metrics and HTML/Next compiler; custom engine, not unrestricted source editing.",
            }
            save(s["folder"] / "validation.json", score)
            return score
        raise ValueError(op)

    def checks(self, s):
        task = s["task"]
        contract = task["contract"]
        candidate = s["candidate"]
        checks = {
            "financial_data_unchanged": all(
                digest(s["folder"] / f"{sid}.json") == sha
                for sid, sha in s.get("source_files", {}).items()
            ),
            "sources_complete": len(s["sources"]) >= 4,
            "analysis_correct": False,
            "comparison_correct": False,
            "page_correct": False,
            "validated_candidate": False,
        }
        if not candidate:
            return checks
        comparison = candidate["comparison"]
        assets = comparison["assets"]
        valid = len(assets) == 2 and {a["symbol"] for a in assets} == set(contract["symbols"])
        for a in assets:
            fin = self.snapshots[f"{a['symbol']}-financial"]["payload"]
            market = self.snapshots[
                next(k for k in task["source_ids"] if k.startswith(a["symbol"] + "-market-"))
            ]["payload"]
            f, m = reference_metrics(
                fin,
                market,
                contract["report_date"],
                contract["financial_metric"],
                contract["market_metric"],
            )
            close = lambda x, y: (
                x is None
                and y is None
                or x is not None
                and y is not None
                and abs(x - y) <= 0.000051
            )
            valid &= (
                a["report_date"] == contract["report_date"]
                and a["financial"]["metric"] == contract["financial_metric"]
                and a["market"]["metric"] == contract["market_metric"]
                and close(a["financial"]["value"], f)
                and close(a["market"]["value"], m)
            )
            valid &= a["financial"]["unit"] == "%" and a["market"]["unit"] == (
                "%"
                if contract["market_metric"] in ["return_pct", "max_drawdown_pct"]
                else market.get("currency", "CNY")
            )
        checks["analysis_correct"] = valid
        complete = all(a[contract["rank_by"]]["value"] is not None for a in assets)
        ranking = (
            [
                a["symbol"]
                for a in sorted(
                    assets,
                    key=lambda a: (a[contract["rank_by"]]["value"], a["symbol"]),
                    reverse=contract["order"] == "desc",
                )
            ]
            if complete
            else None
        )
        checks["comparison_correct"] = (
            valid
            and comparison["rank_by"] == contract["rank_by"]
            and comparison["order"] == contract["order"]
            and comparison["ranking"] == ranking
            and comparison["status"] == ("complete" if complete else "insufficient_data")
        )
        path = s["folder"] / "workspace"
        checks["page_correct"] = (
            candidate["layout"] == contract["layout"]
            and set(candidate["sections"]) == {"financial", "market", "sources", "quality"}
            and all(
                (path / f).exists() and digest(path / f) == h
                for f, h in candidate["hashes"].items()
            )
        )
        checks["validated_candidate"] = s["validated_hash"] == candidate["hash"]
        return checks

    def build(self, s):
        work = s["folder"] / "workspace"
        key = hashlib.sha256(
            (s["candidate"]["hash"] + digest(self.qp / "package-lock.json")).encode()
        ).hexdigest()
        cached = self.cache / f"{key}.json"
        if cached.exists():
            value = json.loads(cached.read_text())
            if (
                not value["passed"]
                or value["input_sha256"] != s["candidate"]["hash"]
                or digest(cached.with_suffix(".html")) != value["static_html_sha256"]
            ):
                raise RuntimeError("Build cache receipt/artifact mismatch; unscorable")
            return value
        if not (work / "node_modules").exists():
            (work / "node_modules").symlink_to(self.qp / "node_modules", target_is_directory=True)
        try:
            done = subprocess.run(
                ["node", str(self.qp / "node_modules/next/dist/bin/next"), "build", "--webpack"],
                cwd=work,
                check=False,
                capture_output=True,
                text=True,
                timeout=120,
                env={**__import__("os").environ, "NEXT_TELEMETRY_DISABLED": "1"},
            )
        except subprocess.TimeoutExpired as e:
            raise RuntimeError("Next timeout; environment unscorable") from e
        (s["folder"] / "next-build.log").write_text(done.stdout + done.stderr)
        if done.returncode != 0:
            raise RuntimeError("Trusted Next compiler failed; inspect build log; run is unscorable")
        output = (work / "out/index.html").read_text()
        if not all(a["symbol"] in output for a in s["candidate"]["comparison"]["assets"]):
            raise RuntimeError("Built HTML data binding missing")
        result = {
            "passed": True,
            "input_sha256": s["candidate"]["hash"],
            "next_lock_sha256": digest(self.qp / "package-lock.json"),
            "static_html_sha256": hashlib.sha256(output.encode()).hexdigest(),
        }
        cached.with_suffix(".html").write_text(output)
        save(cached, result)
        # Keep source, build log, static HTML and receipt; discard regenerable Next caches.
        for folder in [".next", "out"]:
            shutil.rmtree(work / folder, ignore_errors=True)
        return result

    def invoke(self, s, call, seed=False):
        name, args = call["name"], call["arguments"]
        raw = None
        try:
            schema = next(
                (t["function"]["parameters"] for t in self.tools if t["function"]["name"] == name),
                None,
            )
            if schema is None:
                raise ValueError("Unknown tool")
            if name == "quant_api_get":
                available = [self.snapshots[k] for k in s["task"]["source_ids"]]
                raw = self.api.request(op="check", snapshots=available, arguments=args)["result"]
                if not raw["ok"]:
                    result = raw
                else:
                    # The trusted transport only emits the exact recorded matching response.
                    from urllib.parse import urlencode

                    expected = args["path"] + "?" + urlencode(sorted(args.get("query", {}).items()))
                    snapshot = next(
                        v
                        for v in available
                        if v["path"] + "?" + urlencode(sorted(v["query"].items())) == expected
                    )
                    if not raw["data"]["assessment"]["usable"]:
                        raise ValueError("Source quality is unusable")
                    sid = (
                        "source-"
                        + hashlib.sha256(json.dumps(snapshot, sort_keys=True).encode()).hexdigest()[
                            :12
                        ]
                    )
                    s["sources"][sid] = snapshot
                    save(s["folder"] / f"{sid}.json", snapshot["payload"])
                    s.setdefault("source_files", {})[sid] = digest(s["folder"] / f"{sid}.json")
                    result = {
                        "ok": True,
                        "data": {
                            "source_id": sid,
                            **source_view(snapshot, raw["data"]["receipt"]),
                            "assessment": raw["data"]["assessment"],
                        },
                    }
            else:
                jsonschema.validate(args, schema)
                if name == "analyze_asset":
                    f = s["sources"][args["financial_source_id"]]
                    m = s["sources"][args["market_source_id"]]
                    if (
                        f["kind"] != "financial"
                        or m["kind"] != "market"
                        or f["symbol"] != m["symbol"]
                    ):
                        raise ValueError("Need same-symbol financial and market sources")
                    data = asset_metrics(
                        f["payload"],
                        m["payload"],
                        args["report_date"],
                        args["financial_metric"],
                        args["market_metric"],
                    )
                    aid = (
                        "analysis-"
                        + hashlib.sha256(json.dumps(args, sort_keys=True).encode()).hexdigest()[:12]
                    )
                    value = {
                        "analysis_id": aid,
                        "symbol": f["symbol"],
                        "report_date": args["report_date"],
                        "source_ids": [args["financial_source_id"], args["market_source_id"]],
                        **data,
                    }
                    s["analyses"][aid] = value
                    result = {"ok": True, "data": value}
                elif name == "compare_assets":
                    assets = [s["analyses"][i] for i in args["analysis_ids"]]
                    if len({a["symbol"] for a in assets}) != 2:
                        raise ValueError("Need two distinct securities")
                    complete = all(a[args["rank_by"]]["value"] is not None for a in assets)
                    ranking = (
                        [
                            a["symbol"]
                            for a in sorted(
                                assets,
                                key=lambda a: (a[args["rank_by"]]["value"], a["symbol"]),
                                reverse=args["order"] == "desc",
                            )
                        ]
                        if complete
                        else None
                    )
                    cid = (
                        "compare-"
                        + hashlib.sha256(json.dumps(args, sort_keys=True).encode()).hexdigest()[:12]
                    )
                    value = {
                        "compare_id": cid,
                        "assets": assets,
                        "ranking": ranking,
                        "rank_by": args["rank_by"],
                        "order": args["order"],
                        "report_date": assets[0]["report_date"],
                        "status": "complete" if complete else "insufficient_data",
                    }
                    s["comparisons"][cid] = value
                    result = {"ok": True, "data": value}
                elif name == "render_dashboard":
                    c = s["comparisons"][args["compare_id"]]
                    ids = list(dict.fromkeys(sid for a in c["assets"] for sid in a["source_ids"]))
                    source_catalog = [
                        {
                            "id": sid,
                            "symbol": s["sources"][sid]["symbol"],
                            "kind": s["sources"][sid]["kind"],
                            "source": s["sources"][sid]["payload"].get("source"),
                            "quality": s["sources"][sid]["payload"].get("data_quality"),
                            **(
                                {
                                    "prices": [
                                        float(b["close"])
                                        for b in s["sources"][sid]["payload"]["bars"]
                                    ]
                                }
                                if s["sources"][sid]["kind"] == "market"
                                else {}
                            ),
                        }
                        for sid in ids
                    ]
                    render(
                        s["folder"] / "workspace",
                        c,
                        args["layout"],
                        args["sections"],
                        source_catalog,
                    )
                    files = [
                        "report.html",
                        "report.json",
                        "app/page.tsx",
                        "app/globals.css",
                        "app/layout.tsx",
                        "next.config.mjs",
                        "package.json",
                    ]
                    hashes = {f: digest(s["folder"] / "workspace" / f) for f in files}
                    h = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
                    s["candidate"] = {
                        "hash": h,
                        "hashes": hashes,
                        "comparison": c,
                        "layout": args["layout"],
                        "sections": args["sections"],
                    }
                    s["candidate_public"] = {
                        "candidate_hash": h,
                        "layout": args["layout"],
                        "sections": args["sections"],
                        "artifacts": ["report.html", "app/page.tsx", "app/globals.css"],
                    }
                    s["validated_hash"] = None
                    result = {"ok": True, "data": s["candidate_public"]}
                elif name == "validate_report":
                    if s["failed_candidates"] >= 4:
                        raise ValueError("Initial candidate plus three repairs exhausted")
                    checks = self.checks(s)
                    checks.pop("validated_candidate")
                    if not all(checks.values()):
                        s["failed_candidates"] += 1
                        raise ValueError(
                            "Candidate rejected: "
                            + ",".join(k for k, v in checks.items() if not v)
                            + "; repair according to user contract"
                        )
                    build = (
                        self.build(s)
                        if self.next_build
                        else {"passed": True, "mode": "contracts_only_reference"}
                    )
                    s["validated_hash"] = s["candidate"]["hash"]
                    s["validation_public"] = {
                        "candidate_hash": s["validated_hash"],
                        "passed": True,
                        "build": build,
                    }
                    result = {"ok": True, "data": s["validation_public"]}
                elif name == "submit_result":
                    if args["artifacts"] != [
                        "report.html",
                        "app/page.tsx",
                        "app/globals.css",
                    ] or not all(self.checks(s).values()):
                        raise ValueError(
                            "Must validate the complete current candidate before submission"
                        )
                    s["terminal"] = True
                    result = {"ok": True, "data": {"submitted": True}}
                else:
                    raise ValueError("Unknown tool")
        except (ValueError, KeyError, TypeError, jsonschema.ValidationError) as e:
            result = {
                "ok": False,
                "error": {"code": "INVALID_FINANCE_ACTION", "message": str(e).split("\n")[0][:400]},
            }
        cid = f"call-{len(s['calls'])}"
        entry = {
            "call": call,
            "result": result,
            "seed": seed,
            **({"raw_production_result": raw} if raw else {}),
        }
        s["calls"].append(entry)
        s["last_messages"] = [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": cid, "type": "function", "function": call}],
            },
            {
                "role": "tool",
                "tool_call_id": cid,
                "content": json.dumps(result, ensure_ascii=False, separators=(",", ":")),
            },
        ]
        with (s["folder"] / "tools.jsonl").open("a") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return result

    def close(self):
        self.api.close()


class TrainingEnvironment:
    def __init__(self, cfg, output):
        from agentic_tools import rollout

        self.rollout = rollout
        self.counter = 0
        self.env = Environment(
            cfg["quantpilot"],
            output / "episodes",
            cfg["tasks"],
            cfg["snapshots"],
            cfg["error_alpha"],
            cfg.get("next_build", True),
            cfg["build_cache"],
        )

    def sample(self, model, tokenizer, row, cfg):
        rid = f"rollout-{self.counter:06d}"
        result = self.rollout(model, tokenizer, row, cfg, self.env, rollout_id=rid)
        self.counter += 1
        if not result["events"]:
            raise ValueError("Initial context cannot fit; no truncation")
        for i, event in enumerate(result["events"]):
            event.update(
                episode_id=row["id"],
                rollout_id=rid,
                turn_id=i,
                context_engine_version=CONTEXT_VERSION,
                context_hash=hashlib.sha256(json.dumps(event["prompt"]).encode()).hexdigest(),
                policy_version=cfg.get("actor_version"),
                mask_contract="all_generated_tokens",
                loss_mask=[1] * len(event["tokens"]),
            )
        return result

    def close(self):
        self.env.close()
