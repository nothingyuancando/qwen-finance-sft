"""Formal source-disjoint financial task catalog. Real capture only; no fabricated prices."""

import functools
import hashlib
import itertools
import json
import operator
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx
from finance_quick_env import save

SYMBOLS = {
    "train": [
        "600519",
        "000001",
        "600036",
        "000333",
        "601318",
        "600900",
        "600030",
        "000651",
        "600276",
        "601166",
        "600887",
        "000858",
        "601398",
        "600000",
        "600104",
        "002415",
    ],
    "dev": ["601288", "600309", "002594", "601012", "600690", "000725"],
    "acceptance": [
        "601328",
        "600028",
        "601088",
        "600050",
        "000002",
        "002475",
        "600031",
        "601668",
        "600048",
        "601601",
    ],
}
FINANCIAL = ["net_margin", "gross_margin", "weighted_roe", "revenue_yoy", "net_profit_yoy"]
MARKET = ["return_pct", "mean_close", "max_drawdown_pct", "last_close"]
COUNT = {"train": 150, "dev": 40, "acceptance": 100}


def capture_specs(end):
    end_day = datetime.strptime(end, "%Y-%m-%d").date()
    if end_day >= datetime.now(ZoneInfo("Asia/Shanghai")).date():
        raise ValueError("Use a completed historical market day")
    out = []
    for split, symbols in SYMBOLS.items():
        for symbol in symbols:
            out.append(
                {
                    "id": f"{symbol}-financial",
                    "symbol": symbol,
                    "kind": "financial",
                    "partition": split,
                    "path": f"/api/v1/fundamentals/financials/{symbol}",
                    "query": {"limit": 8},
                }
            )
            for w, offset in enumerate([0, 35, 70]):
                cutoff = end_day - timedelta(days=offset)
                start = cutoff - timedelta(days=120)
                out.append(
                    {
                        "id": f"{symbol}-market-{w}",
                        "symbol": symbol,
                        "kind": "market",
                        "partition": split,
                        "window": w,
                        "path": f"/api/v1/quotes/history/{symbol}",
                        "query": {
                            "limit": [20, 30, 40][w],
                            "period": "daily",
                            "adjustment": "none",
                            "start": start.strftime("%Y%m%d"),
                            "end": cutoff.strftime("%Y%m%d"),
                        },
                    }
                )
    return out


def validate_capture(item):
    p = item["payload"]
    if str(p.get("symbol", "")).split(".")[0] != item["symbol"]:
        raise ValueError(f"Symbol mismatch: {item['id']}")
    if item["kind"] == "financial":
        reports = p.get("reports")
        if not isinstance(reports, list) or len(reports) < 2:
            raise ValueError(f"Financial reports absent: {item['id']}")
        if not all(r.get("report_date") for r in reports):
            raise ValueError("Report date missing")
    else:
        bars = p.get("bars")
        if not isinstance(bars, list) or len(bars) < 6:
            raise ValueError(f"Market coverage insufficient: {item['id']}")
        dates = [b["date"] for b in bars]
        if (
            dates != sorted(set(dates))
            or p.get("period") != "daily"
            or p.get("adjustment") != "none"
        ):
            raise ValueError("Market window/adjustment invalid")
        for b in bars:
            if b.get("close") is None or float(b["close"]) <= 0:
                raise ValueError("Non-positive/missing close")
    return item


def collect(directory, end, workers=2):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    specs = capture_specs(end)

    def fetch(spec):
        target = directory / f"{spec['id']}.json"
        if target.exists():
            saved = json.loads(target.read_text())
            if any(saved.get(k) != v for k, v in spec.items()):
                raise ValueError("Existing source request differs; use a new data directory")
            raw = (directory / f"{spec['id']}.raw.json").read_bytes()
            if (
                hashlib.sha256(raw).hexdigest() != saved["raw_sha256"]
                or json.loads(raw) != saved["payload"]
            ):
                raise ValueError("Captured raw bytes/normalized payload changed")
            return validate_capture(saved)
        response = httpx.get(
            "http://127.0.0.1:8000" + spec["path"],
            params=spec["query"],
            timeout=60,
            trust_env=False,
        )
        response.raise_for_status()
        item = {
            **spec,
            "payload": response.json(),
            "captured_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
            "raw_sha256": hashlib.sha256(response.content).hexdigest(),
            "capture_url": str(response.url),
        }
        validate_capture(item)
        (directory / f"{spec['id']}.raw.json").write_bytes(response.content)
        save(target, item)
        return item

    results = {}
    errors = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = {pool.submit(fetch, s): s for s in specs}
        for future in as_completed(pending):
            spec = pending[future]
            try:
                item = future.result()
                results[item["id"]] = item
                print(
                    json.dumps(
                        {"captured": len(results), "total": len(specs), "source": item["id"]}
                    ),
                    flush=True,
                )
            except (httpx.HTTPError, ValueError, KeyError, OSError) as e:
                errors.append({"id": spec["id"], "error": str(e)})
    if errors:
        save(directory / "capture-errors.json", errors)
        raise ValueError(
            f"{len(errors)} source requests failed; retained successful captures; rerun collect, no synthetic substitution"
        )
    return results


def catalog(captures):
    tasks = {}
    for split, symbols in SYMBOLS.items():
        candidates = []
        for a, b in itertools.combinations(symbols, 2):
            ra = {
                str(r["report_date"])[:10] for r in captures[f"{a}-financial"]["payload"]["reports"]
            }
            rb = {
                str(r["report_date"])[:10] for r in captures[f"{b}-financial"]["payload"]["reports"]
            }
            common = sorted(ra & rb, reverse=True)
            if not common:
                continue
            # Report period is part of the visible task contract, never a gold value.
            for window, fin, market, layout in itertools.product(
                range(3), FINANCIAL, MARKET, ["cards", "table"]
            ):
                period = common[window % min(3, len(common))]
                candidates.append((a, b, window, fin, market, layout, period))
        random.Random(42 + ["train", "dev", "acceptance"].index(split)).shuffle(candidates)
        if len(candidates) < COUNT[split]:
            raise ValueError(
                "Insufficient real task combinations; do not duplicate tasks to meet counts"
            )
        rows = []
        for i, (a, b, w, fin, market, layout, period) in enumerate(candidates[: COUNT[split]]):
            ids = [f"{a}-financial", f"{a}-market-{w}", f"{b}-financial", f"{b}-market-{w}"]
            rank_by = "market" if i % 3 == 0 else "financial"
            order = "asc" if rank_by == "market" and market == "max_drawdown_pct" else "desc"
            fault = None
            if split == "acceptance" and i < 25:
                fault = ["bad_api_schema", "unknown_source", "unverified_submission"][i % 3]
            elif split != "acceptance" and i % 4 == 0:
                fault = ["bad_api_schema", "unknown_source"][(i // 4) % 2]
            contract = {
                "symbols": [a, b],
                "report_date": period,
                "financial_metric": fin,
                "market_metric": market,
                "rank_by": rank_by,
                "order": order,
                "layout": layout,
                "market_query": captures[f"{a}-market-{w}"]["query"],
                "financial_query": {"limit": 8},
                "deliverable": "report.html + Next app",
                "data_statement": "Financials are captured-current reports, NOT certified historical PIT. Market window is separately fixed.",
            }
            if split == "train":
                intro = [
                    "查询并比较以下两家公司的财务与行情，生成完整看板。",
                    "按合同完成双证券数据核验、指标分析和页面交付。",
                    "请生成含来源、单位与风险提示的双证券对比报告。",
                ][i % 3]
            elif split == "dev":
                intro = [
                    "请逐项落实这份金融报告合同，缺数据就明确标记。",
                    "核对两只证券的指定口径并交付可验证页面。",
                ][i % 2]
            else:
                intro = [
                    "按给定报告期完成财务横向对照，并展示指定窗口行情。",
                    "交付一份双证券看板，所有指标须有实际来源。",
                    "核验数据口径后比较证券，完成页面和独立验证。",
                    "不要混用财报与行情时点，按合同交付对照报告。",
                    "请将这份金融任务完整执行到可验收的页面。",
                ][i % 5]
            rows.append(
                {
                    "id": f"grpo-{split}-formal17-{i:03d}",
                    "split": split,
                    "family": fin + "__" + market,
                    "source_ids": ids,
                    "contract": contract,
                    "recovery": fault,
                    "user": intro
                    + "\n任务合同："
                    + json.dumps(contract, ensure_ascii=False, separators=(",", ":")),
                }
            )
        tasks[split] = rows
    return tasks


def audit(tasks, captures):
    groups = {
        s: set(functools.reduce(operator.iadd, [r["contract"]["symbols"] for r in rows], []))
        for s, rows in tasks.items()
    }
    if any(groups[a] & groups[b] for a, b in itertools.combinations(groups, 2)):
        raise ValueError("Security group leakage")
    ids = [t["id"] for rows in tasks.values() for t in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate task ids")
    overlap = sum(
        len({t["user"] for t in tasks[a]} & {t["user"] for t in tasks[b]})
        for a, b in itertools.combinations(tasks, 2)
    )
    if overlap:
        raise ValueError("Exact user leakage across splits")
    return {
        "task_counts": {s: len(r) for s, r in tasks.items()},
        "securities": {s: sorted(v) for s, v in groups.items()},
        "captured_sources": len(captures),
        "families": {s: len({t["family"] for t in rows}) for s, rows in tasks.items()},
        "recovery_tasks": {s: sum(bool(t["recovery"]) for t in rows) for s, rows in tasks.items()},
        "exact_user_overlap": overlap,
        "security_overlap": 0,
        "limitations": [
            "Source-disjoint securities but shared financial tool and page compiler families.",
            "Not a production Mission or unrestricted code-generation benchmark.",
            "Financial data is captured-current, not certified historical PIT.",
            "1500 actions arise from 150 complete ten-operation reference tasks; no repeated padding actions.",
            "Historical 760 train / 84 valid page actions remain separate, not relabelled as 844 training rows.",
        ],
    }
