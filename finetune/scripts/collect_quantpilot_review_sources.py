"""Collect read-only local QuantPilot evidence for human-reviewed candidates."""
import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlparse
from urllib.request import urlopen


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-url", default="http://127.0.0.1:18000")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if urlparse(args.base_url).hostname not in {"127.0.0.1", "localhost"}:
        p.error("Only a loopback service is allowed")
    args.output.mkdir(parents=True, exist_ok=False)
    requests = [("health", "/health", {}), ("registry", "/api/v1/registry", {}),
                ("universes", "/api/v1/research/universes/summary", {}),
                ("calendar", "/api/v1/foundation/trading-calendar", {"start": "2025-01-01", "end": "2025-01-15", "limit": 20})]
    names = ["茅台", "600519", "平安", "平安银行", "中国平安", "沪深300", "沪深300ETF", "510300",
             "中证500", "中证500指数", "创业板指", "科创50", "宁德时代", "比亚迪", "招商银行",
             "兴业银行", "中国神华", "顺丰控股", "紫金矿业", "中证红利", "中国海油", "上证50ETF"]
    requests += [(f"symbol-{i:02d}", "/api/v1/symbols/resolve", {"query": name, "count": 5}) for i, name in enumerate(names)]

    def fetch(item):
        sid, path, params = item
        url = args.base_url + path + ("?" + urlencode(params) if params else "")
        record = {"id": sid, "method": "GET", "path": path, "params": params,
                  "fetched_at": datetime.now(UTC).isoformat()}
        try:
            with urlopen(url, timeout=20) as r:
                raw = r.read()
                payload = json.loads(raw)
            record.update(status="ok", http_status=200, sha256=hashlib.sha256(raw).hexdigest())
            (args.output / f"{sid}.json").write_bytes(raw)
            if path.endswith("symbols/resolve"):
                record["results"] = [{k: row.get(k) for k in ["query", "symbol", "name", "asset_type", "market", "source"]} for row in payload.get("results", [])]
        except HTTPError as exc:
            # Error bodies may contain internal connection details; do not collect them.
            record.update(status="unavailable", http_status=exc.code)
        except (URLError, TimeoutError, OSError, ValueError) as exc:
            record.update(status="unavailable", error_type=type(exc).__name__)
        return record

    with ThreadPoolExecutor(max_workers=4) as pool:
        records = list(pool.map(fetch, requests))
    manifest = {"scope": "Read-only API material; synthetic candidate questions are authored separately",
                "base_url": args.base_url, "requests": records}
    (args.output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(json.dumps({"requests": len(records), "ok": sum(r["status"] == "ok" for r in records),
                      "unavailable": [{"id": r["id"], "http_status": r.get("http_status")} for r in records if r["status"] != "ok"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
