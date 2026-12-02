import json
import shutil
import subprocess
from html.parser import HTMLParser
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


class Scripts(HTMLParser):
    def __init__(self):
        super().__init__()
        self.kind, self.data, self.javascript, self.ids = None, "", "", []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "id" in attrs:
            self.ids.append(attrs["id"])
        if tag == "script":
            assert "src" not in attrs, "Offline demo must not load external scripts"
            self.kind = "data" if attrs.get("type") == "application/json" else "javascript"

    def handle_endtag(self, tag):
        if tag == "script":
            self.kind = None

    def handle_data(self, text):
        if self.kind:
            setattr(self, self.kind, getattr(self, self.kind) + text)


def test_embedded_demo_evidence_matches_public_bundle_and_reported_scores():
    parser = Scripts()
    parser.feed((ROOT / "demo/execution/index.html").read_text())
    bundle = json.loads((ROOT / "demo/execution/evidence.json").read_text())
    assert json.loads(parser.data) == bundle
    assert len(parser.ids) == len(set(parser.ids))
    assert bundle["metrics"]["transfer"] == [5, 2, 16]
    assert len(bundle["cases"]) == 5
    for case in bundle["cases"]:
        report_dir = ("quantpilot-transfer-v1" if case["id"].startswith("transfer-")
                      else "quantpilot-execution-v2-expansion/step256-heldout")
        for mode in ["base", "adapter"]:
            summary = json.loads((ROOT / "experiments" / report_dir / f"{mode}-summary.json").read_text())
            recorded = next(r for r in summary["results"] if r["id"] == case["id"])
            assert case[mode]["passed"] == recorded["passed"]
            assert case[mode]["preview"]["css"] == case[mode]["sources"]["app/globals.css"]
            assert "<script" not in case[mode]["preview"]["main"].lower()


def test_demo_javascript_parses_without_browser():
    if not shutil.which("node"):
        pytest.skip("Node needed for frontend syntax check")
    parser = Scripts()
    parser.feed((ROOT / "demo/execution/index.html").read_text())
    subprocess.run(["node", "--check"], input=parser.javascript, text=True, check=True,
                   capture_output=True)
