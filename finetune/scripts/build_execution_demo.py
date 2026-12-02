"""Publish an offline replay from real tool traces and real compiled static artifacts."""
import argparse
import hashlib
import json
import re
import shutil
import subprocess
from html.parser import HTMLParser
from pathlib import Path

from release_doctor import ROOT


class MainHTML(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=False)
        self.depth, self.parts = 0, []

    def handle_starttag(self, tag, attrs):
        if tag == "main" or self.depth:
            self.parts.append(self.get_starttag_text())
            if tag not in {"img", "input", "br", "hr", "meta", "link"}:
                self.depth += 1

    def handle_endtag(self, tag):
        if self.depth:
            self.parts.append(f"</{tag}>")
            self.depth -= 1

    def handle_data(self, data):
        if self.depth:
            self.parts.append(data)

    def handle_entityref(self, name):
        if self.depth:
            self.parts.append(f"&{name};")

    def handle_charref(self, name):
        if self.depth:
            self.parts.append(f"&#{name};")


def compiled_preview(directory, qp, tag):
    workspace = directory / "workspace"
    output = workspace / "out/index.html"
    origin = "original_evaluation_build"
    if not output.is_file():
        # Compile unchanged failed artifacts separately. Never edit the scored workspace or its validation.
        copy = ROOT / "finetune/outputs/demo-preview-builds" / tag
        if not copy.exists():
            shutil.copytree(workspace, copy, ignore=shutil.ignore_patterns("node_modules", ".next", "out"))
            (copy / "node_modules").symlink_to(qp / "node_modules", target_is_directory=True)
            result = subprocess.run(["node", str(qp / "node_modules/next/dist/bin/next"), "build", "--webpack"],
                                    cwd=copy, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120, check=False)
            (copy / "build.log").write_bytes(result.stdout)
            if result.returncode:
                raise ValueError(f"Preview artifact compilation failed: {tag}")
        for name in ["app/page.tsx", "app/globals.css"]:
            if (copy / name).read_bytes() != (workspace / name).read_bytes():
                raise ValueError("Preview build changed model source")
        output = copy / "out/index.html"
        origin = "separate_preview_build_of_unchanged_failed_artifact_not_a_scoring_pass"
    parser = MainHTML()
    parser.feed(output.read_text())
    main = "".join(parser.parts)
    if not main.startswith("<main") or "<script" in main.lower():
        raise ValueError("Expected script-free prerendered main")
    return {"main": main, "css": (workspace / "app/globals.css").read_text(),
            "origin": origin, "static_html_sha256": hashlib.sha256(output.read_bytes()).hexdigest()}


def build_case(root, task_id, qp, tag):
    directory = root / task_id
    task = json.loads((directory / "task.json").read_text())
    validation = json.loads((directory / "validation.json").read_text())
    events = [json.loads(line) for line in (directory / "boundaries.jsonl").read_text().splitlines()]
    results = {e["payload"]["toolCallId"]: e["payload"]["result"] for e in events if e["type"] == "tool_result"}
    timeline = []
    for event in events:
        if event["type"] != "tool_request":
            continue
        payload = event["payload"]
        result = results.get(payload["toolCallId"], {})
        timeline.append({"name": payload["name"], "input": payload["input"], "turn": payload["turn"],
                         "tool_call_id": payload["toolCallId"], "ok": result.get("ok"),
                         "error": result.get("error"), "at": event.get("at")})
    return {"passed": validation["passed"], "checks": validation["checks"], "timeline": timeline,
            "sources": {f: (directory / "workspace" / f).read_text() for f in ["app/page.tsx", "app/globals.css"]},
            "preview": compiled_preview(directory, qp, f"{tag}-{task_id}"),
            "request": task["user"], "selector": task.get("selector") or re.search(
                r"\.[A-Za-z][\w-]*", task["files"]["app/globals.css"])[0]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--quantpilot", type=Path)
    parser.add_argument("--from-bundle", type=Path)
    parser.add_argument("--transfer-root", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.output.exists() and not args.overwrite:
        raise ValueError("Output exists; use --overwrite for an intentional demo rebuild")
    if args.from_bundle:
        bundle = json.loads(args.from_bundle.read_text())
    else:
        if not all([args.base, args.adapter, args.quantpilot]):
            raise ValueError("Need --base --adapter --quantpilot or --from-bundle")
        definitions = [
            ("scoped_style", 1, "响应式范围", "桌面改动不应影响手机。切换视口，查看实际 gap。"),
            ("stale_read", 1, "并发恢复", "场景注入一次并发保存；真实工具拒绝旧 SHA 后，模型重新读取并修改。"),
            ("multi_file", 1, "多文件漏项", "两侧完整任务均失败：微调后修复了 CSS，却仍漏改标题。"),
            ("export_identity", 0, "声明修复", "两侧完整任务均失败；微调后反复遗漏 export default，存在局部回退。"),
        ]
        cases = []
        for family, variant, title, note in definitions:
            task_id = f"v2-holdout-{family}-{variant}"
            cases.append({"id": task_id, "title": title, "note": note,
                          "base": build_case(args.base.resolve(), task_id, args.quantpilot.resolve(), "base"),
                          "adapter": build_case(args.adapter.resolve(), task_id, args.quantpilot.resolve(), "step256")})
        before = json.loads((args.base / "summary.json").read_text())
        after = json.loads((args.adapter / "summary.json").read_text())
        metrics = {"dev": [1, 5, 6], "historical_holdout": [before["passed"], after["passed"], before["n"]], "train_actions": 408}
        if args.transfer_root:
            transfer = json.loads((args.transfer_root / "comparison.json").read_text())
            metrics["transfer"] = [transfer["metrics"]["base"]["passed"], transfer["metrics"]["adapter"]["passed"], transfer["metrics"]["base"]["total"]]
            task_id = "transfer-already_satisfied-1"
            cases.append({"id": task_id, "title": "迁移回退", "note": "页面已满足要求，无需修改。底座读取后正确提交；微调模型也读了文件，却没有成功提交候选，两侧最终页面相同，任务结果不同。",
                          "base": build_case(args.transfer_root / "base", task_id, args.quantpilot.resolve(), "base"),
                          "adapter": build_case(args.transfer_root / "adapter", task_id, args.quantpilot.resolve(), "step256")})
        bundle = {"version": "execution-step256-replay-v1", "checkpoint": "Qwen3-8B 4-bit LoRA · step256 / 64 updates",
                  "metrics": metrics,
                  "scope": "真实工具轨迹和实际 Next 静态产物；输入是合成场景。离线回放，不重新调用模型。", "cases": cases}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        (args.output.parent / "evidence.json").write_text(json.dumps(bundle, ensure_ascii=False, indent=2) + "\n")
    data = json.dumps(bundle, ensure_ascii=False).replace("<", "\\u003c")
    template = (ROOT / "demo/execution/template.html").read_text()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(template.replace("__DEMO_DATA__", data))
    print(f"Built offline evidence demo: {args.output}")


if __name__ == "__main__":
    main()
