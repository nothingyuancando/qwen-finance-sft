"""Author fresh synthetic finance repair tasks; never import regression questions."""
import argparse
import hashlib
import json
from pathlib import Path


def make_tasks():
    tasks = []
    for split, count, offset in [("train", 12, 100), ("dev", 4, 300), ("acceptance", 8, 700)]:
        for index in range(count):
            n = index + offset
            symbol = f"StatementReview{n}"
            selector = f".statement-cards-{n}"
            old_title = f"待复核报表 {n}"
            title = f"经营现金流复核 {n}"
            page = (f'export default function {symbol}() {{ return <main><h1>{old_title}</h1>'
                    f'<section className="statement-cards-{n}"><p>样本甲：{n}.25</p>'
                    '<p>来源：冻结合成财务样本</p></section>'
                    '<footer>口径保持不变</footer></main>; }\n')
            css = (f'{selector} {{ display: grid; gap: 8px; border-radius: 4px; }}\n'
                   '.source-note { color: #555; }\n')
            family = "css_parameter_recovery" if index % 2 == 0 else "declaration_recovery"
            if family == "css_parameter_recovery":
                gap = 14 + index
                target = css.replace('gap: 8px', f'gap: {gap}px')
                expected = {"app/page.tsx": page, "app/globals.css": target}
                user = (f"维护财务报告页面：将 app/globals.css 的 {selector} 原规则 gap 改成 {gap}px。"
                        "仅修改这一声明，其余规则、财务数值和页面均保留。不要追加覆盖规则。"
                        "完成后用 submit_result 提交。")
                read_path, anchors = "app/globals.css", [selector]
            else:
                expected = {"app/page.tsx": page.replace(old_title, title), "app/globals.css": css}
                user = (f"将 app/page.tsx 的报告标题改为“{title}”。保持原函数名称、默认导出形式、"
                        "财务数值及其余内容，不改样式。完成后用 submit_result 提交。")
                read_path, anchors = "app/page.tsx", ["export", "const"]
            tasks.append({"id": f"grpo-{split}-{n}", "split": split, "family": family,
                          "user": user, "files": {"app/page.tsx": page, "app/globals.css": css},
                          "expectedFiles": expected, "renderedText": [old_title if index % 2 == 0 else title],
                          "financial": {"source": "synthetic-grpo-v1", "value": f"{n}.25"},
                          "warmRead": {"path": read_path, "anchors": anchors}})
    return tasks


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    for split in ["train", "dev", "acceptance"]:
        data = [t for t in make_tasks() if t["split"] == split]
        (args.output / f"{split}.json").write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    report = {"scope": "Fresh synthetic tasks; same schema families, not a broad generalization benchmark.",
              "counts": {s: sum(t["split"] == s for t in make_tasks()) for s in ["train", "dev", "acceptance"]},
              "sha256": {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in args.output.glob('*.json')}}
    (args.output / "manifest.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
