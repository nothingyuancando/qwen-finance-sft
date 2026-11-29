"""Tiny synthetic tool-call fixtures for environment checks, NOT a benchmark."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOLS = [{
    "type": "function",
    "function": {
        "name": "query_sql",
        "description": "在演示数据库执行只读 SQL。sales 表包含 product 和 revenue 列。",
        "parameters": {
            "type": "object",
            "properties": {"sql": {"type": "string"}},
            "required": ["sql"],
        },
    },
}]


def sample(product):
    return {
        "tools": TOOLS,
        "messages": [
            {"role": "system", "content": "使用工具查询数据，不要编造结果。"},
            {"role": "user", "content": f"查询产品 {product} 的总销售额。/no_think"},
            {"role": "assistant", "content": "", "tool_calls": [{
                "type": "function",
                "function": {
                    "name": "query_sql",
                    "arguments": {
                        "sql": f"SELECT SUM(revenue) FROM sales WHERE product = '{product}'"
                    },
                },
            }]},
        ],
    }


def main():
    output = ROOT / "data/processed/smoke"
    output.mkdir(parents=True, exist_ok=True)
    for split, products in {
        "train": ["A", "B", "C", "D", "E", "F", "G", "H"],
        "valid": ["I", "J"],
        "test": ["K", "L"],
    }.items():
        path = output / f"{split}.jsonl"
        # Generated artifacts only; refuse overwriting user-modified data.
        content = "".join(json.dumps(sample(p), ensure_ascii=False) + "\n" for p in products)
        if path.exists() and path.read_text() != content:
            raise FileExistsError(f"Refusing to replace modified data: {path}")
        path.write_text(content)
    print(f"Smoke fixtures ready: {output} (8 train / 2 valid / 2 test)")
    print("仅验证训练链路；不可用于报告泛化能力或简历提升指标。")


if __name__ == "__main__":
    main()
