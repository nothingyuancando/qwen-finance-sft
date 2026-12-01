"""Create a conservative tool-only pilot without overwriting research-v1."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "datasets/processed/research-v1"
OUTPUT = ROOT / "datasets/processed/tool-pilot-v2"


def main():
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    contents, manifest = (
        {},
        {
            "parent": "research-v1",
            "splits": {},
            "notes": [
                "ToolACE first-decision samples only.",
                "No QuantPilot-specific trajectories.",
                "Keep original full research-v1 test for regression; do not tune on test.",
            ],
        },
    )
    for split in ("train", "valid", "test"):
        path = SOURCE / f"{split}.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        rows = [row for row in rows if row["_meta"]["source"] == "toolace"]
        if not rows:
            raise ValueError(f"No ToolACE rows in {split}")
        contents[split] = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        manifest["splits"][split] = {
            "n": len(rows),
            "parent_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    OUTPUT.mkdir(parents=True)
    for split, content in contents.items():
        (OUTPUT / f"{split}.jsonl").write_text(content)
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
