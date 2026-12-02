"""Rebuild the 408/18 execution dataset from real tools and verify training-content identity."""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from release_doctor import ROOT, verify_runtime


def content_digest(path):
    digest = hashlib.sha256()
    count = 0
    for line in path.read_text().splitlines():
        row = json.loads(line)
        content = {"messages": row["messages"], "tools": row["tools"]}
        digest.update(json.dumps(content, sort_keys=True, ensure_ascii=False,
                                 separators=(",", ":")).encode() + b"\n")
        count += 1
    return {"rows": count, "training_content_sha256": digest.hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quantpilot", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    qp, output = args.quantpilot.resolve(), args.output.resolve()
    verify_runtime(qp)
    output.mkdir(parents=True, exist_ok=False)
    scripts = ROOT / "finetune/scripts"

    def node(script, *arguments):
        subprocess.run(["node", "--import", "tsx", str(scripts / script), *map(str, arguments)],
                       cwd=qp, check=True)

    def python(script, *arguments):
        subprocess.run([sys.executable, str(scripts / script), *map(str, arguments)],
                       cwd=ROOT / "finetune", check=True)

    node("collect_execution_v2.mts", qp, output / "original-episodes", "teacher", "train,valid")
    node("expand_execution_tasks.mts", output / "expansion-tasks.json", "16")
    node("collect_execution_v2.mts", qp, output / "extra-episodes", "teacher", "train",
         output / "expansion-tasks.json")
    for name, episodes in [("original-data", "original-episodes"), ("extra-data", "extra-episodes")]:
        python("export_execution_sft.py", "--episodes", output / episodes, "--output", output / name,
               "--max-tokens", "3072", "--historical-unobserved-ok")
    python("merge_execution_sft.py", "--base", output / "original-data", "--extra", output / "extra-data",
           "--frozen-manifest", output / "original-episodes/task-manifest.json",
           "--output", output / "data", "--max-tokens", "3072")
    actual = {split: content_digest(output / "data" / f"{split}.jsonl") for split in ["train", "valid"]}
    expected = json.loads((ROOT / "experiments/release-step256/training-content.json").read_text())
    report = {"actual": actual, "expected": expected, "content_matches": actual == expected,
              "note": "Full evidence hashes vary with trace timestamps; training messages/tools and row order must match."}
    (output / "reproduction-check.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    if actual != expected:
        raise ValueError("Rebuilt training content differs; preserve the run and diagnose before training")
    print(f"Verified reproducible data: 408 train / 18 valid. Ready: {output / 'data'}")


if __name__ == "__main__":
    main()
