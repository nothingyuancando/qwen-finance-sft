"""Four microbatches on the longest training samples; never a quality experiment."""
import argparse
import json
import runpy
import sys
import time
from pathlib import Path

import mlx.core as mx

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/profiles/quantpilot-8b-01")
    args = parser.parse_args()
    data = ROOT / "data/processed/quantpilot-parser-v2"
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    sample_dir = out / "data"
    sample_dir.mkdir()
    for split in ["train", "valid", "test"]:
        rows = [json.loads(line) for line in (data / f"{split}.jsonl").read_text().splitlines()]
        rows.sort(key=lambda row: row["_meta"]["tokens"], reverse=True)
        selected = rows[:4] if split == "train" else rows[:1]
        (sample_dir / f"{split}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in selected))
    sys.argv = ["mlx_lm.lora", "--config", str(ROOT / "configs/quantpilot-parser-v2-8b.yaml"),
                "--data", str(sample_dir), "--iters", "4", "--val-batches", "1",
                "--steps-per-report", "4", "--steps-per-eval", "4", "--save-every", "4",
                "--adapter-path", str(out / "adapter")]
    start = time.perf_counter()
    success = False
    try:
        runpy.run_module("mlx_lm.lora", run_name="__main__")
        success = True
    finally:
        report = {"success": success, "peak_mlx_gb": mx.get_peak_memory() / 1e9,
                  "elapsed_seconds": time.perf_counter() - start, "microbatches": 4,
                  "optimizer_updates": 1, "data_report": json.loads((data / "report.json").read_text()),
                  "scope": "capacity smoke, not full-run stability or quality"}
        (out / "report.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report))


if __name__ == "__main__":
    main()
