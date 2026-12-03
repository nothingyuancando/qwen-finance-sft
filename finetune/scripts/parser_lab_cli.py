"""Download the pinned 1.7B base without starting training."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["download"])
    parser.add_argument("--model", choices=["1.7b"], required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    spec = json.loads((root / "experiments/parser-lab-v1/models.json").read_text())[args.model]
    from huggingface_hub import snapshot_download

    dest = root / spec["local_path"]
    snapshot_download(spec["repository"], revision=spec["revision"], local_dir=dest)
    (dest / "posttrain-source.json").write_text(json.dumps(spec, indent=2) + "\n")


if __name__ == "__main__":
    main()
