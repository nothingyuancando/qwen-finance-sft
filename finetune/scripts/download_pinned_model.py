"""Download the exact published MLX base revision; never switch to repository latest."""
import json

from huggingface_hub import snapshot_download
from release_doctor import ROOT

if __name__ == "__main__":
    (ROOT / "models").mkdir(exist_ok=True)
    source = json.loads((ROOT / "experiments/quantpilot-v2-short64/model-source.json").read_text())
    snapshot_download(source["repository"], revision=source["revision"],
                      local_dir=ROOT / "models/Qwen3-8B-4bit")
