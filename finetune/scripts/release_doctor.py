"""Verify the pinned runtime and local assets without loading model weights onto GPU."""
import argparse
import hashlib
import json
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_runtime(quantpilot):
    lock = json.loads((ROOT / "experiments/release-step256/quantpilot-lock.json").read_text())
    mismatches = [name for name, expected in lock["runtime_source_files"].items()
                  if not (quantpilot / name).is_file() or sha(quantpilot / name) != expected]
    if sha(quantpilot / "package-lock.json") != lock["package_lock_sha256"]:
        mismatches.append("package-lock.json")
    if mismatches:
        raise ValueError(f"QuantPilot runtime differs from release: {mismatches}")
    if not (quantpilot / "node_modules/tsx").exists():
        raise ValueError("Install QuantPilot Node dependencies with npm ci")
    return {"revision": lock["revision"], "verified_runtime_files": len(lock["runtime_source_files"]),
            "package_lock_matches": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quantpilot", required=True, type=Path)
    parser.add_argument("--model", type=Path, default=ROOT / "models/Qwen3-8B-4bit")
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    runtime = verify_runtime(args.quantpilot.resolve())
    if not (args.model / "config.json").is_file():
        raise ValueError("Download the pinned base model first")
    adapter = None
    if args.adapter:
        for filename in ["adapter_config.json", "adapters.safetensors"]:
            if not (args.adapter / filename).is_file():
                raise ValueError(f"Missing adapter file: {filename}")
        adapter = {"sha256": sha(args.adapter / "adapters.safetensors")}
        pin = ROOT / "experiments/quantpilot-execution-v2-expansion/step256-heldout/checkpoint.json"
        adapter["matches_published_step256"] = adapter["sha256"] == json.loads(pin.read_text())["adapter_sha256"]
    report = {"python": platform.python_version(), "architecture": platform.machine(),
              "os": platform.platform(), "node": subprocess.check_output(["node", "--version"], text=True).strip(),
              "packages": {name: version(name) for name in ["mlx", "mlx-lm", "transformers", "jsonschema"]},
              "uv_lock_sha256": sha(ROOT / "finetune/uv.lock"), "quantpilot": runtime,
              "model_source": json.loads((ROOT / "experiments/quantpilot-v2-short64/model-source.json").read_text()),
              "model_config_sha256": sha(args.model / "config.json"), "adapter": adapter}
    if args.output:
        with args.output.open("x") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
