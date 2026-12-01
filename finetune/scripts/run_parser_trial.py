"""Explicit A/B trial runner. Training and evaluation are separate user actions."""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
TRIALS = {"a": 64, "b": 256}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trial", choices=TRIALS, required=True)
    p.add_argument("--stage", choices=["train", "evaluate"], required=True)
    args = p.parse_args()
    trial = f"v3-{args.trial}-{TRIALS[args.trial]}"
    out = ROOT / "outputs/trials" / trial
    data = ROOT / "data/processed/quantpilot-parser-v3"
    adapter = out / "adapter"
    manifest = out / "protocol.json"
    if args.stage == "train":
        if out.exists():
            raise SystemExit("Trial exists. Preserve the experiment; do not overwrite or resume it.")
        if not (ROOT / "models/Qwen3-8B-4bit/model.safetensors").exists():
            raise SystemExit("Download the 8B base model first")
        config = yaml.safe_load((ROOT / "configs/quantpilot-parser-v3-8b.yaml").read_text())
        config.update(iters=TRIALS[args.trial], seed=42, learning_rate=1e-5,
                      steps_per_eval=32, val_batches=8, save_every=32,
                      adapter_path=str(adapter))
        out.mkdir(parents=True)
        config_path = out / "config.yaml"
        config_path.write_text(yaml.safe_dump(config, sort_keys=False))
        protocol = {"trial": trial, "iters_are_microbatches": True,
                    "optimizer_updates": config["iters"] // config["grad_accumulation_steps"],
                    "train_sha256": digest(data / "train.jsonl"),
                    "valid_sha256": digest(data / "valid.jsonl"),
                    "config": config, "selection": "Validation only; no holdout predictions",
                    "hypotheses": ["Date and scope errors improve with v3 data vs v2 adapter at 64 microbatches",
                                   "More training at fixed LR improves validation vs A without semantic regressions"],
                    "status": "running"}
        manifest.write_text(json.dumps(protocol, indent=2))
        command = [sys.executable, "-m", "mlx_lm", "lora", "--config", str(config_path)]
        with (out / "train.log").open("x") as log:
            process = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE,
                                       stderr=subprocess.STDOUT, text=True, bufsize=1)
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
            code = process.wait()
        protocol["status"] = "complete" if code == 0 else "failed"
        manifest.write_text(json.dumps(protocol, indent=2))
        raise SystemExit(code)
    if not manifest.exists() or not (adapter / "adapters.safetensors").exists():
        raise SystemExit("Train this trial first")
    protocol = json.loads(manifest.read_text())
    if protocol["status"] != "complete":
        raise SystemExit("Training did not complete")
    if digest(data / "valid.jsonl") != protocol["valid_sha256"]:
        raise SystemExit("Validation data changed")
    subprocess.run([
        sys.executable, "scripts/evaluate_research.py", "--model", "models/Qwen3-8B-4bit",
        "--data", "data/processed/quantpilot-parser-v3/valid.jsonl",
        "--adapter", str(adapter), "--max-tokens", "1000", "--output", str(out / "validation"),
    ], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
