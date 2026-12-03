"""Measured MLX-LM SFT with callback metrics and fixed effective batch."""

import json
import sys
import time
from pathlib import Path

import yaml

from parser_lab.data import digest, load_rows, preflight
from parser_lab.protocol import NonThinkingTokenizer


def configuration(model, data, output, layers, rank, batch, updates, maximum=2048):
    if batch not in [1, 2, 4] or updates < 1:
        raise ValueError("Use batch 1/2/4; effective batch stays 4")
    accumulation = 4 // batch
    return {
        "model": str(model),
        "data": str(data),
        "train": True,
        "fine_tune_type": "lora",
        "seed": 42,
        "num_layers": layers,
        "batch_size": batch,
        "grad_accumulation_steps": accumulation,
        "iters": updates * accumulation,
        "learning_rate": 1e-5,
        "max_seq_length": maximum,
        "grad_checkpoint": True,
        "mask_prompt": True,
        "steps_per_report": accumulation * 4,
        "steps_per_eval": updates * accumulation,
        "val_batches": -1,
        "save_every": updates * accumulation,
        "adapter_path": str(output / "adapter"),
        "lora_parameters": {"rank": rank, "scale": 16.0, "dropout": 0.05},
    }


def train(config, output):
    import mlx.core as mx
    from mlx_lm import lora
    from mlx_lm.tuner.callbacks import TrainingCallback
    from transformers import AutoTokenizer

    output = Path(output)
    if output.exists():
        raise ValueError("Choose a fresh run directory; never overwrite")
    tokenizer = AutoTokenizer.from_pretrained(config["model"], local_files_only=True)
    for split in ["train", "valid"]:
        preflight(
            load_rows(Path(config["data"]) / f"{split}.jsonl"), tokenizer, config["max_seq_length"]
        )
    output.mkdir(parents=True)
    path = output / "config.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    reports = {"train": [], "validation": []}

    class Metrics(TrainingCallback):
        def on_train_loss_report(self, info):
            reports["train"].append(dict(info))
            (output / "metrics.json").write_text(json.dumps(reports, indent=2) + "\n")

        def on_val_loss_report(self, info):
            reports["validation"].append(dict(info))
            (output / "metrics.json").write_text(json.dumps(reports, indent=2) + "\n")

    original = lora.get_reporting_callbacks
    original_load = lora.load

    def load_non_thinking(*args, **kwargs):
        model, tokenizer = original_load(*args, **kwargs)
        return model, NonThinkingTokenizer(tokenizer)

    # Installed MLX-LM run() replaces its callback argument; inject only the factory,
    # keep its CLI/config merge and trainer/optimizer implementation unchanged.
    lora.get_reporting_callbacks = lambda *a, **kw: Metrics()
    lora.load = load_non_thinking
    sys.argv = ["mlx_lm.lora", "--config", str(path)]
    started, status = time.monotonic(), "failed_or_interrupted"
    try:
        lora.main()
        status = "complete"
    finally:
        lora.get_reporting_callbacks = original
        lora.load = original_load
        summary = {
            "status": status,
            "wall_seconds_including_validation": time.monotonic() - started,
            "mlx_peak_memory_bytes": mx.get_peak_memory(),
            "optimizer_updates": config["iters"] // config["grad_accumulation_steps"]
            if status == "complete"
            else None,
            "planned_optimizer_updates": config["iters"] // config["grad_accumulation_steps"],
            "last_reported_microbatch": max((r["iteration"] for r in reports["train"]), default=0),
            "effective_batch": config["batch_size"] * config["grad_accumulation_steps"],
            "data_sha256": {
                s: digest(Path(config["data"]) / f"{s}.jsonl") for s in ["train", "valid"]
            },
            "throughput_definition": "MLX tokens_per_second counts supervised completion tokens, not prompt tokens; validation excluded by native trainer.",
            "reports": reports,
            "template_settings": {
                "enable_thinking": False,
                "training_inference_prefix_verified": True,
            },
        }
        (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
