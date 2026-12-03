"""Staged small-model post-training. No subcommand automatically starts the next stage."""

import argparse
import json
import random
from pathlib import Path

import yaml
from parser_lab.data import digest, load_rows, prepare
from parser_lab.protocol import VARIANTS
from parser_lab.sft import configuration

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "experiments/parser-lab-v1/models.json"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    dl = sub.add_parser("download")
    dl.add_argument("--model", choices=["0.6b", "1.7b"], required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--quantpilot", type=Path, required=True)
    prep.add_argument("--source", type=Path, default=Path("data/processed/quantpilot-parser-v3"))
    prep.add_argument("--output", type=Path, default=Path("data/processed/parser-lab-v1"))
    plan = sub.add_parser("plan")
    plan.add_argument("--model", choices=["0.6b", "1.7b"], required=True)
    plan.add_argument("--batch-size", type=int, choices=[1, 2, 4], default=2)
    plan.add_argument("--updates", type=int, default=32)
    plan.add_argument("--max-seq-length", type=int, default=2048)
    plan.add_argument(
        "--validation-batches",
        type=int,
        default=8,
        help="-1 full; positive is a limited diagnostic loss",
    )
    plan.add_argument("--budget-mode", choices=["samples", "batches"], default="samples")
    plan.add_argument(
        "--groups", type=int, default=16, help="Sampling groups for equal-rollout budget"
    )
    plan.add_argument("--group-size", type=int, default=4)
    plan.add_argument("--data", type=Path, default=Path("data/processed/parser-lab-v1"))
    plan.add_argument("--output", type=Path, required=True)
    plan.add_argument("--quantpilot", type=Path, required=True)
    plan.add_argument(
        "--initial-adapter",
        type=Path,
        help="Selected SFT checkpoint for RL; defaults to layer8-rank8 run",
    )
    for name in ["sft", "rl"]:
        run = sub.add_parser(name)
        run.add_argument("--config", type=Path, required=True)
    profile = sub.add_parser("profile")
    profile.add_argument("--model", choices=["0.6b", "1.7b"], required=True)
    profile.add_argument("--data", type=Path, default=Path("data/processed/parser-lab-v1"))
    profile.add_argument("--batch-size", type=int, choices=[1, 2, 4], default=2)
    profile.add_argument("--max-seq-length", type=int, default=2048)
    profile.add_argument("--output", type=Path, required=True)
    ev = sub.add_parser("evaluate")
    ev.add_argument("--model", choices=["0.6b", "1.7b"], required=True)
    ev.add_argument("--adapter", type=Path)
    ev.add_argument("--data", type=Path, default=Path("data/processed/parser-lab-v1"))
    ev.add_argument("--split", choices=["dev64", "valid", "acceptance"], default="dev64")
    ev.add_argument("--samples", type=int, choices=[0, 4, 8], default=0)
    ev.add_argument("--quantpilot", type=Path, required=True)
    ev.add_argument("--output", type=Path, required=True)
    ev.add_argument(
        "--freeze-file",
        type=Path,
        help="Required for final acceptance; fixes candidates and sampling budget",
    )
    freeze = sub.add_parser("freeze")
    freeze.add_argument("--model", choices=["0.6b", "1.7b"], required=True)
    freeze.add_argument("--adapter", type=Path, action="append", default=[])
    freeze.add_argument("--data", type=Path, default=Path("data/processed/parser-lab-v1"))
    freeze.add_argument("--samples", type=int, choices=[0, 4, 8], default=0)
    freeze.add_argument("--output", type=Path, required=True)
    live = sub.add_parser(
        "live-check",
        help="User-started local MLX server + real production parser, compact prompt adapter",
    )
    live.add_argument("--quantpilot", type=Path, required=True)
    live.add_argument("--data", type=Path, default=Path("data/processed/parser-lab-v1"))
    live.add_argument("--wire-model", default="default_model")
    live.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    models = json.loads(MODELS.read_text())
    if args.command == "download":
        from huggingface_hub import snapshot_download

        spec = models[args.model]
        dest = ROOT / spec["local_path"]
        snapshot_download(spec["repository"], revision=spec["revision"], local_dir=dest)
        (dest / "posttrain-source.json").write_text(json.dumps(spec, indent=2) + "\n")
        return
    if args.command == "prepare":
        print(
            json.dumps(
                prepare(args.source, args.output, args.quantpilot), ensure_ascii=False, indent=2
            )
        )
        return
    if args.command == "live-check":
        import time

        from parser_lab.environment import Contract
        from parser_lab.protocol import SYSTEM
        from parser_lab.rewards import grade

        args.output.mkdir(parents=True, exist_ok=False)
        contract = Contract(args.quantpilot)
        results = []
        try:
            for row in load_rows(args.data / "dev64.jsonl"):
                if row["_meta"]["contract_sha256"] != contract.snapshot["sourceSha256"]:
                    raise ValueError("Production parser changed since dataset preparation")
                started = time.monotonic()
                response = contract.request(
                    op="live",
                    query=row["_meta"]["query"],
                    referenceTime=row["_meta"]["referenceTime"],
                    system=SYSTEM,
                    messages=row["messages"][:-1],
                    wireModel=args.wire_model,
                )
                scored = grade(row, response["modelText"])
                results.append(
                    {
                        "query": row["_meta"]["query"],
                        "runtime": response["result"],
                        "grade": scored,
                        "usage": response["usage"],
                        "seconds": time.monotonic() - started,
                    }
                )
                (args.output / "results.json").write_text(
                    json.dumps(results, ensure_ascii=False, indent=2) + "\n"
                )
        finally:
            contract.close()
        report = {
            "samples": len(results),
            "wire_model": args.wire_model,
            "accepted": sum(r["runtime"]["ok"] for r in results),
            "semantic_correct": sum(r["runtime"]["ok"] and r["grade"]["correct"] for r in results),
            "scope": "Real local HTTP inference through production pure parser with compact provider adapter. Single request per task; no resolver, market API or Mission.",
        }
        (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report))
        return
    if args.command == "freeze":
        record = {
            "model": models[args.model],
            "acceptance_sha256": digest(args.data / "acceptance.jsonl"),
            "candidates": [None] + [digest(p / "adapters.safetensors") for p in args.adapter],
            "samples": args.samples,
            "max_seq_length": 2048,
            "max_turns": 2,
            "max_new_tokens": 384,
            "policy": "Do not select or tune using acceptance results. Base is included explicitly.",
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x") as f:
            json.dump(record, f, indent=2)
        print("Candidate identities and acceptance budget frozen; no evaluation run.")
        return
    if args.command == "plan":
        if (
            args.groups < 2
            or args.groups % 2
            or args.group_size < 2
            or (args.validation_batches != -1 and args.validation_batches < 1)
        ):
            raise ValueError("Need group budgets >=2 and positive validation batches or -1")
        args.output.mkdir(parents=True, exist_ok=False)
        spec = models[args.model]
        model = ROOT / spec["local_path"]
        layer_count = 28
        initial = args.initial_adapter or args.output / "sft-l8-r8" / "adapter"
        for label, layers, rank in [
            ("l4-r8", 4, 8),
            ("l8-r8", 8, 8),
            ("all-r8", layer_count, 8),
            ("l8-r16", 8, 16),
        ]:
            cfg = configuration(
                model,
                args.data.resolve(),
                args.output / f"sft-{label}",
                layers,
                rank,
                args.batch_size,
                args.updates,
                args.max_seq_length,
            )
            cfg["val_batches"] = args.validation_batches
            (args.output / f"sft-{label}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
        for variant in VARIANTS:
            cfg = {
                "model": str(model),
                "initial_adapter": str(initial.resolve()),
                "data": str(args.data.resolve()),
                "output": str((args.output / f"rl-{variant}").resolve()),
                "quantpilot": str(args.quantpilot.resolve()),
                "variant": variant,
                "seed": 42,
                "batches": max(1, args.groups // 2) if args.budget_mode == "samples" else 8,
                "policy_epochs": 2,
                "prompts_per_batch": 2,
                "group_size": args.group_size,
                "max_attempts": args.groups
                if args.budget_mode == "samples"
                else max(64, args.groups),
                "budget_mode": args.budget_mode,
                "max_sampled_tokens": args.groups * args.group_size * 2 * 384
                if args.budget_mode == "samples"
                else 32768,
                "temperature": 1.0,
                "max_turns": 2,
                "max_new_tokens": 384,
                "max_seq_length": args.max_seq_length,
                "learning_rate": 1e-6,
                "clip_low": 0.2,
                "beta": 0.02,
                "overlong_buffer": 64,
            }
            (args.output / f"rl-{variant}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
        if initial.exists() and args.budget_mode == "samples" and args.group_size == 4:
            # Same initial observable query states as the equal-rollout RL experiment.
            initial_config = json.loads((initial / "adapter_config.json").read_text())
            rows = load_rows(args.data / "train.jsonl")
            random.Random(42).shuffle(rows)
            control = args.output / "continued-sft-data"
            control.mkdir()
            selected = rows[: args.groups]
            while len(selected) < args.batch_size:
                selected = selected + selected
            (control / "train.jsonl").write_text(
                "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in selected)
            )
            (control / "valid.jsonl").write_text((args.data / "valid.jsonl").read_text())
            continuation = configuration(
                model,
                control.resolve(),
                args.output / "sft-continued",
                initial_config["num_layers"],
                initial_config["lora_parameters"]["rank"],
                args.batch_size,
                max(1, args.groups // 2) * 2,
                args.max_seq_length,
            )
            continuation.update(
                resume_adapter_file=str(initial.resolve() / "adapters.safetensors"),
                lora_parameters=initial_config["lora_parameters"],
                val_batches=args.validation_batches,
            )
            (args.output / "sft-continued.yaml").write_text(
                yaml.safe_dump(continuation, sort_keys=False)
            )
            (control / "comparison-scope.json").write_text(
                json.dumps(
                    {
                        "initial_adapter_sha256": digest(initial / "adapters.safetensors"),
                        "query_states": len(rows[: args.groups]),
                        "source_corpus_sha256": digest(args.data / "train.jsonl"),
                        "note": "Matches sampled query states and maximum optimizer-update budget; not equal FLOPs or completion tokens. Report actual resources.",
                    },
                    indent=2,
                )
                + "\n"
            )
        (args.output / "plan.json").write_text(
            json.dumps(
                {
                    "model": spec,
                    "effective_batch": 4,
                    "sft_updates": args.updates,
                    "selection": "Development only; freeze candidate before acceptance. Four SFT conditions; six RL algorithms including vanilla.",
                    "budget_note": "RL has both batch/update and sampled-token caps; report actual usage; DAPO may spend more sampling.",
                },
                indent=2,
            )
            + "\n"
        )
        print("Configs prepared. Nothing trained; profile capacity before using batch size.")
        return
    if args.command == "sft":
        from parser_lab.sft import train

        cfg = yaml.safe_load(args.config.read_text())
        print(json.dumps(train(cfg, Path(cfg["adapter_path"]).parent), indent=2))
    elif args.command == "rl":
        from parser_lab.trainer import train

        print(json.dumps(train(yaml.safe_load(args.config.read_text())), indent=2))
    elif args.command == "profile":
        from parser_lab.data import preflight
        from parser_lab.sft import train
        from transformers import AutoTokenizer

        spec = models[args.model]
        model = ROOT / spec["local_path"]
        tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
        args.output.mkdir(parents=True, exist_ok=False)
        small = args.output / "data"
        small.mkdir()
        for split, count in [("train", 32), ("valid", 4)]:
            rows = load_rows(args.data / f"{split}.jsonl")
            lengths = preflight(rows, tok, args.max_seq_length)
            chosen = sorted(
                zip(lengths, rows, strict=True), key=lambda pair: pair[0], reverse=True
            )[:count]
            (small / f"{split}.jsonl").write_text(
                "".join(json.dumps(r, ensure_ascii=False) + "\n" for _, r in chosen)
            )
        cfg = configuration(
            model,
            small.resolve(),
            args.output / "run",
            28,
            16,
            args.batch_size,
            2,
            args.max_seq_length,
        )
        cfg.update(steps_per_report=1, val_batches=1)
        print(json.dumps(train(cfg, args.output / "run"), indent=2))
    elif args.command == "evaluate":
        from parser_lab.evaluation import evaluate

        receipt = None
        if args.split == "acceptance":
            if not args.freeze_file:
                p.error("Final acceptance requires --freeze-file after development selection")
            frozen = json.loads(args.freeze_file.read_text())
            identity = digest(args.adapter / "adapters.safetensors") if args.adapter else None
            if (
                frozen["model"] != models[args.model]
                or frozen["acceptance_sha256"] != digest(args.data / "acceptance.jsonl")
                or identity not in frozen["candidates"]
                or frozen["samples"] != args.samples
            ):
                raise ValueError("Acceptance protocol/candidate mismatch")
            receipt = args.freeze_file.with_name(
                args.freeze_file.stem + "-" + (identity or "base") + ".receipt.json"
            )
            if receipt.exists():
                raise ValueError(
                    "Acceptance already consumed for this candidate; retain it as final evidence"
                )
        report = evaluate(
            ROOT / models[args.model]["local_path"],
            args.adapter,
            args.data,
            args.split,
            args.output,
            args.quantpilot,
            args.samples,
        )
        if receipt:
            receipt.write_text(
                json.dumps(
                    {
                        "output": str(args.output),
                        "report_sha256": digest(args.output / "summary.json"),
                    },
                    indent=2,
                )
                + "\n"
            )
        print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
