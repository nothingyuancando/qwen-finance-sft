"""Native MLX GRPO/DAPO adapter trainer; bounded online sampling, no value/reward model."""

import json
import math
import random
import time
from pathlib import Path

from parser_lab.algorithms import (
    advantages,
    group_kind,
    loss_denominators,
    objective,
    retain_group,
    soft_overlong,
    token_stats,
)
from parser_lab.data import digest, load_rows, preflight
from parser_lab.environment import Contract, rollout
from parser_lab.protocol import VARIANTS
from parser_lab.rewards import semantic_signature


def train(config):
    import mlx.core as mx
    import mlx.optimizers as optim
    from mlx import nn
    from mlx.utils import tree_flatten, tree_map
    from mlx_lm import load
    from mlx_lm.tuner.trainer import grad_checkpoint
    from mlx_lm.tuner.utils import load_adapters

    cfg = {**config, **VARIANTS[config["variant"]]}
    tools_mode = cfg.get("environment") in {"quantpilot_tools", "finance_quick", "finance_formal"}
    if any(
        cfg[k] < 1
        for k in ["batches", "policy_epochs", "prompts_per_batch", "max_turns", "max_new_tokens"]
    ):
        raise ValueError("Positive rollout and update budgets required")
    if (
        cfg["max_new_tokens"] >= cfg["max_seq_length"]
        or cfg["learning_rate"] <= 0
        or cfg["beta"] < 0
    ):
        raise ValueError("Invalid sequence/optimizer/KL settings")
    if cfg["temperature"] != 1 or cfg["group_size"] < 2 or cfg["max_turns"] < 1:
        raise ValueError("Use temperature=1, full-support sampling, group>=2, turns>=1")
    if (
        cfg["max_attempts"] < cfg["batches"] * cfg["prompts_per_batch"]
        or cfg["max_sampled_tokens"] < 1
    ):
        raise ValueError("Invalid update/rollout budget")
    if cfg.get("reward_mode", "semantic") not in ["semantic", "format_only"]:
        raise ValueError("Unknown reward mode")
    if cfg.get("reward_mode") == "format_only" and cfg.get("dynamic_sampling"):
        raise ValueError("Format-reward diagnostic uses vanilla sampling only")
    if cfg.get("budget_mode", "batches") not in ["batches", "samples"]:
        raise ValueError("Unknown budget mode")
    output = Path(cfg["output"])
    if output.exists():
        raise ValueError("Choose a fresh output directory")
    initial = Path(cfg["initial_adapter"])
    expected = json.loads((initial / "adapter_config.json").read_text())
    if Path(expected["model"]).resolve() != Path(cfg["model"]).resolve():
        raise ValueError("SFT adapter belongs to a different model")
    data_path = Path(cfg["tasks"]) if tools_mode else Path(cfg["data"]) / "train.jsonl"
    rows = json.loads(data_path.read_text()) if tools_mode else load_rows(data_path)
    split = lambda r: r["split"] if tools_mode else r["_meta"]["split"]
    if not rows or any(split(r) != "train" for r in rows):
        raise ValueError("Training accepts train split only")
    if tools_mode and (
        cfg.get("reward_mode", "semantic") != "semantic"
        or any(not r["id"].startswith("grpo-train-") for r in rows)
    ):
        raise ValueError("Tool training requires dedicated train tasks and execution rewards")
    random.Random(cfg["seed"]).shuffle(rows)
    output.mkdir(parents=True)
    start = time.monotonic()
    mx.random.seed(cfg["seed"])
    model, tokenizer = load(cfg["model"])
    model.freeze()
    load_adapters(model, str(initial))
    model.eval()  # Disable adapter dropout consistently in rollout and likelihood recompute.
    if not tools_mode:
        preflight(rows, tokenizer, cfg["max_seq_length"])
    grad_checkpoint(model.layers[0])
    reference = tree_map(lambda a: mx.array(a), model.trainable_parameters())
    mx.eval(reference)
    optimizer = optim.Adam(cfg["learning_rate"])
    if tools_mode:
        from agentic_benchmark import runtime_hashes

        if cfg.get("environment") == "finance_formal":
            from finance_formal_env import TrainingEnvironment

            bridge = TrainingEnvironment(cfg, output)
        elif cfg.get("environment") == "finance_quick":
            from finance_quick_env import TrainingEnvironment

            bridge = TrainingEnvironment(cfg, output)
        else:
            from agentic_tools import ToolTrainingEnvironment

            bridge = ToolTrainingEnvironment(cfg, output)
        source_hash = runtime_hashes(Path(cfg["quantpilot"]).resolve())
    else:
        bridge = Contract(cfg["quantpilot"])
        source_hash = bridge.snapshot["sourceSha256"]
    protocol = {
        **cfg,
        "data_sha256": digest(data_path),
        "initial_adapter_sha256": digest(initial / "adapters.safetensors"),
        "production_source_sha256": source_hash,
        "variant_definition": VARIANTS[cfg["variant"]],
        "trainer_source_sha256": digest(__file__),
        "algorithm_source_sha256": digest(Path(__file__).with_name("algorithms.py")),
        "reward_source_sha256": digest(Path(__file__).with_name("rewards.py")),
        "notes": "Business adaptation of four DAPO mechanisms; fixed KL across variants, not original large-scale math recipe.",
    }
    if tools_mode:
        protocol["tool_rollout_source_sha256"] = digest(
            Path(__file__).parents[1] / "agentic_tools.py"
        )
        if cfg.get("environment") in {"finance_quick", "finance_formal"}:
            protocol["reward_source_sha256"] = digest(
                Path(__file__).parents[1]
                / (
                    "finance_formal_env.py"
                    if cfg["environment"] == "finance_formal"
                    else "finance_quick_env.py"
                )
            )
            protocol["snapshot_sha256"] = digest(cfg["snapshots"])
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    history, updated, sampled_tokens = [], 0, 0

    # Always preserve sampled model outputs and token IDs; grader labels never enter feedback.
    def loss_fn(m, event, advantage, denominator):
        current, _ = token_stats(m, event["prompt"], event["tokens"])
        loss, _, _ = objective(
            current,
            event["old"],
            event["reference"],
            advantage,
            cfg["clip_low"],
            cfg.get("clip_high", cfg["clip_low"]),
            cfg["beta"],
        )
        return loss.sum() / denominator

    value_grad = nn.value_and_grad(model, loss_fn)
    try:
        pending, sampled_groups, batches, attempts = [], 0, 0, []
        while (
            (cfg.get("budget_mode") == "samples" or batches < cfg["batches"])
            and sampled_groups < cfg["max_attempts"]
            and sampled_tokens < cfg["max_sampled_tokens"]
        ):
            row = rows[sampled_groups % len(rows)]
            cfg["actor_version"] = f"{protocol['initial_adapter_sha256']}:update-{updated}"
            trajectories = []
            for _ in range(cfg["group_size"]):
                trajectory = (
                    bridge.sample(model, tokenizer, row, cfg)
                    if tools_mode
                    else rollout(model, tokenizer, row, cfg, bridge)
                )
                if cfg.get("reward_mode") == "format_only":
                    trajectory["reward"] = float(trajectory["grade"]["format_valid"])
                trajectories.append(trajectory)
                sampled_tokens += trajectory["length"]
                mx.clear_cache()
            if tools_mode and len({t["initial_state_sha256"] for t in trajectories}) != 1:
                raise ValueError("Group members have different tool-environment starting states")
            kind = group_kind([t["correct"] for t in trajectories])
            rewards = [t["reward"] for t in trajectories]
            if cfg.get("overlong_shaping"):
                for i, t in enumerate(trajectories):
                    penalties = [
                        soft_overlong(
                            len(e["tokens"]), cfg["max_new_tokens"], cfg["overlong_buffer"]
                        )
                        for e in t["events"]
                    ]
                    rewards[i] += sum(penalties) / max(1, len(penalties))
            adv = advantages(rewards)
            mean = sum(rewards) / len(rewards)
            std = math.sqrt(sum((r - mean) ** 2 for r in rewards) / len(rewards))
            with (output / "rollouts.jsonl").open("a") as f:
                f.write(
                    json.dumps(
                        {
                            "group": sampled_groups,
                            "query": row["user"] if tools_mode else row["_meta"]["query"],
                            "trajectories": trajectories,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            attempt_record = {
                "group": sampled_groups,
                "kind": kind,
                "rewards": rewards,
                "advantages": adv,
                "reward_std": std,
                "lengths": [t["length"] for t in trajectories],
                "truncated": sum(t["truncated"] for t in trajectories),
                "retained": (not cfg.get("dynamic_sampling", False) or std >= 1e-8)
                if tools_mode
                else retain_group(kind, cfg.get("dynamic_sampling", False)),
            }
            semantics = {
                t["action_signature"] if tools_mode else semantic_signature(t["grade"]["payload"])
                for t in trajectories
            }
            attempt_record["semantic_unique_fraction"] = len(semantics) / len(trajectories)
            sampled_groups += 1
            attempts.append(attempt_record)
            (output / "sampling.json").write_text(json.dumps(attempts, indent=2) + "\n")
            print(json.dumps(attempt_record), flush=True)
            if attempt_record["retained"]:
                for t, advantage in zip(trajectories, adv, strict=True):
                    t["advantage"] = advantage
                pending.extend(trajectories)
            at_budget = (
                sampled_groups >= cfg["max_attempts"] or sampled_tokens >= cfg["max_sampled_tokens"]
            )
            # Vanilla includes homogeneous groups in a batch (zero PG, still KL).
            # Dynamic sampling refills until the same number of mixed prompt groups.
            if not pending or (
                len(pending) < cfg["prompts_per_batch"] * cfg["group_size"] and not at_budget
            ):
                continue
            usable = [
                t
                for t in pending
                if t["events"] and not (cfg.get("filter_truncated") and t["truncated"])
            ]
            record = {
                "batch": batches,
                "groups_sampled_total": sampled_groups,
                "sampled_tokens_total": sampled_tokens,
                "actual_updates": 0,
                "epochs": [],
            }
            batches += 1
            if not usable:
                record["skip_reason"] = "no_untruncated_trajectory"
                pending = []
                history.append(record)
                (output / "metrics.json").write_text(json.dumps(history, indent=2) + "\n")
                continue
            entropy_values, numerical_drifts = [], []
            for t in usable:
                for e in t["events"]:
                    e["old"], entropy = token_stats(model, e["prompt"], e["tokens"])
                    mx.eval(e["old"], entropy)
                    if e["sampled_logps"]:
                        numerical_drifts += mx.abs(e["old"] - mx.array(e["sampled_logps"])).tolist()
                    entropy_values += entropy.tolist()
                    mx.clear_cache()
            current_weights = model.trainable_parameters()
            model.update(reference)
            for t in usable:
                for e in t["events"]:
                    e["reference"], _ = token_stats(model, e["prompt"], e["tokens"])
                    mx.eval(e["reference"])
                    mx.clear_cache()
            model.update(current_weights)
            if cfg.get("environment") == "finance_formal":
                with (output / "policy-replay.jsonl").open("a") as replay:
                    for t in usable:
                        for e in t["events"]:
                            replay.write(
                                json.dumps(
                                    {
                                        **e,
                                        "old": e["old"].tolist(),
                                        "reference": e["reference"].tolist(),
                                        "advantage": t["advantage"],
                                        "reference_policy_sha256": protocol[
                                            "initial_adapter_sha256"
                                        ],
                                    }
                                )
                                + "\n"
                            )
            record["entropy"] = sum(entropy_values) / len(entropy_values)
            if numerical_drifts:
                record["cached_full_logp_drift_mean"] = sum(numerical_drifts) / len(
                    numerical_drifts
                )
                record["cached_full_logp_drift_max"] = max(numerical_drifts)
                if (
                    record["cached_full_logp_drift_mean"] > 0.05
                    or record["cached_full_logp_drift_max"] > 1
                ):
                    raise RuntimeError(
                        "Excessive cached/full likelihood discrepancy; refusing update"
                    )
            denominators = loss_denominators(
                [t["length"] for t in usable], cfg.get("token_level_loss", False)
            )
            # Multiple epochs reuse FROZEN old logps; Clip-Higher can actually act
            # after the first update, instead of being an always-ratio=1 no-op.
            for epoch in range(cfg["policy_epochs"]):
                gradients, total_loss, kl_values, clips = None, 0.0, [], []
                for t, denominator in zip(usable, denominators, strict=True):
                    for e in t["events"]:
                        current, _ = token_stats(model, e["prompt"], e["tokens"])
                        _, kl, ratios = objective(
                            current,
                            e["old"],
                            e["reference"],
                            t["advantage"],
                            cfg["clip_low"],
                            cfg.get("clip_high", cfg["clip_low"]),
                            cfg["beta"],
                        )
                        mx.eval(kl, ratios)
                        kl_values += kl.tolist()
                        clips += (
                            (ratios < 1 - cfg["clip_low"])
                            | (ratios > 1 + cfg.get("clip_high", cfg["clip_low"]))
                        ).tolist()
                        loss, grad = value_grad(model, e, t["advantage"], denominator)
                        mx.eval(loss, grad)
                        total_loss += float(loss.item())
                        gradients = (
                            grad
                            if gradients is None
                            else tree_map(lambda a, b: a + b, gradients, grad)
                        )
                        mx.eval(gradients)
                        mx.clear_cache()
                gradients, norm = optim.clip_grad_norm(gradients, max_norm=1.0)
                norm = float(norm.item())
                if not 0 <= norm < float("inf") or not -float("inf") < total_loss < float("inf"):
                    raise RuntimeError("Nonfinite gradient/loss")
                epoch_record = {
                    "epoch": epoch,
                    "loss": total_loss,
                    "gradient_norm": norm,
                    "kl": sum(kl_values) / len(kl_values),
                    "clip_fraction": sum(clips) / len(clips),
                }
                if norm > 0:
                    optimizer.update(model, gradients)
                    mx.eval(model.trainable_parameters(), optimizer.state)
                    updated += 1
                    record["actual_updates"] += 1
                    checkpoint = output / f"step-{updated:04d}"
                    checkpoint.mkdir()
                    mx.save_safetensors(
                        str(checkpoint / "adapters.safetensors"),
                        dict(tree_flatten(model.trainable_parameters())),
                    )
                    (checkpoint / "adapter_config.json").write_text(
                        json.dumps(
                            {
                                **expected,
                                "adapter_path": str(checkpoint),
                                "algorithm": cfg["variant"],
                                "rl_updates": updated,
                                "initial_sft_sha256": protocol["initial_adapter_sha256"],
                            },
                            indent=2,
                        )
                        + "\n"
                    )
                else:
                    epoch_record["skip_reason"] = "zero_gradient"
                record["epochs"].append(epoch_record)
            history.append(record)
            (output / "metrics.json").write_text(json.dumps(history, indent=2) + "\n")
            print(json.dumps(record), flush=True)
            pending = []
            mx.clear_cache()
        result = {
            "status": "complete",
            "updates": updated,
            "selected_checkpoint": str(output / f"step-{updated:04d}") if updated else str(initial),
            "checkpoint_is_unchanged_sft": updated == 0,
            "attempted_groups": sampled_groups,
            "raw_trajectories": sampled_groups * cfg["group_size"],
            "reward_varying_groups": sum(a["reward_std"] >= 1e-8 for a in attempts),
            "batches": batches,
            "budget_mode": cfg.get("budget_mode", "batches"),
            "discarded_partial_trajectories": len(pending),
            "group_size": cfg["group_size"],
            "sampled_tokens": sampled_tokens,
            "mixed_group_fraction": sum(a["kind"] == "mixed" for a in attempts) / len(attempts)
            if attempts
            else 0,
            "all_correct_fraction": sum(a["kind"] == "all_correct" for a in attempts)
            / len(attempts)
            if attempts
            else 0,
            "all_wrong_fraction": sum(a["kind"] == "all_wrong" for a in attempts) / len(attempts)
            if attempts
            else 0,
            "zero_reward_variance_fraction": sum(a["reward_std"] < 1e-8 for a in attempts)
            / len(attempts)
            if attempts
            else 0,
            "wall_seconds": time.monotonic() - start,
            "mlx_peak_memory_bytes": mx.get_peak_memory(),
            "scope": "Training diagnostics, not acceptance performance; max token budget may overshoot by one complete group.",
        }
        (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
        if digest(initial / "adapters.safetensors") != protocol["initial_adapter_sha256"]:
            raise RuntimeError("Initial SFT weights changed")
        return result
    except BaseException as error:
        (output / "error.json").write_text(
            json.dumps(
                {"status": "invalid_or_interrupted", "error": str(error), "updates": updated}
            )
            + "\n"
        )
        raise
    finally:
        bridge.close()
