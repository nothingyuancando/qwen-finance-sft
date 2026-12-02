"""Native MLX on-policy, multi-turn GRPO smoke trainer using real QuantPilot tools.

Sequential groups/rollouts keep the 8B quantized base on one Mac. This is a small
reference implementation, not TRL, distributed training, or full-agent RLHF.
"""
import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

import yaml
from grpo_math import completion_logps, group_advantages, parse_calls, token_objective


class Environment:
    def __init__(self, quantpilot, directory, manifest, split):
        bridge = Path(__file__).with_name("quantpilot_grpo_env.mts")
        self.log = (directory.parent / "environment-stderr.log").open("w")
        self.process = subprocess.Popen(
            ["node", "--import", "tsx", str(bridge), str(quantpilot), str(directory),
             str(manifest), split], cwd=quantpilot, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=self.log, text=True, bufsize=1)

    def rpc(self, **request):
        self.process.stdin.write(json.dumps(request, ensure_ascii=False) + "\n")
        self.process.stdin.flush()
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError("Environment exited; see environment-stderr.log")
        response = json.loads(line)
        if not response["ok"]:
            raise RuntimeError(response.get("infrastructureError", response))
        return response

    def close(self):
        self.process.stdin.close()
        try:
            self.process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.process.terminate()
            self.process.wait(timeout=10)
        self.log.close()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    import mlx.core as mx
    import mlx.optimizers as optim
    from mlx import nn
    from mlx.utils import tree_flatten, tree_map
    from mlx_lm import load, stream_generate
    from mlx_lm.sample_utils import make_sampler
    from mlx_lm.tuner.trainer import grad_checkpoint
    from mlx_lm.tuner.utils import load_adapters

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--sample-only", action="store_true", help="Run/score policy rollouts without gradients")
    args = p.parse_args()
    config = yaml.safe_load(args.config.read_text())
    if config.get("temperature", 1.0) != 1.0:
        raise ValueError("This implementation uses full-support temperature=1 sampling to match policy logps")
    if config["group_size"] < 2 or config["groups"] < 1:
        raise ValueError("Need at least two rollouts/group and one group")
    manifest, initial = Path(config["tasks"]).resolve(), Path(config["initial_adapter"]).resolve()
    tasks = json.loads(manifest.read_text())
    if not tasks or any(t["split"] != "train" or not t["id"].startswith("grpo-train-") for t in tasks):
        raise ValueError("Training accepts only the new GRPO train split")
    output = Path(config["output"]).resolve()
    if output == initial or output.is_relative_to(initial):
        raise ValueError("Output must not overwrite or be inside the SFT checkpoint")
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    initial_sha = sha(initial / "adapters.safetensors")
    (output / "run-config.json").write_text(json.dumps({**config, "sample_only": args.sample_only,
        "initial_adapter_sha256": initial_sha, "task_manifest_sha256": sha(manifest),
        "dropout_disabled_for_policy_consistency": True,
        "algorithm": "token-clipped GRPO, group population std, per-trajectory token mean, sampled k3 KL",
        "trainer_sha256": sha(__file__), "math_sha256": sha(Path(__file__).with_name('grpo_math.py'))},
        ensure_ascii=False, indent=2) + "\n")
    mx.random.seed(config["seed"])
    print("Loading frozen quantized base and existing SFT LoRA", flush=True)
    model, tokenizer = load(config["model"])
    model.freeze()
    load_adapters(model, str(initial))
    model.eval()  # Deterministic dropout for sampling, old/ref logps, and gradients.
    if config.get("grad_checkpoint", True):
        grad_checkpoint(model.layers[0])
    reference = tree_map(lambda a: mx.array(a), model.trainable_parameters())
    mx.eval(reference)
    if not tree_flatten(reference):
        raise ValueError("No trainable LoRA parameters")
    optimizer = optim.Adam(learning_rate=config["learning_rate"])
    env = Environment(Path(config["quantpilot"]).resolve(), output / "episodes", manifest, "train")
    updates, reports = 0, []

    def loss_fn(m, event, advantage, denominator):
        current = completion_logps(m, event["prompt"], event["tokens"])
        objective = token_objective(current, event["old"], event["reference"], advantage,
                                    config["clip_epsilon"], config["beta"])
        return mx.sum(objective) / denominator

    value_grad = nn.value_and_grad(model, loss_fn)
    try:
        for group in range(config["groups"]):
            task = tasks[group % len(tasks)]
            trajectories, first_state = [], None
            for member in range(config["group_size"]):
                rid = f"group-{group:03d}-member-{member:02d}"
                state = env.rpc(op="reset", task=task["id"], rollout=rid,
                                recoveryPrefix=config.get("recovery_prefix", True))
                state_identity = json.dumps(state, sort_keys=True)
                if first_state is None:
                    first_state = state_identity
                if state_identity != first_state:
                    raise ValueError("Group members have different observable starting states")
                events, terminal, stop = [], False, "turn_limit"
                for turn in range(config["max_turns"]):
                    prompt = tokenizer.apply_chat_template(state["messages"], tools=state["tools"],
                        tokenize=True, add_generation_prompt=True, enable_thinking=False)
                    if len(prompt) + config["max_new_tokens"] > config["max_seq_length"]:
                        if not events:
                            raise ValueError("Initial prompt exceeds context budget; no silent truncation")
                        stop = "context_limit"
                        break
                    tokens, old_logps = [], []
                    for response in stream_generate(model, tokenizer, prompt=prompt,
                            max_tokens=config["max_new_tokens"], sampler=make_sampler(temp=1.0)):
                        tokens.append(response.token)
                        old_logps.append(float(response.logprobs[response.token].item()))
                    text = tokenizer.decode(tokens)
                    event = {"prompt": prompt, "tokens": tokens, "old": mx.array(old_logps),
                             "generated_text": text, "finish_reason": response.finish_reason}
                    events.append(event)
                    # A truncated/invalid assistant response gets no hand-authored repair.
                    if response.finish_reason != "stop":
                        stop = "token_limit"
                        break
                    try:
                        calls = parse_calls(text)
                    except (ValueError, TypeError):
                        stop = "invalid_tool_output"
                        break
                    for call in calls:
                        result = env.rpc(op="step", rollout=rid, call=call)
                        state["messages"] = result["messages"]
                        terminal = result["terminal"]
                        if terminal:
                            break
                    if terminal:
                        stop = "submitted"
                        break
                score = env.rpc(op="score", rollout=rid)
                serial = [{k: v for k, v in event.items() if k != "old"} for event in events]
                (output / "episodes" / rid / "policy-tokens.json").write_text(json.dumps(serial, ensure_ascii=False) + "\n")
                trajectories.append({"events": events, "score": score, "stop": stop})
                print(json.dumps({"group": group, "member": member, "task": task["id"],
                    "reward": score["reward"], "passed": score["passed"], "stop": stop}, ensure_ascii=False), flush=True)
                mx.clear_cache()
            rewards = [t["score"]["reward"] for t in trajectories]
            advantages = group_advantages(rewards)
            report = {"group": group, "task": task["id"], "rewards": rewards,
                      "advantages": advantages, "updated": False,
                      "passed": sum(t["score"]["passed"] for t in trajectories)}
            if args.sample_only or not any(advantages):
                report["skip_reason"] = "sample_only" if args.sample_only else "zero_reward_variance"
            else:
                # Freeze full-sequence old-policy likelihoods BEFORE any optimizer step.
                # KV-cached sampling and full teacher forcing can differ numerically;
                # do not use those kernel differences as a policy-update likelihood ratio.
                sampling_drifts = []
                for trajectory in trajectories:
                    for event in trajectory["events"]:
                        sampled = event["old"]
                        event["old"] = completion_logps(model, event["prompt"], event["tokens"])
                        drift = mx.abs(event["old"] - sampled)
                        mx.eval(event["old"], drift)
                        sampling_drifts.extend(drift.tolist())
                        mx.clear_cache()
                sampling_max = max(sampling_drifts)
                sampling_mean = sum(sampling_drifts) / len(sampling_drifts)
                if sampling_max > 1.0 or sampling_mean > 0.05:
                    raise RuntimeError(f"Excessive cached/full sampling logp drift: {sampling_max=}, {sampling_mean=}")
                current_parameters = model.trainable_parameters()
                model.update(reference)
                for trajectory in trajectories:
                    for event in trajectory["events"]:
                        event["reference"] = completion_logps(model, event["prompt"], event["tokens"])
                        mx.eval(event["reference"])
                        mx.clear_cache()
                model.update(current_parameters)
                gradients, total_loss, max_old_drift = None, 0.0, 0.0
                for trajectory, advantage in zip(trajectories, advantages, strict=True):
                    denominator = sum(len(e["tokens"]) for e in trajectory["events"]) * len(trajectories)
                    for event in trajectory["events"]:
                        recomputed = completion_logps(model, event["prompt"], event["tokens"])
                        drift = float(mx.max(mx.abs(recomputed - event["old"])).item())
                        max_old_drift = max(max_old_drift, drift)
                        loss, grad = value_grad(model, event, advantage, denominator)
                        mx.eval(loss, grad)
                        total_loss += float(loss.item())
                        gradients = grad if gradients is None else tree_map(lambda a, b: a + b, gradients, grad)
                        mx.eval(gradients)
                        mx.clear_cache()
                if max_old_drift > 0.001:
                    raise RuntimeError(f"Frozen old-policy/recompute drift {max_old_drift}; refusing an inconsistent update")
                gradients, norm = optim.clip_grad_norm(gradients, max_norm=config["max_grad_norm"])
                norm = float(norm.item())
                if not (0 < norm < float('inf')) or not (-float('inf') < total_loss < float('inf')):
                    raise RuntimeError("Zero/nonfinite gradient or loss")
                optimizer.update(model, gradients)
                mx.eval(model.trainable_parameters(), optimizer.state)
                updates += 1
                report.update(updated=True, loss=total_loss, gradient_norm=norm, max_old_logp_drift=max_old_drift,
                              sampling_full_logp_drift_max=sampling_max, sampling_full_logp_drift_mean=sampling_mean)
                checkpoint = output / f"step-{updates:04d}"
                checkpoint.mkdir()
                mx.save_safetensors(str(checkpoint / "adapters.safetensors"), dict(tree_flatten(model.trainable_parameters())))
                adapter_config = json.loads((initial / "adapter_config.json").read_text())
                adapter_config.update(adapter_path=str(checkpoint), grpo_run=str(output), grpo_updates=updates)
                (checkpoint / "adapter_config.json").write_text(json.dumps(adapter_config, indent=2) + "\n")
                report["adapter_sha256"] = sha(checkpoint / "adapters.safetensors")
            reports.append(report)
            (output / "groups.json").write_text(json.dumps(reports, ensure_ascii=False, indent=2) + "\n")
            print(json.dumps(report, ensure_ascii=False), flush=True)
            mx.clear_cache()
        if sha(initial / "adapters.safetensors") != initial_sha:
            raise RuntimeError("Initial SFT adapter changed")
        summary = {"status": "complete", "updates": updates, "groups": len(reports),
                   "rollouts": config["group_size"] * len(reports),
                   "sample_only": args.sample_only, "wall_seconds": time.monotonic() - started,
                   "peak_memory_bytes": mx.get_peak_memory(),
                   "claim": "Pipeline smoke only; no effectiveness claim. Zero-variance groups skip updates."}
        (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary), flush=True)
    except BaseException as error:
        (output / "run-error.json").write_text(json.dumps({"status": "invalid_or_incomplete", "error": str(error), "updates": updates}) + "\n")
        raise
    finally:
        env.close()


if __name__ == "__main__":
    main()
