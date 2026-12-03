"""Shared real-tool rollout for small-model training and artifact evaluation."""

import hashlib
import json
from pathlib import Path

from grpo_math import parse_calls
from train_quantpilot_grpo import Environment


def rollout(model, tokenizer, task, config, environment, temperature=1.0, rollout_id=None):
    from mlx_lm import stream_generate
    from mlx_lm.sample_utils import make_sampler

    state = environment.rpc(op="reset", rollout=rollout_id, task=task["id"], startMode="task")
    initial_sha = hashlib.sha256(
        json.dumps(state, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()
    events, actions, total, attempted, stop = [], [], 0, 0, "turn_limit"
    for _ in range(config["max_turns"]):
        prompt = tokenizer.apply_chat_template(
            state["messages"],
            tools=state["tools"],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        limit = min(config["max_new_tokens"], config["max_output_tokens"] - total)
        if limit <= 0:
            stop = "total_token_limit"
            break
        if len(prompt) + limit > config["max_seq_length"]:
            stop = "context_limit"
            break
        tokens, sampled = [], []
        for response in stream_generate(
            model,
            tokenizer,
            prompt=prompt,
            max_tokens=limit,
            sampler=make_sampler(temp=temperature),
        ):
            tokens.append(response.token)
            if hasattr(response, "logprobs"):
                sampled.append(float(response.logprobs[response.token].item()))
        if not tokens:
            raise RuntimeError("Model yielded no tokens")
        total += len(tokens)
        text = tokenizer.decode(tokens[:-1] if tokens[-1] in tokenizer.eos_token_ids else tokens)
        truncated = response.finish_reason != "stop"
        events.append(
            {
                "prompt": prompt,
                "tokens": tokens,
                "sampled_logps": sampled,
                "text": text,
                "truncated": truncated,
            }
        )
        if truncated:
            stop = "truncated"
            break
        try:
            calls = parse_calls(text)
        except (ValueError, TypeError):
            stop = "invalid_tool_output"
            break
        terminal = False
        for call in calls:
            if attempted >= config["max_calls"]:
                stop = "call_limit"
                break
            attempted += 1
            actions.append(call)
            result = environment.rpc(op="step", rollout=rollout_id, call=call)
            state["messages"] = result["messages"]
            terminal = result["terminal"]
            if terminal:
                stop = "submitted"
                break
        if terminal or stop == "call_limit":
            break
    score = environment.rpc(op="score", rollout=rollout_id, termination_reason=stop)
    if task.get("recovery") and not score.get("recoveryError"):
        raise ValueError("Recovery error not witnessed; unscorable environment")
    if score["generatedCalls"] != attempted:
        raise ValueError("Policy tool-attempt count mismatch")
    return {
        "events": events,
        "correct": score["passed"],
        "reward": score["reward"],
        "length": total,
        "truncated": any(e["truncated"] for e in events),
        "stop": stop,
        "score": score,
        "initial_state_sha256": initial_sha,
        "action_signature": json.dumps(actions, sort_keys=True, ensure_ascii=False),
    }


class ToolTrainingEnvironment:
    def __init__(self, config, directory):
        self.environment = Environment(
            Path(config["quantpilot"]).resolve(),
            directory / "episodes",
            Path(config["tasks"]).resolve(),
            "train",
        )
        self.counter = 0

    def sample(self, model, tokenizer, row, config):
        rid = f"train-rollout-{self.counter:05d}"
        self.counter += 1
        result = rollout(model, tokenizer, row, config, self.environment, rollout_id=rid)
        if not result["events"]:
            raise ValueError("Initial training input exceeds context budget; no truncation")
        return result

    def close(self):
        self.environment.close()
