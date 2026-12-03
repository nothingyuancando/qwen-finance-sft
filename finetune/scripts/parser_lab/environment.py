"""Python interface to real schema/parser validation and generated-token-only rollouts."""

import copy
import json
import subprocess
from pathlib import Path

from parser_lab.rewards import grade


class Contract:
    def __init__(self, quantpilot):
        self.process = subprocess.Popen(
            [
                "node",
                str(Path(__file__).parents[1] / "parser_contract_bridge.cjs"),
                str(Path(quantpilot).resolve()),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
        self.snapshot = self.request(op="contract")

    def request(self, **value):
        self.process.stdin.write(json.dumps(value, ensure_ascii=False) + "\n")
        self.process.stdin.flush()
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError("Production parser bridge exited")
        result = json.loads(line)
        if not result["ok"]:
            raise RuntimeError(result.get("error"))
        return result

    def check(self, row, payload):
        if row["_meta"].get("contract_sha256") != self.snapshot["sourceSha256"]:
            raise ValueError(
                "Dataset/production parser source drift; rebuild or use pinned runtime"
            )
        return self.request(
            query=row["_meta"]["query"],
            referenceTime=row["_meta"]["referenceTime"],
            payload=payload,
        )["result"]

    def close(self):
        self.process.stdin.close()
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.process.terminate()
            self.process.wait(timeout=5)


def rollout(model, tokenizer, row, config, contract, temperature=1.0):
    from mlx_lm import stream_generate
    from mlx_lm.sample_utils import make_sampler

    messages = copy.deepcopy(row["messages"][:-1])
    events, accepted, stop = [], False, "turn_limit"
    for turn in range(config["max_turns"]):
        prompt = tokenizer.apply_chat_template(
            messages,
            tools=row["tools"],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        if len(prompt) + config["max_new_tokens"] > config["max_seq_length"]:
            if not events:
                raise ValueError("Initial input exceeds budget; never truncate")
            stop = "context_limit"
            break
        tokens, sampled_logps = [], []
        for response in stream_generate(
            model,
            tokenizer,
            prompt=prompt,
            max_tokens=config["max_new_tokens"],
            sampler=make_sampler(temp=temperature),
        ):
            tokens.append(response.token)
            if hasattr(response, "logprobs"):
                sampled_logps.append(float(response.logprobs[response.token].item()))
        text = tokenizer.decode(tokens[:-1] if tokens[-1] in tokenizer.eos_token_ids else tokens)
        event = {
            "prompt": prompt,
            "tokens": tokens,
            "text": text,
            "sampled_logps": sampled_logps,
            "truncated": response.finish_reason != "stop",
        }
        events.append(event)
        scored = grade(row, text)
        runtime = None
        if scored["payload"] is not None:
            runtime = contract.check(row, scored["payload"])
        accepted = (
            bool(runtime and runtime.get("ok"))
            and scored["literal_safe"]
            and not event["truncated"]
        )
        if event["truncated"]:
            stop = "truncated"
            break
        if accepted:
            stop = "accepted"
            break
        # Feedback is actual production validation or literal/schema validation, not the gold grader.
        if scored["payload"] is None:
            stop = "invalid_tool_output"
            break
        call = {"name": "emit_query_rewrite_semantics", "arguments": scored["payload"]}
        cid = f"feedback-{turn}"
        messages += [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": cid, "type": "function", "function": call}],
            },
            {
                "role": "tool",
                "tool_call_id": cid,
                "content": json.dumps(
                    {"runtime": runtime, "validation_error": scored["feedback"]}, ensure_ascii=False
                ),
            },
        ]
    correct = bool(events and accepted and scored["correct"] and not events[-1]["truncated"])
    return {
        "events": events,
        "correct": correct,
        "accepted": accepted,
        "runtime_accepted": bool(runtime and runtime.get("ok")),
        "grade": scored,
        "stop": stop,
        "reward": float(correct),
        "length": sum(len(e["tokens"]) for e in events),
        "truncated": any(e["truncated"] for e in events),
    }
