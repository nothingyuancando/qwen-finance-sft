"""Shared finance SFT tokenization, masking and identity checks."""

import hashlib
import json
from pathlib import Path

from parser_lab.protocol import NonThinkingTokenizer


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def preflight(rows, tokenizer, maximum):
    from mlx_lm.tuner.datasets import ChatDataset

    tokenizer = NonThinkingTokenizer(tokenizer)
    lengths = []
    for row in rows:
        tokens, offset = ChatDataset([row], tokenizer, mask_prompt=True).process(row)
        if not 0 < offset < len(tokens) <= maximum:
            raise ValueError(
                f"Invalid mask or {len(tokens)} tokens exceeds {maximum}; do not truncate"
            )
        prefix = tokenizer.apply_chat_template(
            row["messages"][:-1],
            tools=row.get("tools"),
            add_generation_prompt=True,
            return_dict=False,
        )
        if tokens[:offset] != prefix:
            raise ValueError("Training/inference assistant prefix mismatch")
        lengths.append(len(tokens))
    return lengths
