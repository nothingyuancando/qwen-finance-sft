"""Finance policy variants and non-thinking tokenizer."""

VARIANTS = {
    "grpo": {},
    "clip_higher": {"clip_high": 0.28},
    "dynamic": {"dynamic_sampling": True},
    "token_loss": {"token_level_loss": True},
    "overlong": {"overlong_shaping": True, "filter_truncated": True},
    "dapo": {
        "clip_high": 0.28,
        "dynamic_sampling": True,
        "token_level_loss": True,
        "overlong_shaping": True,
        "filter_truncated": True,
    },
}


class NonThinkingTokenizer:
    """Use the same assistant prefill for MLX-LM SFT and non-thinking inference."""

    def __init__(self, tokenizer):
        self.base = tokenizer

    def __getattr__(self, name):
        return getattr(self.base, name)

    def apply_chat_template(self, *args, **kwargs):
        kwargs["enable_thinking"] = False
        return self.base.apply_chat_template(*args, **kwargs)
