"""4-bit loading and the pad token. Compute dtype is fp16 for T4 and P100."""

import torch
from transformers import BitsAndBytesConfig


def bnb_4bit_config() -> BitsAndBytesConfig:
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )


def set_pad_token(tokenizer, model=None):
    if tokenizer.eos_token is None:
        raise ValueError("tokenizer has no eos token to use as pad")
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.pad_token_id = tokenizer.eos_token_id
    if model is not None:
        model.config.pad_token_id = tokenizer.pad_token_id
        generation = getattr(model, "generation_config", None)
        if generation is not None:
            generation.pad_token_id = tokenizer.pad_token_id
    return tokenizer
