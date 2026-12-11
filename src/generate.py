"""Batched generation. Prompts are left-truncated so the Assistant tag is kept."""

import torch


def _device(model):
    try:
        return model.device
    except Exception:
        return next(model.parameters()).device


def _prompt_ids(tokenizer, prompt: str, max_prompt_length: int) -> list[int]:
    ids = tokenizer(prompt, add_special_tokens=True, truncation=False)["input_ids"]
    if len(ids) > max_prompt_length:
        ids = ids[-max_prompt_length:]
    return list(ids)


def generate_continuations(
    model,
    tokenizer,
    prompts: list[str],
    max_new_tokens: int,
    max_prompt_length: int,
    do_sample: bool,
    temperature: float | None = None,
    num_return_sequences: int = 1,
    batch_size: int = 16,
) -> list[list[str]]:
    """Return `num_return_sequences` continuations for each prompt, prompt text removed."""
    model.eval()
    tokenizer.padding_side = "left"
    device = _device(model)
    pad_id = tokenizer.pad_token_id
    grouped: list[list[str]] = []
    for start in range(0, len(prompts), batch_size):
        batch = prompts[start : start + batch_size]
        encoded = [_prompt_ids(tokenizer, prompt, max_prompt_length) for prompt in batch]
        width = max(len(ids) for ids in encoded)
        input_ids = []
        attention_mask = []
        for ids in encoded:
            pad = width - len(ids)
            input_ids.append([pad_id] * pad + ids)
            attention_mask.append([0] * pad + [1] * len(ids))
        inputs = {
            "input_ids": torch.tensor(input_ids, device=device),
            "attention_mask": torch.tensor(attention_mask, device=device),
        }
        generate_kwargs = {
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            "pad_token_id": pad_id,
            "num_return_sequences": num_return_sequences,
        }
        if do_sample:
            generate_kwargs["temperature"] = temperature
        with torch.no_grad():
            output = model.generate(**inputs, **generate_kwargs)
        for row_index in range(len(batch)):
            samples = []
            for sample_index in range(num_return_sequences):
                sequence = output[row_index * num_return_sequences + sample_index]
                text = tokenizer.decode(sequence[width:], skip_special_tokens=True).rstrip()
                samples.append(text)
            grouped.append(samples)
    return grouped
