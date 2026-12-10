"""Score full dialogues with a sequence-classification reward model."""

import torch


def _device(model):
    try:
        return model.device
    except Exception:
        return next(model.parameters()).device


def score_texts(model, tokenizer, texts: list[str], max_length: int, batch_size: int = 4) -> list[float]:
    """Left-truncate so the answer at the end of the dialogue is what gets scored."""
    model.eval()
    scores: list[float] = []
    encoded = []
    for text in texts:
        ids = tokenizer(text, add_special_tokens=True, truncation=False)["input_ids"]
        encoded.append(list(ids[-max_length:]))
    pad_id = tokenizer.pad_token_id
    for start in range(0, len(encoded), batch_size):
        batch = encoded[start : start + batch_size]
        width = max(len(ids) for ids in batch)
        input_ids = []
        attention_mask = []
        for ids in batch:
            pad = width - len(ids)
            input_ids.append(ids + [pad_id] * pad)
            attention_mask.append([1] * len(ids) + [0] * pad)
        device = _device(model)
        inputs = {
            "input_ids": torch.tensor(input_ids, device=device),
            "attention_mask": torch.tensor(attention_mask, device=device),
        }
        with torch.no_grad():
            logits = model(**inputs).logits.view(-1)
        scores.extend(float(value) for value in logits.detach().float().cpu())
    return scores
