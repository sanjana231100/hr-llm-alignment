"""ROUGE-L, baseline-rescaled BERTScore, and perplexity of the reference answer."""

import math

import torch
from rouge_score import rouge_scorer

from src.formatting import ASSISTANT_MARK, format_completion
from src.sft.masking import labels_from_mask, prepare_completion_example


def mean_rouge_l(predictions: list[str], references: list[str]) -> float | None:
    if not predictions:
        return None
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    scores = []
    for prediction, reference in zip(predictions, references):
        scores.append(scorer.score(reference.strip(), prediction.strip())["rougeL"].fmeasure)
    return sum(scores) / len(scores)


def mean_bert_score(predictions: list[str], references: list[str]) -> float | None:
    if not predictions:
        return None
    from bert_score import score as bert_score

    _precision, _recall, f1 = bert_score(
        [prediction.strip() for prediction in predictions],
        [reference.strip() for reference in references],
        lang="en",
        rescale_with_baseline=True,
        verbose=False,
    )
    if f1.numel() == 0:
        return None
    return float(f1.mean())


def reference_perplexity(model, tokenizer, prompts: list[str], answers: list[str], max_length: int) -> float | None:
    """Token-weighted perplexity of the reference answers. Prompt tokens are ignored."""
    model.eval()
    template_ids = tokenizer(ASSISTANT_MARK, add_special_tokens=False, truncation=False)["input_ids"]
    total_nll = 0.0
    total_tokens = 0
    device = model.device if hasattr(model, "device") else next(model.parameters()).device
    for prompt, answer in zip(prompts, answers):
        completion = format_completion(answer)
        full = prompt + completion
        input_ids = tokenizer(full, add_special_tokens=True, truncation=False)["input_ids"]
        prompt_ids = tokenizer(prompt, add_special_tokens=True, truncation=False)["input_ids"]
        example = prepare_completion_example(input_ids, template_ids, prompt_ids, max_length, eos_id=None)
        labels = labels_from_mask(example["input_ids"], example["completion_mask"])
        shifted = labels[1:]
        token_count = sum(token != -100 for token in shifted)
        if token_count == 0:
            continue
        batch = {
            "input_ids": torch.tensor([example["input_ids"]], device=device),
            "labels": torch.tensor([labels], device=device),
        }
        with torch.no_grad():
            loss = model(**batch).loss
        total_nll += float(loss.item()) * token_count
        total_tokens += token_count
    if total_tokens == 0:
        return None
    return math.exp(total_nll / total_tokens)
