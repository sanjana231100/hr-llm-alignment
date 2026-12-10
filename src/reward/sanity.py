"""Score HR test references against base-model answers with the reward model.

The base answers are generated first, then the reward model is loaded, so both
do not have to sit in GPU memory together.
"""

import argparse
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

from src.config import load_config
from src.data.hr_rows import load_split_rows
from src.formatting import format_completion, format_prompt
from src.generate import generate_continuations
from src.model_setup import bnb_4bit_config, set_pad_token
from src.reward.metrics import pairwise_accuracy
from src.reward.score import score_texts


def generate_base_answers(
    base_model: str,
    prompts: list[str],
    max_new_tokens: int,
    max_prompt_length: int,
) -> list[str]:
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    set_pad_token(tokenizer)
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        quantization_config=bnb_4bit_config(),
        device_map="auto",
        torch_dtype=torch.float16,
    )
    set_pad_token(tokenizer, model)
    answers = generate_continuations(
        model,
        tokenizer,
        prompts,
        max_new_tokens=max_new_tokens,
        max_prompt_length=max_prompt_length,
        do_sample=False,
        batch_size=2,
    )
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return [answer[0] if answer else "" for answer in answers]


def load_reward_model(merged_sft: str, adapter_path: str):
    tokenizer = AutoTokenizer.from_pretrained(adapter_path)
    set_pad_token(tokenizer)
    model = AutoModelForSequenceClassification.from_pretrained(
        merged_sft,
        num_labels=1,
        quantization_config=bnb_4bit_config(),
        device_map="auto",
        torch_dtype=torch.float16,
        ignore_mismatched_sizes=True,
    )
    set_pad_token(tokenizer, model)
    model.config.pad_token_id = tokenizer.pad_token_id
    model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()
    return model, tokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare reward scores of references and base answers.")
    parser.add_argument("--config", default="configs/reward_config.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    sanity = cfg.get("sanity") or {}
    rows = load_split_rows("test", sanity.get("split_dir", "data/splits"))
    prompts = [format_prompt(row["user"]) for row in rows]
    references = [format_completion(row["assistant"]) for row in rows]
    print(f"generating base answers for {len(prompts)} test prompts")
    base_answers = generate_base_answers(
        sanity.get("base_model", "mistralai/Mistral-7B-v0.1"),
        prompts,
        int(sanity.get("max_new_tokens", 256)),
        int(sanity.get("max_prompt_length", 256)),
    )
    model, tokenizer = load_reward_model(cfg["model"]["name"], sanity.get("reward_adapter", "./outputs/reward"))
    max_length = int(cfg["training"]["max_length"])
    reference_texts = [prompt + reference for prompt, reference in zip(prompts, references)]
    base_texts = [prompt + answer for prompt, answer in zip(prompts, base_answers)]
    reference_scores = score_texts(model, tokenizer, reference_texts, max_length)
    base_scores = score_texts(model, tokenizer, base_texts, max_length)
    accuracy = pairwise_accuracy(reference_scores, base_scores)
    output_path = Path(sanity.get("output_path", "eval/results/sanity/scores.jsonl"))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as handle:
        for row, reference, answer, ref_score, base_score in zip(
            rows, references, base_answers, reference_scores, base_scores
        ):
            handle.write(
                json.dumps(
                    {
                        "id": row["id"],
                        "reference": reference,
                        "base": answer,
                        "reference_score": ref_score,
                        "base_score": base_score,
                    }
                )
                + "\n"
            )
    summary = {
        "n": len(rows),
        "n_reference_higher": sum(ref > base for ref, base in zip(reference_scores, base_scores)),
        "pairwise_accuracy": accuracy,
    }
    summary_path = output_path.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"wrote {output_path}")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
