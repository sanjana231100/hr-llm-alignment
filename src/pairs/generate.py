"""Sample HR train prompts from the SFT model and write preference JSONL.

`mode: rm` keeps the best and worst sample when the reward margin clears the
threshold. `mode: reference_fallback` sets chosen to the reference answer and
rejected to one SFT sample.
"""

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
from src.pairs.select import check_num_samples, reference_fallback, select_best_worst
from src.reward.score import score_texts


def load_causal(model_path: str):
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    set_pad_token(tokenizer)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        quantization_config=bnb_4bit_config(),
        device_map="auto",
        torch_dtype=torch.float16,
    )
    set_pad_token(tokenizer, model)
    model.eval()
    return model, tokenizer


def load_reward(merged_sft: str, adapter_path: str):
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


def sample_completions(model, tokenizer, prompts: list[str], cfg: dict, num_samples: int) -> list[list[str]]:
    temperature = float(cfg["temperature"])
    seed = int(cfg.get("seed", 42))
    collected = [[] for _ in prompts]
    for sample_index in range(num_samples):
        torch.manual_seed(seed + sample_index)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed + sample_index)
        batch = generate_continuations(
            model,
            tokenizer,
            prompts,
            max_new_tokens=int(cfg.get("max_new_tokens", 256)),
            max_prompt_length=int(cfg.get("max_prompt_length", 256)),
            do_sample=True,
            temperature=temperature,
            num_return_sequences=1,
            batch_size=int(cfg.get("batch_size", 16)),
        )
        for index, samples in enumerate(batch):
            collected[index].extend(samples)
    return collected


def pairs_from_rewards(rows, prompts, samples, scores, margin_threshold: float) -> tuple[list[dict], dict]:
    written = []
    skipped = 0
    for row, prompt, completions, completion_scores in zip(rows, prompts, samples, scores):
        scored = [
            {"text": text, "reward": reward}
            for text, reward in zip(completions, completion_scores)
            if text.strip()
        ]
        selected = select_best_worst(scored, margin_threshold)
        if selected is None:
            skipped += 1
            continue
        written.append(
            {
                "id": row["id"],
                "prompt": prompt,
                "chosen": selected["chosen"],
                "rejected": selected["rejected"],
                "margin": selected["margin"],
                "chosen_reward": selected["chosen_reward"],
                "rejected_reward": selected["rejected_reward"],
                "mode": "rm",
            }
        )
    return written, {"written": len(written), "skipped": skipped}


def pairs_from_reference(rows, prompts, samples) -> tuple[list[dict], dict]:
    written = []
    skipped = 0
    for row, prompt, completions in zip(rows, prompts, samples):
        sample = next((text for text in completions if text.strip()), "")
        selected = reference_fallback(format_completion(row["assistant"]), sample)
        if selected is None:
            skipped += 1
            continue
        written.append(
            {
                "id": row["id"],
                "prompt": prompt,
                "chosen": selected["chosen"],
                "rejected": selected["rejected"],
                "margin": None,
                "mode": "reference_fallback",
            }
        )
    return written, {"written": len(written), "skipped": skipped}


def write_jsonl(path: str, rows: list[dict]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def main() -> None:
    cfg = load_config("configs/pairs_config.yaml")
    mode = cfg.get("mode", "rm")
    if mode not in {"rm", "reference_fallback"}:
        raise SystemExit("mode must be rm or reference_fallback")
    rows = load_split_rows("train", cfg.get("split_dir", "data/splits"))
    prompts = [format_prompt(row["user"]) for row in rows]
    num_samples = 1 if mode == "reference_fallback" else check_num_samples(int(cfg["num_samples"]))
    print(f"sampling {num_samples} continuations for {len(prompts)} train prompts")
    policy, policy_tokenizer = load_causal(cfg["sft_model"])
    samples = sample_completions(policy, policy_tokenizer, prompts, cfg, num_samples)
    del policy
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if mode == "reference_fallback":
        written, stats = pairs_from_reference(rows, prompts, samples)
    else:
        reward_model, reward_tokenizer = load_reward(cfg["sft_model"], cfg["reward_model"])
        flat_texts = []
        for prompt, completions in zip(prompts, samples):
            for completion in completions:
                flat_texts.append(prompt + completion)
        flat_scores = score_texts(
            reward_model,
            reward_tokenizer,
            flat_texts,
            int(cfg.get("max_length", 512)),
            int(cfg.get("score_batch_size", 4)),
        )
        scores = []
        offset = 0
        for completions in samples:
            width = len(completions)
            scores.append(flat_scores[offset : offset + width])
            offset += width
        written, stats = pairs_from_rewards(
            rows, prompts, samples, scores, float(cfg.get("margin_threshold", 0.0))
        )
    write_jsonl(cfg["output_path"], written)
    print(f"wrote {stats['written']} pairs to {cfg['output_path']} (skipped {stats['skipped']})")


if __name__ == "__main__":
    main()
