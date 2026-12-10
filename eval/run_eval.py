"""Greedy generations for base, SFT, and DPO on the held-out HR prompts.

Writes generations.jsonl and metrics.csv under eval/results/<run>/.
The pairwise judge is Qwen2.5-7B-Instruct or an OpenAI-compatible API, run in
both orders. The reward model is not the judge.
"""

import csv
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from eval.judge import HuggingFaceJudge, OpenAICompatibleJudge, assert_not_reward_model, judge_prompt
from eval.metrics import mean_bert_score, mean_rouge_l, reference_perplexity
from eval.winrate import aggregate, decide
from src.config import load_config
from src.data.hr_rows import index_rows, take_split
from src.formatting import format_prompt
from src.generate import generate_continuations
from src.model_setup import bnb_4bit_config, set_pad_token


def load_policy(base: str, adapter: str | None = None):
    tokenizer_source = adapter or base
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_source)
    set_pad_token(tokenizer)
    model = AutoModelForCausalLM.from_pretrained(
        base,
        quantization_config=bnb_4bit_config(),
        device_map="auto",
        torch_dtype=torch.float16,
    )
    if adapter:
        model = PeftModel.from_pretrained(model, adapter)
    set_pad_token(tokenizer, model)
    model.eval()
    return model, tokenizer


def release(model) -> None:
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_policy(name, base, adapter, prompts, answers, max_new_tokens, max_prompt_length, max_length):
    print(f"generating with {name}")
    model, tokenizer = load_policy(base, adapter)
    samples = generate_continuations(
        model,
        tokenizer,
        prompts,
        max_new_tokens=max_new_tokens,
        max_prompt_length=max_prompt_length,
        do_sample=False,
        batch_size=2,
    )
    generations = [sample[0] if sample else "" for sample in samples]
    perplexity = reference_perplexity(model, tokenizer, prompts, answers, max_length)
    release(model)
    return generations, perplexity


def metric_row(metric: str, model: str, value) -> dict:
    if value is None:
        rendered = ""
    elif isinstance(value, float):
        rendered = f"{value:.6f}"
    else:
        rendered = str(value)
    return {"metric": metric, "model": model, "value": rendered}


def judge_pairs(cfg: dict, rows: list[dict], sft_answers: list[str], dpo_answers: list[str]) -> list[dict]:
    judge_cfg = cfg.get("judge") or {}
    reward_adapter = cfg.get("reward_adapter")
    model_name = judge_cfg.get("model", "Qwen/Qwen2.5-7B-Instruct")
    assert_not_reward_model(model_name, reward_adapter)
    backend = judge_cfg.get("backend", "hf")
    if backend == "openai":
        judge = OpenAICompatibleJudge(
            model_name,
            os.environ.get("JUDGE_API_BASE", judge_cfg.get("api_base") or ""),
            os.environ.get("JUDGE_API_KEY", ""),
        )
    else:
        judge = HuggingFaceJudge(model_name, batch_size=int(judge_cfg.get("batch_size", 4)))
    prompts = []
    for row, sft_answer, dpo_answer in zip(rows, sft_answers, dpo_answers):
        prompts.append(judge_prompt(row["user"], dpo_answer.strip(), sft_answer.strip()))
        prompts.append(judge_prompt(row["user"], sft_answer.strip(), dpo_answer.strip()))
    verdicts = judge.prefer_batch(prompts)
    decisions = []
    for index, row in enumerate(rows):
        dpo_first = verdicts[index * 2]
        sft_first = verdicts[index * 2 + 1]
        decisions.append(
            {
                "id": row["id"],
                "dpo_first": dpo_first,
                "sft_first": sft_first,
                "decision": decide(dpo_first, sft_first),
            }
        )
    return decisions


def main() -> None:
    cfg = load_config("configs/eval_config.yaml")
    by_id = index_rows()
    rows = take_split(by_id, "test", cfg.get("split_dir", "data/splits"))
    prompts = [format_prompt(row["user"]) for row in rows]
    answers = [row["assistant"] for row in rows]
    models = cfg["models"]
    max_new_tokens = int(cfg.get("max_new_tokens", 256))
    max_prompt_length = int(cfg.get("max_prompt_length", 256))
    max_length = int(cfg.get("max_length", 512))

    base_out, base_ppl = run_policy(
        "base", models["base"], None, prompts, answers, max_new_tokens, max_prompt_length, max_length
    )
    sft_out, sft_ppl = run_policy(
        "sft", models["sft"], None, prompts, answers, max_new_tokens, max_prompt_length, max_length
    )
    dpo_out, dpo_ppl = run_policy(
        "dpo",
        models["dpo_base"],
        models["dpo_adapter"],
        prompts,
        answers,
        max_new_tokens,
        max_prompt_length,
        max_length,
    )

    run_name = cfg.get("run_name") or datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    run_dir = Path(cfg.get("output_dir", "eval/results")) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / "generations.jsonl").open("w") as handle:
        for row, prompt, base, sft, dpo in zip(rows, prompts, base_out, sft_out, dpo_out):
            handle.write(
                json.dumps(
                    {
                        "id": row["id"],
                        "prompt": prompt,
                        "reference": row["assistant"],
                        "base": base,
                        "sft": sft,
                        "dpo": dpo,
                    }
                )
                + "\n"
            )

    metric_rows = []
    for name, generations, perplexity in (
        ("base", base_out, base_ppl),
        ("sft", sft_out, sft_ppl),
        ("dpo", dpo_out, dpo_ppl),
    ):
        metric_rows.append(metric_row("rouge_l", name, mean_rouge_l(generations, answers)))
        metric_rows.append(metric_row("bertscore", name, mean_bert_score(generations, answers)))
        metric_rows.append(metric_row("perplexity", name, perplexity))

    decisions = judge_pairs(cfg, rows, sft_out, dpo_out)
    with (run_dir / "judgments.jsonl").open("w") as handle:
        for decision in decisions:
            handle.write(json.dumps(decision) + "\n")
    summary = aggregate([decision["decision"] for decision in decisions])
    for key in ("n", "wins", "losses", "ties", "win_rate"):
        metric_rows.append(metric_row(key, "dpo_vs_sft", summary[key]))

    with (run_dir / "metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["metric", "model", "value"])
        writer.writeheader()
        writer.writerows(metric_rows)
    print(f"wrote {run_dir}")


if __name__ == "__main__":
    main()
