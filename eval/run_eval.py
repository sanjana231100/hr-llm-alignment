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

from eval.judge import (
    HuggingFaceJudge,
    OpenAICompatibleJudge,
    assert_not_reward_model,
    free_cuda,
    judge_prompt,
)
from eval.metrics import mean_bert_score, mean_rouge_l, reference_perplexity
from eval.winrate import compare_pair, comparison_table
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
    free_cuda()


def run_policy(
    name,
    base,
    adapter,
    prompts,
    answers,
    max_new_tokens,
    max_prompt_length,
    max_length,
    batch_size,
):
    print(f"generating with {name}")
    model, tokenizer = load_policy(base, adapter)
    samples = generate_continuations(
        model,
        tokenizer,
        prompts,
        max_new_tokens=max_new_tokens,
        max_prompt_length=max_prompt_length,
        do_sample=False,
        batch_size=batch_size,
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


DEFAULT_COMPARISONS = (("dpo", "sft"), ("sft", "base"), ("dpo", "base"))


def load_judge(cfg: dict):
    judge_cfg = cfg.get("judge") or {}
    model_name = judge_cfg.get("model", "Qwen/Qwen2.5-7B-Instruct")
    assert_not_reward_model(model_name, cfg.get("reward_adapter"))
    if judge_cfg.get("backend", "hf") == "openai":
        return OpenAICompatibleJudge(
            model_name,
            os.environ.get("JUDGE_API_BASE", judge_cfg.get("api_base") or ""),
            os.environ.get("JUDGE_API_KEY", ""),
        )
    return HuggingFaceJudge(model_name, batch_size=int(judge_cfg.get("batch_size", 8)))


def judge_one(judge, rows, left_name, right_name, left_answers, right_answers) -> list[dict]:
    """A is `left_name` on the first call and `right_name` on the second."""
    prompts = []
    for row, left_answer, right_answer in zip(rows, left_answers, right_answers):
        prompts.append(judge_prompt(row["user"], left_answer.strip(), right_answer.strip()))
        prompts.append(judge_prompt(row["user"], right_answer.strip(), left_answer.strip()))
    verdicts = judge.prefer_batch(prompts)
    decisions = []
    for index, row in enumerate(rows):
        a_is_left = verdicts[index * 2]
        a_is_right = verdicts[index * 2 + 1]
        decisions.append(
            {
                "id": row["id"],
                "pair": f"{left_name}_vs_{right_name}",
                "left": left_name,
                "right": right_name,
                "a_is_left": a_is_left,
                "a_is_right": a_is_right,
                "winner": compare_pair(left_name, right_name, a_is_left, a_is_right),
            }
        )
    return decisions


def write_metrics(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["metric", "model", "value"])
        writer.writeheader()
        writer.writerows(rows)
        handle.flush()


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
    batch_size = int(cfg.get("batch_size", 16))
    policy_args = (prompts, answers, max_new_tokens, max_prompt_length, max_length, batch_size)

    base_out, base_ppl = run_policy("base", models["base"], None, *policy_args)
    sft_out, sft_ppl = run_policy("sft", models["sft"], None, *policy_args)
    dpo_out, dpo_ppl = run_policy("dpo", models["dpo_base"], models["dpo_adapter"], *policy_args)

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
        handle.flush()
    print(f"wrote {run_dir / 'generations.jsonl'}")

    outputs = {"base": base_out, "sft": sft_out, "dpo": dpo_out}
    metric_rows = []
    for name, perplexity in (("base", base_ppl), ("sft", sft_ppl), ("dpo", dpo_ppl)):
        metric_rows.append(metric_row("rouge_l", name, mean_rouge_l(outputs[name], answers)))
        metric_rows.append(metric_row("bertscore", name, mean_bert_score(outputs[name], answers)))
        metric_rows.append(metric_row("perplexity", name, perplexity))
    write_metrics(run_dir / "metrics.csv", metric_rows)

    comparisons = cfg.get("comparisons")
    if comparisons is None:
        comparisons = [list(pair) for pair in DEFAULT_COMPARISONS]
    if not comparisons:
        print(f"wrote {run_dir}")
        return

    free_cuda()
    judge = load_judge(cfg)
    judgment_path = run_dir / "judgments.jsonl"
    with judgment_path.open("w") as handle:
        for left_name, right_name in comparisons:
            decisions = judge_one(judge, rows, left_name, right_name, outputs[left_name], outputs[right_name])
            for decision in decisions:
                handle.write(json.dumps(decision) + "\n")
            handle.flush()
            winners = [decision["winner"] for decision in decisions]
            for metric, label, value in comparison_table(left_name, right_name, winners):
                metric_rows.append(metric_row(metric, label, value))
            write_metrics(run_dir / "metrics.csv", metric_rows)
    print(f"wrote {run_dir}")


if __name__ == "__main__":
    main()
