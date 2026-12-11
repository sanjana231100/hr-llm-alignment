"""Reward model on the merged SFT weights. The score head is trained."""

import json
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from trl import RewardConfig, RewardTrainer

from src.config import load_config
from src.data.split import train_val_split
from src.model_setup import bnb_4bit_config, set_pad_token
from src.reward.dataset import encode_pair, load_helpful_base
from src.reward.filtering import cap_sorted_pairs, filter_tokenized_pairs
from src.tracking import finish_run, report_to, start_run


def preprocess_logits_for_metrics(logits, labels):
    rewards = logits.detach().float().reshape(-1)
    half = rewards.numel() // 2
    chosen = rewards[:half]
    rejected = rewards[half : half * 2]
    return (chosen > rejected).to(torch.float32)


def compute_metrics(eval_pred) -> dict:
    preds = eval_pred.predictions
    if isinstance(preds, tuple):
        preds = preds[0]
    count = int(preds.shape[0]) if hasattr(preds, "shape") else len(preds)
    if count == 0:
        return {}
    total = float(preds.sum()) if hasattr(preds, "sum") else float(sum(preds))
    return {"pairwise_accuracy": total / count}


def trainable_score_names(model) -> list[str]:
    return [name for name, param in model.named_parameters() if param.requires_grad and "score" in name]


def main() -> None:
    cfg = load_config("configs/reward_config.yaml")
    start_run(cfg)
    train_cfg = cfg["training"]
    model_name = cfg["model"]["name"]
    max_length = int(train_cfg["max_length"])

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    set_pad_token(tokenizer)
    tokenizer.padding_side = "right"

    print(f"loading merged SFT weights from {model_name}")
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=1,
        quantization_config=bnb_4bit_config(),
        device_map="auto",
        torch_dtype=torch.float16,
        ignore_mismatched_sizes=True,
    )
    if not hasattr(model, "score"):
        raise SystemExit("sequence classification model has no score head")
    set_pad_token(tokenizer, model)
    model.config.pad_token_id = tokenizer.pad_token_id
    model = prepare_model_for_kbit_training(model)

    lora_cfg = cfg["lora"]
    modules_to_save = list(lora_cfg.get("modules_to_save") or ["score"])
    if "score" not in modules_to_save:
        raise SystemExit("lora.modules_to_save must include score")
    model = get_peft_model(
        model,
        LoraConfig(
            task_type=lora_cfg.get("task_type", "SEQ_CLS"),
            r=int(lora_cfg["r"]),
            lora_alpha=int(lora_cfg["alpha"]),
            lora_dropout=float(lora_cfg["dropout"]),
            target_modules=list(lora_cfg["target_modules"]),
            modules_to_save=modules_to_save,
            bias="none",
        ),
    )
    score_names = trainable_score_names(model)
    if not score_names:
        raise SystemExit("score head is frozen; modules_to_save must include score")
    print("trainable score parameters:", ", ".join(score_names))
    model.print_trainable_parameters()

    rows, raw_stats = load_helpful_base()
    tokenized = []
    for row in rows:
        encoded = encode_pair(tokenizer, row["chosen"], row["rejected"])
        encoded["key"] = row["key"]
        tokenized.append(encoded)
    kept, filter_stats = filter_tokenized_pairs(tokenized, max_length)
    deduped = []
    seen = set()
    for row in kept:
        if row["key"] in seen:
            continue
        seen.add(row["key"])
        deduped.append(row)
    filter_stats["n_duplicate_text"] = filter_stats["n_kept"] - len(deduped)
    filter_stats["n_kept"] = len(deduped)
    kept = deduped
    max_pairs = train_cfg.get("max_pairs")
    if max_pairs:
        before = len(kept)
        kept = cap_sorted_pairs(kept, int(max_pairs))
        filter_stats["n_capped"] = len(kept)
        print(f"capped reward pairs {before} -> {len(kept)}")
    print(
        f"left-truncated pairs longer than {max_length}: {filter_stats['n_truncated']}"
    )
    print(f"dropped identical chosen/rejected token ids: {filter_stats['n_identical']}")
    print(f"kept pairs: {filter_stats['n_kept']}")
    if len(kept) < 2:
        raise SystemExit("not enough reward pairs left after dropping identical tokenizations")

    keys = [row["key"] for row in kept]
    train_keys, val_keys = train_val_split(
        keys, seed=int(train_cfg.get("seed", 42)), val_fraction=float(train_cfg["val_fraction"])
    )
    by_key = {row["key"]: row for row in kept}
    train_rows = [
        {"chosen_input_ids": by_key[key]["chosen_ids"], "rejected_input_ids": by_key[key]["rejected_ids"]}
        for key in train_keys
    ]
    val_rows = [
        {"chosen_input_ids": by_key[key]["chosen_ids"], "rejected_input_ids": by_key[key]["rejected_ids"]}
        for key in val_keys
    ]
    print(f"reward split train={len(train_rows)} val={len(val_rows)}")

    output_dir = Path(train_cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    stats = {"raw": raw_stats, "filter": filter_stats, "n_train": len(train_rows), "n_val": len(val_rows)}
    (output_dir / "data_stats.json").write_text(json.dumps(stats, indent=2) + "\n")

    eval_steps = int(train_cfg["eval_steps"])
    save_steps = int(train_cfg["save_steps"])
    if eval_steps != save_steps:
        raise SystemExit("eval_steps and save_steps must match so the best checkpoint is kept")
    reward_config = RewardConfig(
        output_dir=str(output_dir),
        num_train_epochs=float(train_cfg["num_epochs"]),
        per_device_train_batch_size=int(train_cfg["per_device_train_batch_size"]),
        per_device_eval_batch_size=int(train_cfg.get("per_device_eval_batch_size", 2)),
        gradient_accumulation_steps=int(train_cfg["gradient_accumulation_steps"]),
        learning_rate=float(train_cfg["learning_rate"]),
        warmup_ratio=float(train_cfg["warmup_ratio"]),
        max_length=max_length,
        logging_steps=int(train_cfg["logging_steps"]),
        eval_strategy="steps",
        eval_steps=eval_steps,
        save_strategy="steps",
        save_steps=save_steps,
        load_best_model_at_end=True,
        metric_for_best_model="pairwise_accuracy",
        greater_is_better=True,
        fp16=True,
        bf16=False,
        gradient_checkpointing=True,
        optim=train_cfg.get("optim", "paged_adamw_8bit"),
        report_to=report_to(),
        seed=int(train_cfg.get("seed", 42)),
        remove_unused_columns=False,
        run_name=(cfg.get("wandb") or {}).get("run_name"),
    )
    trainer = RewardTrainer(
        model=model,
        args=reward_config,
        train_dataset=Dataset.from_list(train_rows),
        eval_dataset=Dataset.from_list(val_rows),
        processing_class=tokenizer,
        compute_metrics=compute_metrics,
        preprocess_logits_for_metrics=preprocess_logits_for_metrics,
    )
    trainer.train()
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    print(f"saved reward model to {output_dir}")
    finish_run()


if __name__ == "__main__":
    main()
