"""SFT on the train split, with eval loss on the val split and completion-only labels."""

import torch
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

from src.config import hf_token, load_config
from src.model_setup import bnb_4bit_config, set_pad_token
from src.sft.dataset import load_sft_datasets
from src.tracking import finish_run, report_to, start_run


def build_model(cfg: dict):
    model_name = cfg["model"]["name"]
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    set_pad_token(tokenizer)
    tokenizer.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_4bit_config(),
        device_map="auto",
        torch_dtype=torch.float16,
    )
    model = prepare_model_for_kbit_training(model)
    model.config.use_cache = False
    set_pad_token(tokenizer, model)
    lora_cfg = cfg["lora"]
    model = get_peft_model(
        model,
        LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=int(lora_cfg["r"]),
            lora_alpha=int(lora_cfg["alpha"]),
            lora_dropout=float(lora_cfg["dropout"]),
            target_modules=list(lora_cfg["target_modules"]),
            bias="none",
        ),
    )
    model.print_trainable_parameters()
    return model, tokenizer


def training_args(cfg: dict) -> SFTConfig:
    train_cfg = cfg["training"]
    hub = cfg.get("hub") or {}
    push = bool(hub.get("push_to_hub"))
    token = hf_token()
    if push and not token:
        raise SystemExit("hub.push_to_hub is true but HF_TOKEN is not set")
    eval_steps = int(train_cfg["eval_steps"])
    save_steps = int(train_cfg["save_steps"])
    if eval_steps != save_steps:
        raise SystemExit("eval_steps and save_steps must match so the best checkpoint is kept")
    return SFTConfig(
        output_dir=train_cfg["output_dir"],
        num_train_epochs=float(train_cfg["num_epochs"]),
        per_device_train_batch_size=int(train_cfg["per_device_train_batch_size"]),
        per_device_eval_batch_size=int(train_cfg.get("per_device_eval_batch_size", 2)),
        gradient_accumulation_steps=int(train_cfg["gradient_accumulation_steps"]),
        learning_rate=float(train_cfg["learning_rate"]),
        warmup_ratio=float(train_cfg["warmup_ratio"]),
        lr_scheduler_type=train_cfg["lr_scheduler"],
        max_length=int(train_cfg["max_length"]),
        logging_steps=int(train_cfg["logging_steps"]),
        eval_strategy="steps",
        eval_steps=eval_steps,
        save_strategy="steps",
        save_steps=save_steps,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        completion_only_loss=True,
        packing=False,
        fp16=True,
        bf16=False,
        gradient_checkpointing=True,
        optim=train_cfg.get("optim", "paged_adamw_8bit"),
        report_to=report_to(),
        seed=int(train_cfg.get("seed", 42)),
        push_to_hub=push,
        hub_model_id=hub.get("hub_model_id"),
        hub_strategy=hub.get("hub_strategy", "every_save"),
        hub_token=token if push else None,
        run_name=(cfg.get("wandb") or {}).get("run_name"),
    )


def main() -> None:
    cfg = load_config("configs/sft_config.yaml")
    start_run(cfg)
    model, tokenizer = build_model(cfg)
    split_dir = (cfg.get("splits") or {}).get("dir", "data/splits")
    train_dataset, val_dataset, stats = load_sft_datasets(
        tokenizer, split_dir, int(cfg["training"]["max_length"])
    )
    print(
        f"sft rows train={stats['train_kept']} val={stats['val_kept']} "
        f"dropped_no_completion={stats['train_dropped_no_completion'] + stats['val_dropped_no_completion']}"
    )
    if len(train_dataset) == 0 or len(val_dataset) == 0:
        raise SystemExit("train or val split is empty after completion masking")
    trainer = SFTTrainer(
        model=model,
        args=training_args(cfg),
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        processing_class=tokenizer,
    )
    trainer.train()
    output_dir = cfg["training"]["output_dir"]
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"saved adapter to {output_dir}")
    finish_run()


if __name__ == "__main__":
    main()
