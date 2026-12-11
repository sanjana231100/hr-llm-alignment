"""DPO from the merged SFT model. The reference is the same model with the new LoRA off."""

import torch
from peft import LoraConfig, TaskType
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import DPOConfig, DPOTrainer

from src.config import load_config
from src.dpo.dataset import load_hr_dpo_dataset
from src.model_setup import bnb_4bit_config, set_pad_token
from src.tracking import finish_run, report_to, start_run


def main() -> None:
    cfg = load_config("configs/dpo_config.yaml")
    start_run(cfg)
    train_cfg = cfg["training"]
    model_name = cfg["model"]["name"]

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    set_pad_token(tokenizer)
    tokenizer.padding_side = "left"

    print(f"loading merged SFT weights in 4-bit from {model_name}")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_4bit_config(),
        device_map="auto",
        torch_dtype=torch.float16,
    )
    model.config.use_cache = False
    set_pad_token(tokenizer, model)

    lora_cfg = cfg["lora"]
    peft_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=int(lora_cfg["r"]),
        lora_alpha=int(lora_cfg["alpha"]),
        lora_dropout=float(lora_cfg["dropout"]),
        target_modules=list(lora_cfg["target_modules"]),
        bias="none",
    )
    dataset = load_hr_dpo_dataset(train_cfg["pairs_path"])
    dpo_config = DPOConfig(
        output_dir=train_cfg["output_dir"],
        num_train_epochs=float(train_cfg["num_epochs"]),
        per_device_train_batch_size=int(train_cfg["per_device_train_batch_size"]),
        gradient_accumulation_steps=int(train_cfg["gradient_accumulation_steps"]),
        learning_rate=float(train_cfg["learning_rate"]),
        beta=float(train_cfg["beta"]),
        warmup_steps=int(train_cfg["warmup_steps"]),
        max_length=int(train_cfg["max_length"]),
        max_prompt_length=int(train_cfg["max_prompt_length"]),
        max_completion_length=int(train_cfg["max_completion_length"]),
        truncation_mode="keep_end",
        logging_steps=int(train_cfg["logging_steps"]),
        save_steps=int(train_cfg["save_steps"]),
        save_strategy="steps",
        fp16=True,
        bf16=False,
        gradient_checkpointing=True,
        optim=train_cfg.get("optim", "paged_adamw_8bit"),
        report_to=report_to(),
        seed=int(train_cfg.get("seed", 42)),
        run_name=(cfg.get("wandb") or {}).get("run_name"),
    )
    trainer = DPOTrainer(
        model=model,
        ref_model=None,
        args=dpo_config,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
    )
    trainer.train()
    trainer.save_model(train_cfg["output_dir"])
    tokenizer.save_pretrained(train_cfg["output_dir"])
    print(f"saved DPO adapter to {train_cfg['output_dir']}")
    finish_run()


if __name__ == "__main__":
    main()
