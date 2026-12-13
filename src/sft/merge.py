"""Merge an SFT LoRA adapter into the fp16 base model on CPU."""

import argparse

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.config import hf_token, load_config
from src.model_setup import set_pad_token


def merge_on_cpu(base_model: str, adapter_path: str, output_dir: str):
    tokenizer = AutoTokenizer.from_pretrained(adapter_path)
    set_pad_token(tokenizer)
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.float16,
        device_map="cpu",
        low_cpu_mem_usage=True,
    )
    model = PeftModel.from_pretrained(model, adapter_path)
    merged = model.merge_and_unload()
    set_pad_token(tokenizer, merged)
    merged.save_pretrained(output_dir, safe_serialization=True)
    tokenizer.save_pretrained(output_dir)
    return merged, tokenizer


def push_merged(model, tokenizer, hub_model_id: str) -> None:
    token = hf_token()
    if not token:
        raise SystemExit("push requested but HF_TOKEN is not set")
    model.push_to_hub(hub_model_id, token=token, safe_serialization=True)
    tokenizer.push_to_hub(hub_model_id, token=token)


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge the SFT adapter on CPU in fp16.")
    parser.add_argument("--config", default="configs/sft_config.yaml")
    parser.add_argument("--push", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    merge_cfg = cfg.get("merge") or {}
    base_model = merge_cfg.get("base_model", cfg["model"]["name"])
    adapter_path = merge_cfg.get("adapter_path", cfg["training"]["output_dir"])
    output_dir = merge_cfg.get("output_dir", "./outputs/sft-merged")
    print(f"merging {adapter_path} into {base_model} on CPU in fp16")
    model, tokenizer = merge_on_cpu(base_model, adapter_path, output_dir)
    print(f"wrote merged model to {output_dir}")
    should_push = args.push or bool(merge_cfg.get("push_to_hub"))
    if should_push:
        hub_model_id = merge_cfg.get("hub_model_id")
        if not hub_model_id:
            raise SystemExit("merge.hub_model_id is required to push")
        push_merged(model, tokenizer, hub_model_id)
        print(f"pushed merged model to {hub_model_id}")


if __name__ == "__main__":
    main()
