"""Independent judge. This module never loads the reward model."""

import gc
import json
import urllib.request
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from eval.winrate import parse_ab
from src.model_setup import bnb_4bit_config, set_pad_token

JUDGE_INSTRUCTIONS = (
    "You are comparing two answers to an HR question. "
    "Reply with the single letter A or B and nothing else.\n\n"
    "Question:\n{question}\n\nA:\n{answer_a}\n\nB:\n{answer_b}\n"
)


def judge_prompt(question: str, answer_a: str, answer_b: str) -> str:
    return JUDGE_INSTRUCTIONS.format(question=question, answer_a=answer_a, answer_b=answer_b)


def assert_not_reward_model(judge_name: str, reward_adapter: str | None) -> None:
    if not reward_adapter:
        return
    if Path(judge_name).name == Path(reward_adapter).name and Path(judge_name).exists():
        raise SystemExit("the judge must not be this project's reward model")
    try:
        same = Path(judge_name).resolve() == Path(reward_adapter).resolve()
    except OSError:
        same = False
    if same:
        raise SystemExit("the judge must not be this project's reward model")


def free_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def log_free_gpu(prefix: str) -> None:
    if not torch.cuda.is_available():
        print(f"{prefix}: no cuda device", flush=True)
        return
    for index in range(torch.cuda.device_count()):
        free, total = torch.cuda.mem_get_info(index)
        print(
            f"{prefix}: gpu {index} free {free / 2**30:.2f} GiB of {total / 2**30:.2f} GiB",
            flush=True,
        )


class HuggingFaceJudge:
    def __init__(self, model_name: str, batch_size: int = 8):
        self.batch_size = batch_size
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        set_pad_token(self.tokenizer)
        self.tokenizer.padding_side = "left"
        free_cuda()
        log_free_gpu("before judge load")
        load_kwargs = {
            "quantization_config": bnb_4bit_config(),
            "device_map": "auto",
            "torch_dtype": torch.float16,
        }
        if torch.cuda.is_available():
            load_kwargs["max_memory"] = {index: "10GiB" for index in range(torch.cuda.device_count())}
        self.model = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs)
        print("judge device map:", getattr(self.model, "hf_device_map", None), flush=True)
        set_pad_token(self.tokenizer, self.model)
        self.model.eval()

    def prefer_batch(self, prompts: list[str]) -> list[str | None]:
        rendered = []
        for prompt in prompts:
            messages = [{"role": "user", "content": prompt}]
            rendered.append(
                self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            )
        verdicts: list[str | None] = []
        for start in range(0, len(rendered), self.batch_size):
            batch = rendered[start : start + self.batch_size]
            inputs = self.tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=2048)
            inputs = {key: value.to(self.model.device) for key, value in inputs.items()}
            with torch.no_grad():
                output = self.model.generate(
                    **inputs,
                    max_new_tokens=8,
                    do_sample=False,
                    pad_token_id=self.tokenizer.pad_token_id,
                )
            width = inputs["input_ids"].shape[1]
            for sequence in output:
                text = self.tokenizer.decode(sequence[width:], skip_special_tokens=True)
                verdicts.append(parse_ab(text))
        return verdicts


class OpenAICompatibleJudge:
    def __init__(self, model_name: str, api_base: str, api_key: str):
        if not api_base or not api_key:
            raise SystemExit("openai judge needs JUDGE_API_BASE and JUDGE_API_KEY")
        self.model_name = model_name
        self.api_base = api_base.rstrip("/")
        self.api_key = api_key

    def prefer_batch(self, prompts: list[str]) -> list[str | None]:
        verdicts = []
        for prompt in prompts:
            body = {
                "model": self.model_name,
                "temperature": 0,
                "messages": [{"role": "user", "content": prompt}],
            }
            request = urllib.request.Request(
                self.api_base + "/chat/completions",
                data=json.dumps(body).encode(),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.api_key}",
                },
            )
            with urllib.request.urlopen(request, timeout=120) as response:
                payload = json.load(response)
            verdicts.append(parse_ab(payload["choices"][0]["message"]["content"]))
        return verdicts
