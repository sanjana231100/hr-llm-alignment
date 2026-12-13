"""Tokenize the HR train and validation splits with a completion mask."""

from datasets import Dataset

from src.data.hr_rows import index_rows, take_split
from src.formatting import ASSISTANT_MARK, format_dialogue, format_prompt
from src.sft.masking import keep_trainable, prepare_completion_example


def tokenize_rows(rows: list[dict], tokenizer, max_length: int) -> tuple[Dataset, int]:
    template_ids = tokenizer(ASSISTANT_MARK, add_special_tokens=False, truncation=False)["input_ids"]
    encoded = []
    for row in rows:
        prompt = format_prompt(row["user"])
        full = format_dialogue(row["user"], row["assistant"])
        input_ids = tokenizer(full, add_special_tokens=True, truncation=False)["input_ids"]
        prompt_ids = tokenizer(prompt, add_special_tokens=True, truncation=False)["input_ids"]
        example = prepare_completion_example(
            input_ids,
            template_ids,
            prompt_ids,
            max_length,
            tokenizer.eos_token_id,
        )
        example["id"] = row["id"]
        encoded.append(example)
    trainable, dropped = keep_trainable(encoded)
    dataset = Dataset.from_list(
        [
            {"input_ids": example["input_ids"], "completion_mask": example["completion_mask"]}
            for example in trainable
        ]
    )
    return dataset, dropped


def load_sft_datasets(tokenizer, split_dir: str, max_length: int) -> tuple[Dataset, Dataset, dict]:
    by_id = index_rows()
    train_rows = take_split(by_id, "train", split_dir)
    val_rows = take_split(by_id, "val", split_dir)
    train_dataset, train_dropped = tokenize_rows(train_rows, tokenizer, max_length)
    val_dataset, val_dropped = tokenize_rows(val_rows, tokenizer, max_length)
    stats = {
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "train_dropped_no_completion": train_dropped,
        "val_dropped_no_completion": val_dropped,
        "train_kept": len(train_dataset),
        "val_kept": len(val_dataset),
    }
    return train_dataset, val_dataset, stats
