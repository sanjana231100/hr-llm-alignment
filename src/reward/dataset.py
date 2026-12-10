"""Helpful-base HH-RLHF pairs, in the same Human/Assistant text SFT uses."""

import hashlib

from datasets import load_dataset

from src.formatting import uses_hr_template


def pair_key(chosen: str, rejected: str) -> str:
    return hashlib.sha256(f"{chosen}\n---\n{rejected}".encode()).hexdigest()


def load_helpful_base() -> tuple[list[dict], dict]:
    """Load helpful-base and keep the original chosen/rejected strings.

    Those strings are already Human/Assistant dialogues, which is the SFT template.
    Rows are sorted by a hash so the later 10% holdout does not depend on Hub order.
    """
    dataset = load_dataset("Anthropic/hh-rlhf", data_dir="helpful-base", split="train")
    rows = []
    template_hits = 0
    for example in dataset:
        chosen = example["chosen"]
        rejected = example["rejected"]
        if uses_hr_template(chosen) and uses_hr_template(rejected):
            template_hits += 1
        rows.append(
            {
                "chosen": chosen,
                "rejected": rejected,
                "key": pair_key(chosen, rejected),
            }
        )
    rows.sort(key=lambda row: row["key"])
    stats = {
        "n_raw": len(rows),
        "n_with_hr_template": template_hits,
        "n_other_template": len(rows) - template_hits,
    }
    print(
        f"helpful-base rows={stats['n_raw']} "
        f"already_in_sft_template={stats['n_with_hr_template']} "
        f"other_format={stats['n_other_template']}"
    )
    return rows, stats


def encode_pair(tokenizer, chosen: str, rejected: str) -> dict:
    def encode(text: str) -> list[int]:
        ids = tokenizer(text, add_special_tokens=True, truncation=False)["input_ids"]
        eos_id = tokenizer.eos_token_id
        if eos_id is not None and (not ids or ids[-1] != eos_id):
            ids = list(ids) + [eos_id]
        return list(ids)

    return {"chosen_ids": encode(chosen), "rejected_ids": encode(rejected)}
