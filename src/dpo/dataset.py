"""Load preference JSONL written by the pair generator."""

import json

from datasets import Dataset


def load_hr_dpo_dataset(path: str) -> Dataset:
    rows = []
    with open(path) as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            payload = json.loads(line)
            for field in ("prompt", "chosen", "rejected"):
                if field not in payload:
                    raise ValueError(f"{path}:{line_number} is missing {field}")
            rows.append(
                {
                    "prompt": payload["prompt"],
                    "chosen": payload["chosen"],
                    "rejected": payload["rejected"],
                }
            )
    if not rows:
        raise RuntimeError(f"no preference pairs in {path}")
    print(f"DPO pairs: {len(rows)} from {path}")
    return Dataset.from_list(rows)
