# Data

Nothing in this directory is checked in. Training scripts download from the Hugging Face Hub when they run. `data/*.jsonl`, `data/*.parquet`, and `data/*.npz` are gitignored.

The three stages do not share one filtered corpus.

## SFT

`src/sft/dataset.py` concatenates three HR Q&A datasets:

- `syncora/hr-policies-qa-dataset`
- `strova-ai/hr-policies-qa-dataset`
- `Pradeep016/career-guidance-qa-dataset`

The SFT notebook log (commit `ae7a0b6`) printed 644, 644, and 1,620 rows, 2,908 combined. `configs/sft_config.yaml` sets `max_samples: null`, so that run did not cap the set. The `dataset:` name in the YAML is not what the loader reads.

## Reward model

`src/reward/dataset.py` loads `Anthropic/hh-rlhf` train and keeps rows whose `chosen` text matches an HR phrase list. There is no sample cap in that module.

The run recorded in `notebookc96739f2ac.ipynb` did not use that filter. It took the first 2,000 train rows.

## DPO

`src/dpo/dataset.py` loads `Anthropic/hh-rlhf` train and keeps the first `max_samples` rows (2,000 in `configs/dpo_config.yaml`). It does not apply the HR phrase list. Each row is split on the last `Assistant:` into `prompt`, `chosen`, and `rejected`.
