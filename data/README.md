# Data

Nothing raw is checked in. `data/raw/` and `data/pairs/` are gitignored. The held-out split ids live in `data/splits/`.

## HR Q&A

SFT, pair generation, and eval use three public Q&A sources:

| Source | Hub id | How a row is read |
|---|---|---|
| syncora | `syncora/hr-policies-qa-dataset` | `messages` (user and assistant turns; the system turn is dropped) |
| strova | `strova-ai/hr-policies-qa-dataset` | same `messages` layout |
| career | `Pradeep016/career-guidance-qa-dataset` | `question` / `answer` |

The SFT run loaded 644 + 644 + 1,620 = 2,908 rows. Syncora and strova are the same 644 dialogues under two dataset ids, so the split keeps both copies of a dialogue in one partition. A test question is then not also in train. The test partition is at least 200 rows. Validation is about 10% of what remains. The seed is 42. Exact counts are in `data/splits/manifest.json`.

A local file `data/raw/<source>.jsonl` overrides that Hub dataset. Each line is one object with `messages`, `user` and `assistant`, or `question` and `answer`. Syncora is optional: if the Hub repo is missing and there is no local file, the script continues with the other two sources and the ids change. Re-run the command if that happens, and do not mix the old id lists with the new rows.

```bash
python -m src.data.make_splits
```

That writes `data/splits/train_ids.txt`, `val_ids.txt`, `test_ids.txt`, and `manifest.json`.

## Reward pairs

The reward model loads `Anthropic/hh-rlhf` with `data_dir="helpful-base"`. Chosen and rejected are already `Human` / `Assistant` strings, the same template as SFT. Pairs longer than 512 tokens are left-truncated. Pairs whose token ids match after that cut are dropped, and the count is printed.

## DPO pairs

`python -m src.pairs.generate` writes `data/pairs/preferences.jsonl`. That file is produced on the GPU and is not committed.
