# HR LLM Alignment

Supervised fine-tuning, a reward model, and a DPO script for Mistral-7B on HR and workforce questions. SFT and the reward model have been run; DPO and held-out eval have not.

## Pipeline

The repo is laid out as three stages. Only the first two have a training log.

```mermaid
flowchart LR
  sft[1. SFT] --> rm[2. Reward model]
  rm --> dpo[3. DPO]
```

```
HR Q&A (syncora + strova + career guidance)
        |
        v
SFT: Mistral-7B, 4-bit QLoRA          ran (Kaggle notebook, log in git history)
        |
        |  later scripts do not load this adapter
        v
Reward model: scalar head on base Mistral-7B, HH-RLHF pairs
                                      ran (current notebook)
        |
        |  DPO does not call the reward model
        v
DPO: new LoRA on base Mistral-7B, HH-RLHF pairs
                                      script + config only
        |
        v
Eval: ROUGE-L, BERTScore, perplexity on 8 prompts
                                      script only
```

`src/reward/train.py` and `src/dpo/train.py` both load `mistralai/Mistral-7B-v0.1` and attach a new LoRA. They do not load `./outputs/sft`. DPO uses TRL's `DPOTrainer` (closed-form preference loss). It never reads the reward-model checkpoint. `configs/reward_config.yaml` sets `model.name` to `./outputs/sft`, and that key is unused.

## Data

Nothing is checked in. Loaders pull from the Hugging Face Hub at runtime. `data/*.jsonl` is gitignored.

**SFT** (`src/sft/dataset.py`) concatenates three Q&A sets, formats them as `Human:` / `Assistant:` text, and shuffles with seed 42:

| Source | Rows in the SFT run |
|---|---|
| [syncora/hr-policies-qa-dataset](https://huggingface.co/datasets/syncora/hr-policies-qa-dataset) | 644 |
| [strova-ai/hr-policies-qa-dataset](https://huggingface.co/datasets/strova-ai/hr-policies-qa-dataset) | 644 |
| [Pradeep016/career-guidance-qa-dataset](https://huggingface.co/datasets/Pradeep016/career-guidance-qa-dataset) | 1,620 |
| Combined | 2,908 |

Those four counts are the printout from the SFT notebook (commit `ae7a0b6`). The same 2,908 is what commit `8bcec86` states. The module comment calls the strova set a duplicate source with different curation; the run still concatenated it.

`configs/sft_config.yaml` has `max_samples: null`, so the loader does not cap the combined set. The `dataset:` field in that file (`syncora/hr-policies-qa-dataset`) is not read; the loader always requests all three names. An earlier draft of the config pointed at Anthropic HH-RLHF with `max_samples: 8000`. That filter was removed in `8bcec86`.

**Reward model and DPO** use [Anthropic/hh-rlhf](https://huggingface.co/datasets/Anthropic/hh-rlhf), not the HR Q&A sets.

- The reward run in `notebookc96739f2ac.ipynb` takes `split="train"` and `select(range(2000))`. It does not apply an HR keyword filter.
- `src/reward/dataset.py` does define an HR phrase filter and would keep every matching row of the full train split, with no `max_samples` cap. The notebook did not call that function. `configs/reward_config.yaml` has no `max_samples` key.
- `src/dpo/dataset.py` takes the first `max_samples` rows (2,000 in `configs/dpo_config.yaml`), splits each dialogue on the last `Assistant:` into `prompt` / `chosen` / `rejected`, and shuffles with seed 42. No HR filter.

`data/README.md` used to say one HR-filtered HH-RLHF set feeds all three stages. That does not match the loaders or the notebook.

## Model and LoRA

Base model everywhere a run or script names one: `mistralai/Mistral-7B-v0.1`.

QLoRA in the training code (not all of this is in the YAML): 4-bit NF4, double quantization, float16 compute, `device_map="auto"`.

### SFT — `configs/sft_config.yaml`

The Kaggle SFT notebook used these values, and added gradient checkpointing and `paged_adamw_8bit`. `src/sft/train.py` reads the same YAML via TRL `SFTConfig` and does not set those two.

| | |
|---|---|
| Quantization | `load_in_4bit: true`, `torch_dtype: float16` |
| LoRA | r=16, alpha=32, dropout=0.05, targets `q_proj`, `k_proj`, `v_proj`, `o_proj`, bias none, causal LM |
| Epochs | 3 |
| Batch / grad accum | 2 / 8 |
| Learning rate | 2e-4 |
| Schedule | cosine, `warmup_ratio: 0.03` |
| Max sequence length | 512 |
| `max_samples` | `null` (full combined set) |
| Logging / save | every 10 / 200 steps |
| Eval during training | off (`eval_strategy: "no"` in `src/sft/train.py`) |
| Output | `./outputs/sft` |
| W&B | project `hr-llm-alignment`, run `sft-mistral-7b-hr` |

Notebook log for that LoRA: `trainable params: 13,631,488 || all params: 7,255,363,584 || trainable%: 0.18788152850204565`.

### Reward model

`configs/reward_config.yaml` and the run disagree. The notebook is what ran.

| | YAML / `src/reward/train.py` | Notebook run |
|---|---|---|
| Weights loaded | base `mistralai/Mistral-7B-v0.1` (YAML's `./outputs/sft` is ignored) | same base model, `num_labels=1` |
| LoRA | r=8, alpha=16, dropout=0.05, `q_proj` and `v_proj`, sequence classification (hardcoded, not in the YAML) | same |
| Epochs | 1 | 1 |
| Batch / grad accum | 2 / 4 | 1 / 8 |
| Learning rate | 1e-5 | 1e-5 |
| Warmup | `warmup_ratio: 0.03` | `warmup_steps: 10` |
| Precision flags | `fp16=True` in `train.py` | `fp16=False`, `bf16=False` |
| Max length | 512 | 512 |
| Data | HR-phrase filter, full train split | first 2,000 train rows, no filter |
| Output | `./outputs/reward` | `/kaggle/working/outputs/reward` |

Notebook log: 3,411,968 trainable parameters of 7,114,076,160 (0.0480%). The load report shows `score.weight` missing, so the scalar head started from a new initialization, not from an SFT language-model head.

### DPO — `configs/dpo_config.yaml` (not run)

| | |
|---|---|
| Model | `mistralai/Mistral-7B-v0.1` (not the SFT adapter) |
| LoRA | r=16, alpha=32, dropout=0.05, targets `q_proj`, `k_proj`, `v_proj`, `o_proj` |
| Data | first 2,000 HH-RLHF train rows |
| Epochs | 1 |
| Batch / grad accum | 1 / 8 |
| Learning rate | 5e-5 |
| `beta` | 0.1 |
| Warmup | 10 steps |
| Max length / max prompt | 512 / 256 |
| Precision flags in `src/dpo/train.py` | `fp16=False`, `bf16=False` |
| Output | `./outputs/dpo` |
| W&B | project `hr-llm-alignment`, run `dpo-mistral-7b-hr` |

## How to run

Training needs a CUDA GPU (4-bit bitsandbytes). From the repo root, with dependencies installed:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export WANDB_API_KEY=...   # the scripts call wandb.init; do not put the key in a file you commit
```

```bash
python -m src.sft.dataset     # print the combined HR Q&A set
python -m src.sft.train       # SFT, writes ./outputs/sft

python -m src.reward.dataset  # HH-RLHF filtered with the HR phrase list
python -m src.reward.train    # reward model as coded, which is not the notebook run

python -m src.dpo.dataset     # first 2000 HH-RLHF rows, formatted for DPO
python -m src.dpo.train       # DPO, writes ./outputs/dpo

python -m eval.run_eval       # needs ./outputs/sft and ./outputs/dpo
streamlit run app/streamlit_app.py
```

Imports are package imports (`src.*`, `eval.*`), so run these as modules from the repo root.

`eval/run_eval.py` loads base Mistral-7B plus a PEFT adapter, generates greedily (`max_new_tokens=150`) on 8 handwritten HR prompts, and scores those strings against 8 reference answers with ROUGE-L, BERTScore, and token perplexity. It then does the same for `./outputs/dpo`.

`app/streamlit_app.py` does not read `./outputs`. It asks Hugging Face for `sanjana231100/hr-sft-mistral-7b` or `sanjana231100/hr-dpo-mistral-7b`. This repo has no upload script and no adapter weights.

`outputs/` is gitignored. Weights from the Kaggle runs are not in the tree.

## Results

Only numbers that appear in a config, a notebook log, or a commit message are listed. There is no eval JSON, no saved `train_loss` aggregate, and no adapter in the repo.

### SFT

Source: the trainer log in the Kaggle notebook stored at commit `ae7a0b6` (that file was later replaced by the reward-model notebook), and the summary in the message of commit `049825f` (`loss 2.37 to 0.31 over 543 steps`). No other artifact in the current tree records this run.

- Data loaded: 644 + 644 + 1,620 = 2,908 rows. `max_samples` was null, so all 2,908 were passed to the trainer.
- Progress bar in that log: `[543/543 56:30, Epoch 2/3]`.
- Loss is logged every 10 steps. First logged point: step 10, loss 2.3615. Last logged point: step 540, loss 0.3065. Nothing is logged at step 1 or step 543.
- The `049825f` message rounds that run to 2.37 → 0.31 over 543 steps.
- 543 equals `3 * (2908 // 16)`. The config is 3 epochs with batch 2 and grad accumulation 8. The bar text still says `Epoch 2/3`; there is no separate epoch counter stored.
- The notebook then printed `Training complete` and listed adapter files under a Kaggle path. Those files are not in this repo.

### Reward model

Source: outputs saved in `notebookc96739f2ac.ipynb` (Kaggle notebook version 5, commit `e7f1085`).

- Data: first 2,000 rows of HH-RLHF train. No HR filter.
- Progress bar: `[243/243 1:05:47, Epoch 1/1]`.
- Logged loss every 10 steps from step 10 through step 240. Step 10: 1.852884. Step 240: 1.895965. Lowest logged value: 1.576510 at step 150. Highest: 2.564253 at step 220. The series does not steadily fall.
- Saved filenames printed by the notebook: `adapter_model.safetensors`, `checkpoint-100`, `checkpoint-200`, `checkpoint-243`. Not committed. `outputs/` is gitignored.

### DPO

No run. No loss, no checkpoint, no generations.

### Eval

`eval/run_eval.py` would report ROUGE-L, BERTScore, and perplexity for the SFT adapter and the DPO adapter on 8 prompts. No output of that script is committed, so there are no scores.

## Status / next steps

- **DPO has not been run.** `src/dpo/train.py` and `configs/dpo_config.yaml` are the whole stage. As written, the script starts from base Mistral-7B, not from the SFT adapter, and it does not use the reward model.
- **Held-out eval has not been run.** The eight prompts are handwritten in `eval/run_eval.py` and labeled there as held out. They are not a recorded split of the training set, and no metric file exists.
- **Adapters are not published from this repo.** SFT and reward weights stayed on the Kaggle disk. The Streamlit app points at `sanjana231100/hr-sft-mistral-7b` and `sanjana231100/hr-dpo-mistral-7b`, and there is no push step here. `outputs/` is gitignored.
- The reward notebook did not follow `src/reward/dataset.py` (no HR filter, first 2,000 rows only) or the YAML batch size, grad accumulation, and warmup. Re-running `python -m src.reward.train` would not reproduce that notebook.
- The reward log does not show a steady loss drop, and the scalar head was newly initialized on base Mistral-7B. That checkpoint is not wired into DPO.
