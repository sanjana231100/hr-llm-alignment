# HR LLM alignment

QLoRA alignment of Mistral-7B for HR questions: supervised fine-tuning, a reward model, then DPO. The training scripts are meant for a free Kaggle T4 or P100. They use fp16.

The stages, in order, are split, SFT, merge, reward model, sanity check, preference pairs, DPO, and held-out eval. Commands and which logs to watch are in [RUNBOOK.md](RUNBOOK.md). Dataset ids are in [data/README.md](data/README.md).

SFT trains on a fixed-seed train split and reports eval loss on a validation split. Prompt tokens are masked. The reward model starts from the merged SFT weights, with a trainable score head, on Anthropic helpful-base. DPO starts from that merged model with a new LoRA and uses the adapter-off weights as the reference. Eval writes generations and metrics for the base model, the merged SFT model, and DPO on the held-out prompts. The pairwise judge is a separate model, not the reward model.

Adapters are produced by a GPU run and are not in this repo. `app/streamlit_app.py` loads Hub model ids and will not run until those weights are pushed. The held-out metrics from the Kaggle run are in `eval/results/kaggle-final/metrics.csv`.

## Results

One run on Kaggle's free 2x T4 image, about 8 GPU hours. The held-out set is 201 test prompts. The base model is `mistralai/Mistral-7B-v0.1` with QLoRA.

**SFT.** 459 steps, 3 epochs. Train loss went from 1.25 to 0.25. Eval loss was best at 0.843 at step 100, then rose to 0.882, 0.932, and 1.057, so the run overfit after the first epoch. `load_best_model_at_end` kept the step 100 checkpoint.

**Reward model.** LoRA sequence classification on the merged SFT model, Anthropic HH helpful-base, 5,400 train pairs and 600 val pairs, 1 epoch, 675 steps. Held-out pairwise accuracy went from 0.543 to 0.612. Eval loss went from 1.789 to 1.034. On the sanity check the reference answer scored above the base answer on 91.5% of the 201 test prompts.

**Pairs.** 2,435 pairs, one per train prompt, best against worst of 4 SFT samples scored by the reward model. Mean margin 2.34.

**DPO.** Started from the merged SFT model with the reference adapter off, 305 steps. Loss went from 0.693 to 0.652. Reward accuracy went from 0.46 to 0.60. Margin went from 0.0004 to 0.118.

Held-out reference metrics:

| Model | ROUGE-L | BERTScore | Perplexity |
|---|---:|---:|---:|
| base | 0.131266 | 0.091446 | 3.620974 |
| SFT | 0.446059 | 0.572214 | 2.402702 |
| DPO | 0.428889 | 0.556836 | 2.462223 |

BERTScore uses the library baseline rescaling. Perplexity is on the reference answers only.

The judge was Qwen2.5-7B-Instruct in 4-bit, run in both orders. A win counts only when both orders agree.

| Comparison | Wins | Losses | Ties | Win rate of decided pairs |
|---|---:|---:|---:|---:|
| DPO vs SFT | 73 | 8 | 120 | 0.901235 |
| SFT vs base | 46 | 45 | 110 | 0.505495 |
| DPO vs base | 48 | 27 | 126 | 0.640000 |

Limits of this run:

- The judge has a strong position bias toward the second answer. Most ties are the two orders flipping.
- The reward model is only about 61% accurate, so the DPO gains are modest. The reference metrics slightly favor SFT over DPO.
- SFT and DPO wrote the same text on 21 prompts.
- About 2,264 unique training dialogues, because the syncora and strova sources overlap.

```bash
pip install -r requirements.txt
python -m src.data.make_splits
```

CPU checks are `ruff check src eval tests` and `pytest`. They do not download Mistral-7B.
