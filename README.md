# HR LLM alignment

QLoRA alignment of Mistral-7B for HR questions: supervised fine-tuning, a reward model, then DPO. The training scripts are meant for a free Kaggle T4 or P100. They use fp16.

The stages, in order, are split, SFT, merge, reward model, sanity check, preference pairs, DPO, and held-out eval. Commands, the GPU time to plan for, and which logs to watch are in [RUNBOOK.md](RUNBOOK.md). Dataset ids and the missing syncora source are in [data/README.md](data/README.md).

SFT trains on a fixed-seed train split and reports eval loss on a validation split. Prompt tokens are masked. The reward model starts from the merged SFT weights, with a trainable score head, on Anthropic helpful-base. DPO starts from that merged model with a new LoRA and uses the adapter-off weights as the reference. Eval writes generations and metrics for the base model, the merged SFT model, and DPO on the held-out prompts. The pairwise judge is a separate model, not the reward model.

Adapters and metric files are produced by a GPU run. They are not in this repo. `app/streamlit_app.py` loads Hub model ids and will not run until those weights are pushed.

```bash
pip install -r requirements.txt
python -m src.data.make_splits
```

CPU checks are `ruff check src eval tests` and `pytest`. They do not download Mistral-7B.
