# Runbook

Run these from the repo root on a Kaggle GPU notebook. The current free image is Python 3.13 with two T4s. Training is fp16. These GPUs do not run bf16.

Before installing, drop the image's torchvision and torchaudio so they do not clash with the pinned torch 2.6.0, and keep transformers off TensorFlow and Flax:

```bash
pip uninstall -y torchvision torchaudio
export USE_TF=0
export USE_FLAX=0
export USE_TORCH=1
pip install -r requirements.txt
```

After install, check that `torch.cuda.is_available()` is true. If pip replaced the CUDA build of torch with a CPU wheel, reinstall the CUDA wheel before training.

Set `HF_TOKEN` (or `HUGGING_FACE_HUB_TOKEN`) as a Kaggle secret when a step pushes to the Hub. Set `WANDB_API_KEY` the same way, or `WANDB_MODE=disabled` to skip it. Do not write either value into a file.

The reward config caps pairs at `max_pairs: 6000` after dedup. Without that cap one session runs past Kaggle's 12 hour limit. A finished 2x T4 run of the whole pipeline took about 8 GPU hours. The per-stage figures below are the original plan, not that measurement: SFT about 3h, reward model about 3h, pair generation about 2h, DPO about 3h, eval about 6h.

## Order

1. **Split.** `python -m src.data.make_splits`  
   Writes `data/splits/`. The checked-in ids already match a run of that command. See `data/README.md` if a source fails to download.

2. **SFT.** `python -m src.sft.train`  
   Train split only. Eval loss is logged on the val split. The best checkpoint by eval loss is the one saved. Loss is on the assistant tokens. Optional Hub push is `hub.push_to_hub` in `configs/sft_config.yaml` with `hub_strategy: every_save`.

3. **Merge.** `python -m src.sft.merge`  
   Merges the adapter into the fp16 base on CPU. This needs enough RAM for a 7B fp16 model. `--push` uploads it when `HF_TOKEN` is set.

4. **Reward model.** `python -m src.reward.train`  
   Loads `model.name` (the merged SFT directory). The LoRA task is `SEQ_CLS` and `score` is in `modules_to_save`. Pairs are hash-sorted, then cut to `max_pairs` if that key is set. 10% of what remains is the eval set. Checkpoints are saved every 100 steps.

5. **Sanity check.** `python -m src.reward.sanity`  
   Greedy base-model answers on the HR test prompts, then reward scores for those answers and for the reference answers.

6. **Pairs.** `python -m src.pairs.generate`  
   Default mode `rm` draws 4 samples per train prompt at temperature 0.8, in batches of `batch_size` (default 16), scores them, and keeps best vs worst when the margin is at least `margin_threshold` (default 0, which means the best score must be strictly higher). If the sanity check shows the reward model is not ranking references above base answers, set `mode: reference_fallback`. That mode uses the reference answer as chosen and one SFT sample as rejected.

7. **DPO.** `python -m src.dpo.train`  
   4-bit merged SFT, a new LoRA, `ref_model` left unset so the reference is the adapter turned off. beta 0.1, learning rate 5e-6, max length 512, max prompt length 256, one epoch, fp16, gradient checkpointing.

8. **Eval.** `python -m eval.run_eval`  
   Greedy base, merged SFT, and DPO on the same test prompts (`batch_size` default 16). Generations are written to `eval/results/<run>/generations.jsonl` before the judge starts, then reference metrics are written to `metrics.csv`. The judge defaults to `Qwen/Qwen2.5-7B-Instruct` in 4-bit, batch 8, and can spread across both GPUs. Set `judge.backend: openai` plus `JUDGE_API_BASE` and `JUDGE_API_KEY` for an OpenAI-compatible API. Each pair is judged in both orders. `comparisons` defaults to DPO vs SFT, SFT vs base, and DPO vs base. The reward model is not used as the judge. The checked-in Kaggle file is `eval/results/kaggle-final/metrics.csv`.

## What to watch

- **SFT:** `eval_loss` on the val split. The saved adapter is the best of those evals, not the last step.
- **Reward:** `eval_pairwise_accuracy` (chosen score higher than rejected). Also the printed count of pairs dropped because chosen and rejected became the same token ids. The sanity summary is how often the reference outscores the base answer.
- **Pairs:** how many prompts were written and how many were skipped for a small margin.
- **DPO:** `rewards/margins`, `rewards/accuracies`, and `logps/chosen` in the trainer log.
- **Eval:** ROUGE-L, BERTScore (rescaled with the library baseline), perplexity of the reference answers, and the pairwise win rates. A win counts only when both judge orders agree. Disagreement is a tie and is left out of the rate.

The Kaggle numbers are in the README.
