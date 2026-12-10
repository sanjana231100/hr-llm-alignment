# Runbook

Run these from the repo root on a Kaggle GPU notebook (T4 or P100). Use the pinned `requirements.txt`. After install, check that `torch.cuda.is_available()` is true. If pip replaced the CUDA build of torch with a CPU wheel, reinstall the CUDA wheel before training.

Set `HF_TOKEN` (or `HUGGING_FACE_HUB_TOKEN`) as a Kaggle secret when a step pushes to the Hub. Set `WANDB_API_KEY` the same way, or `WANDB_MODE=disabled` to skip it. Do not write either value into a file.

fp16 is on and bf16 is off in every trainer. T4 and P100 do not run bf16.

Plan on about 3h for SFT, 3h for the reward model, 2h to generate pairs, 3h for DPO, and 6h for eval. Those are planning figures, not measured runtimes. The reward stage loads all of helpful-base after filtering. If that does not fit the session, the data is larger than the old 2,000-row run.

## Order

1. **Split.** `python -m src.data.make_splits`  
   Writes `data/splits/`. The checked-in ids already match a run of that command. See `data/README.md` if a source fails to download.

2. **SFT.** `python -m src.sft.train`  
   Train split only. Eval loss is logged on the val split. The best checkpoint by eval loss is the one saved. Loss is on the assistant tokens. Optional Hub push is `hub.push_to_hub` in `configs/sft_config.yaml` with `hub_strategy: every_save`.

3. **Merge.** `python -m src.sft.merge`  
   Merges the adapter into the fp16 base on CPU. This needs enough RAM for a 7B fp16 model. `--push` uploads it when `HF_TOKEN` is set.

4. **Reward model.** `python -m src.reward.train`  
   Loads `model.name` (the merged SFT directory). The LoRA task is `SEQ_CLS` and `score` is in `modules_to_save`. 10% of the filtered pairs are the eval set.

5. **Sanity check.** `python -m src.reward.sanity`  
   Greedy base-model answers on the HR test prompts, then reward scores for those answers and for the reference answers.

6. **Pairs.** `python -m src.pairs.generate`  
   Default mode `rm` draws 4 samples per train prompt at temperature 0.8, scores them, and keeps best vs worst when the margin is at least `margin_threshold` (default 0, which means the best score must be strictly higher). If the sanity check shows the reward model is not ranking references above base answers, set `mode: reference_fallback`. That mode uses the reference answer as chosen and one SFT sample as rejected.

7. **DPO.** `python -m src.dpo.train`  
   4-bit merged SFT, a new LoRA, `ref_model` left unset so the reference is the adapter turned off. beta 0.1, learning rate 5e-6, max length 512, max prompt length 256, one epoch, fp16, gradient checkpointing.

8. **Eval.** `python -m eval.run_eval`  
   Greedy base, merged SFT, and DPO on the same test prompts. Generations go to `eval/results/<run>/generations.jsonl` and metrics to `metrics.csv`. The judge defaults to `Qwen/Qwen2.5-7B-Instruct`. Set `judge.backend: openai` plus `JUDGE_API_BASE` and `JUDGE_API_KEY` for an OpenAI-compatible API. Each pair is judged in both orders. The reward model is not used as the judge.

## What to watch

- **SFT:** `eval_loss` on the val split. The saved adapter is the best of those evals, not the last step.
- **Reward:** `eval_pairwise_accuracy` (chosen score higher than rejected). Also the printed count of pairs dropped because chosen and rejected became the same token ids. The sanity summary is how often the reference outscores the base answer.
- **Pairs:** how many prompts were written and how many were skipped for a small margin.
- **DPO:** `rewards/margins`, `rewards/accuracies`, and `logps/chosen` in the trainer log.
- **Eval:** ROUGE-L, BERTScore (rescaled with the library baseline), perplexity of the reference answers, and the DPO-vs-SFT win rate. A win counts only when both judge orders agree. Disagreement is a tie and is left out of the rate.

No metric values are filled in here. They come from a run.
