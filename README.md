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

## Results by question type

The held-out set has 201 prompts. The data has no category field, so each prompt was sorted by its source and a few keyword rules on the question text:

- Prompts from the career guidance source (`career:` ids, 109 prompts) are split into pay, progression, entry requirements, skills and tools, role, workplace and challenges. The rules are checked in that order, and the first match wins. For example, a question with "salary" goes to pay, and one with "progress" or "trajectory" goes to progression.
- Prompts from the two HR policy sources (`strova:` and `syncora:` ids, 92 prompts) go to leave and time off if they mention compensatory off, overtime, public holidays or work-life balance, to performance if they mention performance, and otherwise to policy and compliance.
- No test prompt is about payroll, benefits or onboarding, so those types are not in the table.

The two HR policy sources hold the same 46 dialogues. All 46 questions appear twice in the test set, once from each source, so the 201 prompts are 155 distinct questions. The outputs are the same for 40 of the 46 pairs, and the judge gave the same verdict on 43 or 44 of them depending on the comparison. The table counts all 201 rows, the same way the overall metrics do.

Win, loss and tie counts come from the saved judge files. The SFT vs base labels were corrected after the run; `eval/results/kaggle-final/judgments_sft_vs_base.jsonl` stores that correction in `decision_corrected`. DPO vs base is in `eval/results/kaggle-final/judgments_dpo_vs_base.jsonl`, and DPO vs SFT is in `eval/results/kaggle-final/judgments_dpo_vs_sft.jsonl`. Each pair was judged in both orders, and a tie means the two orders disagreed. ROUGE-L was recomputed with the same settings as `eval/metrics.py` (rouge-score 0.1.2, stemmer on). The overall means match `eval/results/kaggle-final/metrics.csv` exactly. `python eval/by_type.py` rebuilds `eval/results/kaggle-final/by_type.csv` and checks both.

| Question type | n | DPO vs SFT (DPO/SFT/tie) | SFT vs base (SFT/base/tie) | DPO vs base (DPO/base/tie) | ROUGE-L base | ROUGE-L SFT | ROUGE-L DPO |
|---|---:|---|---|---|---:|---:|---:|
| Leave and time off | 14 | 9 / 1 / 4 | 2 / 4 / 8 | 2 / 1 / 11 | 0.111 | 0.427 | 0.378 |
| Performance | 2 | 0 / 0 / 2 | 0 / 0 / 2 | 0 / 0 / 2 | 0.115 | 0.282 | 0.300 |
| Policy and compliance | 76 | 28 / 5 / 43 | 18 / 22 / 36 | 23 / 13 / 40 | 0.140 | 0.437 | 0.422 |
| Career: pay | 11 | 0 / 0 / 11 | 0 / 0 / 11 | 1 / 0 / 10 | 0.104 | 0.675 | 0.630 |
| Career: progression | 18 | 9 / 0 / 9 | 6 / 3 / 9 | 5 / 2 / 11 | 0.130 | 0.411 | 0.409 |
| Career: entry requirements | 19 | 7 / 0 / 12 | 4 / 4 / 11 | 4 / 3 / 12 | 0.128 | 0.485 | 0.477 |
| Career: challenges | 7 | 4 / 0 / 3 | 2 / 2 / 3 | 1 / 0 / 6 | 0.107 | 0.351 | 0.339 |
| Career: skills and tools | 19 | 5 / 1 / 13 | 9 / 2 / 8 | 7 / 2 / 10 | 0.130 | 0.403 | 0.397 |
| Career: role | 21 | 8 / 0 / 13 | 2 / 6 / 13 | 3 / 5 / 13 | 0.144 | 0.476 | 0.454 |
| Career: workplace | 14 | 3 / 1 / 10 | 3 / 2 / 9 | 2 / 1 / 11 | 0.129 | 0.412 | 0.391 |
| All HR policy | 92 | 37 / 6 / 49 | 20 / 26 / 46 | 25 / 14 / 53 | 0.135 | 0.432 | 0.412 |
| All career guidance | 109 | 36 / 2 / 71 | 26 / 19 / 64 | 23 / 13 / 73 | 0.128 | 0.458 | 0.443 |
| All | 201 | 73 / 8 / 120 | 46 / 45 / 110 | 48 / 27 / 126 | 0.131 | 0.446 | 0.429 |

What stands out:

- DPO beats SFT in every type except pay, where all 11 comparisons were ties, and performance, which has one question asked twice. Six of the 8 SFT wins over DPO are on HR policy prompts.
- Against the base model the picture depends on the source. On career questions SFT wins 26 and loses 19. On HR policy questions SFT wins 20 and loses 26, and most of those base wins (22 of 26) are policy and compliance questions. DPO does better against base on both halves: 23 to 13 on career and 25 to 14 on HR policy.
- ROUGE-L tells a different story from the judge. SFT and DPO score about three times the base ROUGE-L in every type, yet the judge calls SFT and base close to even. The base model keeps writing after its answer: 188 of its 201 outputs go on to make up more "Human:" and "Assistant:" turns, and they average 177 words against about 30 for the references. The judge saw that whole text.
- On the 11 pay questions the judge never picked a winner between SFT or DPO and base, apart from one DPO win. These are also where SFT and DPO have their highest ROUGE-L (0.675 and 0.630).

## Failure examples

All excerpts below are copied from `eval/results/kaggle-final/generations.jsonl`. Verdicts are from the saved judge files.

**1. DPO gets a fact wrong that SFT had right.** "Which programming languages are important for an SEM Specialist?" The reference says SEM specialists "do not need to be skilled in programming", though HTML, CSS and JavaScript can help. SFT answered "Programming languages are not typically required for an SEM Specialist." DPO answered "Important programming languages for an SEM Specialist include JavaScript, Python, and SQL." The base model gave the same list. DPO vs SFT: SFT wins.

**2. Made-up overtime rates.** "Do public holidays have a different overtime calculation?" The reference says holiday overtime "is calculated separately and requires prior approval". SFT said "The first two hours are paid at 200% of the basic salary, and any additional hours are paid at 300%." Neither rate is in the reference. On the strova copy DPO repeated the same rates, and DPO beat SFT. On the syncora copy DPO said "The company follows the guidelines set by the government for such calculations", and SFT beat DPO. SFT lost to base on both copies.

**3. Contact details from other companies.** On the three "who should I contact" questions (each asked twice, so six rows), SFT and DPO both answered with "hr@biz2credit.com". The references give "the Human Resources (HR) Department" or "hr@kreedalabs.com". On "Is there a contact point for policy-related queries?" both gave "hr@bharatpe.com". The judge did not penalise this. On the "who should I contact" questions SFT and DPO both beat base, whose first reply was "I can help you with that." or pointed to "the Office of the Privacy Commissioner of Canada". The contact-point question was a tie against base.

**4. Wrong approver.** "Who has the authority to approve compensatory off for leadership roles?" The reference says the CEO. SFT said "delegated to the HR Head". DPO said "delegated to the CEO, COO, and CFO". DPO beat SFT, and SFT beat base, which said "the HR department or a designated manager".

**5. Both tuned models lose to base, and DPO loses to SFT.** "Can a self-declaration be submitted electronically?" Base answered "Yes, a self-declaration can be submitted electronically." SFT added "through the company's HR portal or any other authorized platform" and DPO added "either through the company's intranet or by emailing it to the designated HR or compliance department". The reference only says organizations use "digital forms or online platforms". Both tuned answers lost to base, and SFT beat DPO.

**6. Both tuned models lose to base on a career question.** "What are the daily tasks of an Insurance Underwriter?" The SFT and DPO answers are close to the reference ("reviewing insurance applications, assessing risk factors, calculating premiums..."). The base model's first turn is also close, and then it carries on with invented follow-up questions. The judge still picked base over both. This happened on 23 prompts in total, 11 of them policy and compliance.

**7. Longer is not always more accurate, but the judge often rewards it.** DPO answers are longer than SFT answers on 149 of 201 prompts (32.4 vs 26.6 words on average). Where DPO beat SFT, DPO averaged 36.8 words and SFT 27.1. Some of the extra length is padding. On "What happens after I submit an anonymous report?" DPO added "You will be notified of the outcome only if required by law or if it does not compromise the confidentiality of the process." DPO beat SFT there.

## What I'd do next

- Fix the judge comparison before reading much into the win rates. The judge picked the second answer 251 of 402 times for DPO vs SFT, 287 of 402 for SFT vs base and 295 of 402 for DPO vs base. Every tie in all three comparisons is an order flip. A stronger judge, or a small human-labelled sample, would show whether SFT vs base really is 46 to 45 with 110 ties.
- Score the base model's first answer only, cut off at the next "Human:", as a check. Its answers run on in 188 of 201 cases, which makes the comparison with the short tuned answers uneven.
- Check facts, not just preference. The tuned models gave HR emails from other companies (10 answers each), invented overtime rates and named the wrong approver, and the judge often still preferred them. A check that pulls out emails, numbers and names and compares them with the reference would catch these.
- Improve the reward model. Its held-out pairwise accuracy is 0.612, and the preference pairs for DPO were built from its scores. That fits with DPO changing little from SFT: the two give the same text on 21 prompts, and ROUGE-L is slightly lower for DPO (0.429 vs 0.446).
- Look at HR policy questions separately. That is where SFT loses to base more often than it wins (20 to 26), and where 6 of the 8 DPO losses to SFT are.
- Stop SFT earlier or tune it less. Eval loss was lowest at step 100 (0.843) and rose to 1.057 by the end, so a checkpoint from around step 100 with fewer epochs is worth trying.
- Report results on distinct questions as well. Dropping the 46 repeated syncora rows leaves 155 questions: DPO vs SFT 55 / 5 / 95, SFT vs base 36 / 32 / 87, DPO vs base 36 / 20 / 99.

```bash
pip install -r requirements.txt
python -m src.data.make_splits
```

CPU checks are `ruff check src eval tests` and `pytest`. They do not download Mistral-7B.
