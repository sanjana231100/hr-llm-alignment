# HR LLM alignment

[![CI](https://github.com/sanjana231100/hr-llm-alignment/actions/workflows/ci.yml/badge.svg)](https://github.com/sanjana231100/hr-llm-alignment/actions/workflows/ci.yml)

QLoRA alignment of Mistral-7B (`mistralai/Mistral-7B-v0.1`) for HR and career questions: supervised fine-tuning, a reward model, then DPO. Trained on Kaggle GPUs.

Adapters: [sanjana231100/hr-llm-mistral-sft](https://huggingface.co/sanjana231100/hr-llm-mistral-sft) and [sanjana231100/hr-llm-mistral-dpo](https://huggingface.co/sanjana231100/hr-llm-mistral-dpo). The SFT adapter loads on the base model. The DPO adapter was trained on the merged SFT weights.

## Results

Held-out set of 201 prompts. The judge is Qwen2.5-7B-Instruct, run in both orders. A win counts only when both orders agree. Wins are for the first model named in the comparison. Full counts are in [`eval/results/kaggle-final/metrics.csv`](eval/results/kaggle-final/metrics.csv).

| Comparison | Wins | Losses | Ties |
|---|---:|---:|---:|
| DPO vs SFT | 73 | 8 | 120 |
| SFT vs base | 46 | 45 | 110 |
| DPO vs base | 48 | 27 | 126 |

SFT vs base is 46–45 with 110 ties. The judge splits those two models almost evenly.

The reward model’s pairwise accuracy went from 0.543 to 0.612 on 600 held-out Anthropic HH helpful-base validation pairs. It was trained on 5,400 pairs from that set. DPO was trained on a separate set of 2,435 HR preference pairs, one per train prompt. The 0.612 accuracy is the score on the 600 validation pairs.

Reference metrics, rounded from `metrics.csv` (three decimals, perplexity to two). BERTScore uses the library baseline rescaling. Perplexity is on the reference answers only.

| Model | ROUGE-L | BERTScore | Perplexity |
|---|---:|---:|---:|
| base | 0.131 | 0.091 | 3.62 |
| SFT | 0.446 | 0.572 | 2.40 |
| DPO | 0.429 | 0.557 | 2.46 |

On these reference metrics SFT is slightly ahead of DPO. The base model keeps writing after its answer: 188 of 201 outputs continue into further Human/Assistant turns and average 177 words, against about 30 for the references. The judge scored that full text. SFT and DPO average 26.6 and 32.4 words.

## Pipeline

```
split → SFT → merge → reward model → preference pairs → DPO → held-out eval
```

1. **Split.** `python -m src.data.make_splits` writes `data/splits/`. The checked-in ids already match a run of that command (seed 42). Sources and counts are in [data/README.md](data/README.md) and `data/splits/manifest.json`.
2. **SFT.** `python -m src.sft.train` trains QLoRA on the train split only. Prompt tokens are masked. Eval loss is on the validation split, and the saved adapter is the best of those evals.
3. **Merge.** `python -m src.sft.merge` merges the adapter into the fp16 base.
4. **Reward model.** `python -m src.reward.train` loads the merged SFT weights, adds a score head, and trains on Anthropic HH `helpful-base`. `python -m src.reward.sanity` then scores reference answers against base-model answers on the HR test prompts.
5. **Preference pairs.** `python -m src.pairs.generate` draws 4 samples per train prompt from the merged SFT model and keeps best against worst by the reward model.
6. **DPO.** `python -m src.dpo.train` starts from the merged SFT model with a new LoRA. The reference is that model with the adapter off.
7. **Eval.** `python -m eval.run_eval` writes greedy generations for the base model, the merged SFT model, and DPO, then reference metrics and the pairwise judge. The judge is a separate model, not the reward model.

## How to reproduce

The measured run used Kaggle’s free 2× T4 image, fp16, about 8 GPU hours. These GPUs do not run bf16. Install notes, Hub and W&B secrets, and which logs to watch are in [RUNBOOK.md](RUNBOOK.md).

```bash
pip install -r requirements.txt
python -m src.data.make_splits
python -m src.sft.train
python -m src.sft.merge
python -m src.reward.train
python -m src.reward.sanity
python -m src.pairs.generate
python -m src.dpo.train
python -m eval.run_eval
```

CPU checks that do not download Mistral-7B: `ruff check src eval tests` and `pytest`.

To load the released adapters, pass the base model explicitly. The DPO adapter’s `base_model_name_or_path` is the local merge path `./outputs/sft-merged`.

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base_id = "mistralai/Mistral-7B-v0.1"
base = AutoModelForCausalLM.from_pretrained(base_id, device_map="auto")
tokenizer = AutoTokenizer.from_pretrained(base_id)

sft = PeftModel.from_pretrained(base, "sanjana231100/hr-llm-mistral-sft")
merged = sft.merge_and_unload()
dpo = PeftModel.from_pretrained(merged, "sanjana231100/hr-llm-mistral-dpo")
```

Prompts use the same wrapper as training: `\n\nHuman: {question}\n\nAssistant:`.

## Results by question type

The data has no category field. `eval/by_type.py` assigns a type from the id prefix and the first keyword match. Career prompts (`career:` ids, 109) are checked for pay, progression, entry requirements, challenges, skills and tools, role, then workplace. HR policy prompts (`strova:` and `syncora:` ids, 92) are leave and time off, then performance, otherwise policy and compliance.

Syncora and strova are the same 46 dialogues, each asked twice, so the 201 prompts are 155 distinct questions. On 40 of those 46 pairs the base, SFT, and DPO outputs match across the two copies. The table counts all 201 rows, the same way `metrics.csv` does. ROUGE-L is rounded from [`eval/results/kaggle-final/by_type.csv`](eval/results/kaggle-final/by_type.csv). `python eval/by_type.py` rebuilds that file and checks it against `metrics.csv`. SFT vs base and DPO vs base use `decision_corrected` in the saved judge files.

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

Outside pay (11 ties) and performance (2 ties on one question asked twice), DPO has more wins than SFT in every type. Six of the 8 SFT wins over DPO are on HR policy prompts. Against the base model the split depends on the source: on career questions SFT wins 26 and loses 19, and on HR policy questions SFT wins 20 and loses 26 (22 of those 26 base wins are policy and compliance). DPO vs base is 23–13 on career questions and 25–14 on HR policy questions. Pay is where SFT and DPO have their highest ROUGE-L (0.675 and 0.630). Against base, those 11 prompts are 11 ties for SFT and 1 DPO win with 10 ties.

## Failure examples

Excerpts are copied from `eval/results/kaggle-final/generations.jsonl`. Verdicts are from the saved judge files.

**1. DPO gets a fact wrong that SFT had right.** "Which programming languages are important for an SEM Specialist?" The reference says SEM specialists "do not need to be skilled in programming", though HTML, CSS and JavaScript can help. SFT answered "Programming languages are not typically required for an SEM Specialist." DPO answered "Important programming languages for an SEM Specialist include JavaScript, Python, and SQL." The base model gave the same list. DPO vs SFT: SFT wins.

**2. Made-up overtime rates.** "Do public holidays have a different overtime calculation?" The reference says holiday overtime "is calculated separately and requires prior approval". SFT said "The first two hours are paid at 200% of the basic salary, and any additional hours are paid at 300%." Neither rate is in the reference. On the strova copy DPO repeated the same rates, and DPO beat SFT. On the syncora copy DPO said "The company follows the guidelines set by the government for such calculations", and SFT beat DPO. SFT lost to base on both copies.

**3. Contact details from other companies.** On the three "who should I contact" questions (each asked twice, so six rows), SFT and DPO both answered with "hr@biz2credit.com". The references give "the Human Resources (HR) Department" or "hr@kreedalabs.com". On "Is there a contact point for policy-related queries?" both gave "hr@bharatpe.com". The judge did not penalise this. On the "who should I contact" questions SFT and DPO both beat base, whose first reply was "I can help you with that." or pointed to "the Office of the Privacy Commissioner of Canada". The contact-point question was a tie against base.

**4. Wrong approver.** "Who has the authority to approve compensatory off for leadership roles?" The reference says the CEO. SFT said "delegated to the HR Head". DPO said "delegated to the CEO, COO, and CFO". DPO beat SFT, and SFT beat base, which said "the HR department or a designated manager".

**5. Both tuned models lose to base, and DPO loses to SFT.** "Can a self-declaration be submitted electronically?" Base answered "Yes, a self-declaration can be submitted electronically." SFT added "through the company's HR portal or any other authorized platform" and DPO added "either through the company's intranet or by emailing it to the designated HR or compliance department". The reference only says organizations use "digital forms or online platforms". Both tuned answers lost to base, and SFT beat DPO.

**6. Both tuned models lose to base on a career question.** "What are the daily tasks of an Insurance Underwriter?" The SFT and DPO answers are close to the reference ("reviewing insurance applications, assessing risk factors, calculating premiums..."). The base model's first turn is also close, and then it carries on with invented follow-up questions. The judge still picked base over both. This happened on 23 prompts in total, 11 of them policy and compliance.

**7. Longer is not always more accurate, but the judge often rewards it.** DPO answers are longer than SFT answers on 149 of 201 prompts (32.4 vs 26.6 words on average). Where DPO beat SFT, DPO averaged 36.8 words and SFT 27.1. Some of the extra length is padding. On "What happens after I submit an anonymous report?" DPO added "You will be notified of the outcome only if required by law or if it does not compromise the confidentiality of the process." DPO beat SFT there.

## Limitations

The judge favors the second answer: 251 of 402 orders on DPO vs SFT, 287 of 402 on SFT vs base, and 295 of 402 on DPO vs base. Every tie is the two orders disagreeing. SFT and DPO wrote the same text on 21 prompts, and the reward model’s held-out pairwise accuracy is 0.612, which lines up with reference metrics that slightly favor SFT. Counting each repeated policy question once, by dropping the 46 syncora rows, leaves 155 questions: DPO vs SFT 55 / 5 / 95, SFT vs base 36 / 32 / 87, DPO vs base 36 / 20 / 99. The tuned answers still invent emails, rates, and approvers. This is not a system to use for real HR or legal decisions.
