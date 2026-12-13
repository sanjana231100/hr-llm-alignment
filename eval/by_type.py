#!/usr/bin/env python3
"""Per-question-type breakdown of the held-out eval.

Reads the saved Kaggle outputs and writes eval/results/kaggle-final/by_type.csv.
Nothing is recomputed with a model. The judge verdicts are the saved ones.

The SFT vs base file keeps a corrected label (decision_corrected). The original
labels had the two sides swapped. DPO vs base is read the same way.

Defaults assume the command is run from the repo root:
  eval/results/kaggle-final/generations.jsonl
  eval/results/kaggle-final/judgments_dpo_vs_sft.jsonl
  eval/results/kaggle-final/judgments_sft_vs_base.jsonl
  eval/results/kaggle-final/judgments_dpo_vs_base.jsonl
  eval/results/kaggle-final/metrics.csv
  data/splits/test_ids.txt

The data has no category field. Each prompt gets a type from its id prefix
(career, or strova/syncora for the HR policy sets) and the keyword rules below.
The first match wins.

ROUGE-L matches eval/metrics.py: RougeScorer(["rougeL"], use_stemmer=True),
fmeasure of score(reference.strip(), prediction.strip()). The script stops if
the overall means or the win/loss/tie counts disagree with metrics.csv.
"""

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

# (type name, regex on the lowercased question). First match wins.
CAREER_RULES = [
    ("career_pay", r"salary|\bearn"),
    ("career_progression", r"progress|trajectory|growth path|begin working|start a career"),
    ("career_entry_requirements", r"degree|qualification|educational|entry-level"),
    ("career_challenges", r"challenge|difficult|problem"),
    ("career_skills_tools", r"skill|\btools?\b|technolog|\bsoftware\b(?! engineer)|programming language"),
    ("career_role", r"responsibilit|daily|job description|\bdo\?|does an?\b"),
    ("career_workplace", r"environment|where do|companies hire"),
]
POLICY_RULES = [
    ("leave_time_off", r"compensatory off|overtime|public holiday|\bleave\b|time off|work-life"),
    ("performance", r"performance"),
]


def question_text(prompt: str) -> str:
    text = " ".join(prompt.split())
    if text.startswith("Human:"):
        text = text[len("Human:") :]
    if text.endswith("Assistant:"):
        text = text[: -len("Assistant:")]
    return text.strip()


def question_type(row_id: str, prompt: str) -> str:
    text = question_text(prompt).lower()
    source = row_id.split(":")[0]
    if source == "career":
        for name, pattern in CAREER_RULES:
            if re.search(pattern, text):
                return name
        return "career_other"
    for name, pattern in POLICY_RULES:
        if re.search(pattern, text):
            return name
    return "policy_compliance"


def read_jsonl(path: Path) -> dict:
    out = {}
    with path.open() as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                out[row["id"]] = row
    return out


def verdict(row: dict) -> str:
    # judgments_sft_vs_base.jsonl and judgments_dpo_vs_base.jsonl store a
    # corrected label. judgments_dpo_vs_sft.jsonl only has decision.
    return row.get("decision_corrected", row["decision"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="eval/results/kaggle-final")
    parser.add_argument("--test-ids", default="data/splits/test_ids.txt")
    parser.add_argument("--metrics", default="eval/results/kaggle-final/metrics.csv")
    parser.add_argument("--out", default="eval/results/kaggle-final/by_type.csv")
    args = parser.parse_args()
    results = Path(args.results)

    from rouge_score import rouge_scorer

    generations = read_jsonl(results / "generations.jsonl")
    dpo_sft = read_jsonl(results / "judgments_dpo_vs_sft.jsonl")
    sft_base = read_jsonl(results / "judgments_sft_vs_base.jsonl")
    dpo_base = read_jsonl(results / "judgments_dpo_vs_base.jsonl")

    test_ids = Path(args.test_ids).read_text().split()
    ids = set(generations)
    if ids != set(test_ids):
        sys.exit("generation ids do not match data/splits/test_ids.txt")
    for name, table in (("dpo_vs_sft", dpo_sft), ("sft_vs_base", sft_base), ("dpo_vs_base", dpo_base)):
        if set(table) != ids:
            sys.exit(f"{name} ids do not match generations")

    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)

    def rouge(pred: str, ref: str) -> float:
        return scorer.score(ref.strip(), pred.strip())["rougeL"].fmeasure

    groups = defaultdict(list)
    for row_id, row in generations.items():
        groups[question_type(row_id, row["prompt"])].append(row_id)
    groups["all"] = list(generations)

    saved = {}
    with Path(args.metrics).open() as handle:
        for row in csv.DictReader(handle):
            saved[(row["metric"], row["model"])] = row["value"]
    for model in ("base", "sft", "dpo"):
        mean = sum(rouge(generations[i][model], generations[i]["reference"]) for i in generations) / len(generations)
        if f"{mean:.6f}" != saved[("rouge_l", model)]:
            sys.exit(f"ROUGE-L for {model} is {mean:.6f}, saved metric is {saved[('rouge_l', model)]}")

    checks = [
        ("dpo_vs_sft", dpo_sft, "dpo", "sft", "wins", "losses"),
        ("sft_vs_base", sft_base, "sft", "base", "sft_wins", "base_wins"),
        ("dpo_vs_base", dpo_base, "dpo", "base", "dpo_wins", "base_wins"),
    ]
    for label, table, left, right, left_key, right_key in checks:
        got = [sum(verdict(table[i]) == value for i in ids) for value in (left, right, "tie")]
        want = [int(saved[(key, label)]) for key in (left_key, right_key, "ties")]
        if got != want:
            sys.exit(f"{label} counts {got} do not match saved metrics {want}")

    order = [name for name, _ in POLICY_RULES] + ["policy_compliance"]
    order += [name for name, _ in CAREER_RULES] + ["career_other"]
    order = [name for name in order if name in groups]
    order += ["hr_policy_all", "career_all", "all"]

    groups["hr_policy_all"] = [i for i in generations if not i.startswith("career:")]
    groups["career_all"] = [i for i in generations if i.startswith("career:")]

    out_path = Path(args.out)
    fields = [
        "question_type",
        "n",
        "unique_questions",
        "dpo_vs_sft_dpo_wins",
        "dpo_vs_sft_sft_wins",
        "dpo_vs_sft_ties",
        "sft_vs_base_sft_wins",
        "sft_vs_base_base_wins",
        "sft_vs_base_ties",
        "dpo_vs_base_dpo_wins",
        "dpo_vs_base_base_wins",
        "dpo_vs_base_ties",
        "rouge_l_base",
        "rouge_l_sft",
        "rouge_l_dpo",
    ]
    with out_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for name in order:
            members = groups[name]
            record = {
                "question_type": name,
                "n": len(members),
                "unique_questions": len({generations[i]["prompt"] for i in members}),
            }
            for label, table, left, right in (
                ("dpo_vs_sft", dpo_sft, "dpo", "sft"),
                ("sft_vs_base", sft_base, "sft", "base"),
                ("dpo_vs_base", dpo_base, "dpo", "base"),
            ):
                record[f"{label}_{left}_wins"] = sum(verdict(table[i]) == left for i in members)
                record[f"{label}_{right}_wins"] = sum(verdict(table[i]) == right for i in members)
                record[f"{label}_ties"] = sum(verdict(table[i]) == "tie" for i in members)
            for model in ("base", "sft", "dpo"):
                mean = sum(rouge(generations[i][model], generations[i]["reference"]) for i in members) / len(members)
                record[f"rouge_l_{model}"] = f"{mean:.6f}"
            writer.writerow(record)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
