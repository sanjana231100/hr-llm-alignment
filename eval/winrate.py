"""Position-debiased win rate. Ties are orders that disagree or do not parse."""

import re


def parse_ab(text: str | None) -> str | None:
    if text is None:
        return None
    stripped = text.strip().upper()
    if not stripped:
        return None
    first = stripped[0]
    if first in {"A", "B"} and (len(stripped) == 1 or not stripped[1].isalpha()):
        return first
    match = re.search(r"\b([AB])\b", stripped)
    if match is None:
        return None
    return match.group(1)


def decide(dpo_first: str | None, sft_first: str | None) -> str:
    """`dpo_first` is the verdict when A is DPO. `sft_first` is the swapped order.

    A judge that always picks the first position returns A both times, which is a tie.
    """
    if dpo_first not in {"A", "B"} or sft_first not in {"A", "B"}:
        return "tie"
    first_prefers_dpo = dpo_first == "A"
    second_prefers_dpo = sft_first == "B"
    if first_prefers_dpo and second_prefers_dpo:
        return "dpo"
    if (not first_prefers_dpo) and (not second_prefers_dpo):
        return "sft"
    return "tie"


def aggregate(decisions: list[str]) -> dict:
    wins = sum(decision == "dpo" for decision in decisions)
    losses = sum(decision == "sft" for decision in decisions)
    ties = sum(decision == "tie" for decision in decisions)
    decisive = wins + losses
    return {
        "n": len(decisions),
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "win_rate": (wins / decisive) if decisive else None,
    }
