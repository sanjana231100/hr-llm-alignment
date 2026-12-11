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


def compare_pair(left: str, right: str, a_is_left: str | None, a_is_right: str | None) -> str:
    """Return `left`, `right`, or `tie`.

    `a_is_left` is the judge letter when answer A is `left` and B is `right`.
    `a_is_right` is the letter when A is `right` and B is `left`.
    A win counts only when both orders pick the same model.
    """
    if a_is_left not in {"A", "B"} or a_is_right not in {"A", "B"}:
        return "tie"
    first_picks_left = a_is_left == "A"
    second_picks_left = a_is_right == "B"
    if first_picks_left and second_picks_left:
        return left
    if (not first_picks_left) and (not second_picks_left):
        return right
    return "tie"


def decide(dpo_first: str | None, sft_first: str | None) -> str:
    """`dpo_first` is the verdict when A is DPO. `sft_first` is the swapped order.

    A judge that always picks the first position returns A both times, which is a tie.
    """
    return compare_pair("dpo", "sft", dpo_first, sft_first)


def summarize_pair(winners: list[str], left: str, right: str) -> dict:
    left_wins = sum(item == left for item in winners)
    right_wins = sum(item == right for item in winners)
    ties = sum(item == "tie" for item in winners)
    decisive = left_wins + right_wins
    return {
        "n": len(winners),
        "left": left,
        "right": right,
        "left_wins": left_wins,
        "right_wins": right_wins,
        "ties": ties,
        "win_rate": (left_wins / decisive) if decisive else None,
    }


def comparison_table(left: str, right: str, winners: list[str]) -> list[tuple[str, str, object]]:
    """Rows for metrics.csv. DPO vs SFT keeps the wins/losses names."""
    summary = summarize_pair(winners, left, right)
    label = f"{left}_vs_{right}"
    if (left, right) == ("dpo", "sft"):
        fields = [
            ("n", summary["n"]),
            ("wins", summary["left_wins"]),
            ("losses", summary["right_wins"]),
            ("ties", summary["ties"]),
            ("win_rate", summary["win_rate"]),
        ]
    else:
        fields = [
            ("n", summary["n"]),
            (f"{left}_wins", summary["left_wins"]),
            (f"{right}_wins", summary["right_wins"]),
            ("ties", summary["ties"]),
            ("win_rate", summary["win_rate"]),
        ]
    return [(metric, label, value) for metric, value in fields]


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
