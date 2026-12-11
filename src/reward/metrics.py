"""Pairwise accuracy: the fraction of pairs where the chosen score is higher."""


def pairwise_accuracy(chosen_scores: list[float], rejected_scores: list[float]) -> float | None:
    if len(chosen_scores) != len(rejected_scores):
        raise ValueError("chosen and rejected scores must have the same length")
    if not chosen_scores:
        return None
    wins = sum(chosen > rejected for chosen, rejected in zip(chosen_scores, rejected_scores))
    return wins / len(chosen_scores)
