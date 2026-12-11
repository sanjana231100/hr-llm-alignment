"""Pick a chosen/rejected pair from scored samples, or fall back to the reference."""


def check_num_samples(num_samples: int) -> int:
    if num_samples < 2 or num_samples > 4:
        raise ValueError("num_samples must be from 2 to 4")
    return num_samples


def select_best_worst(scored: list[dict], margin_threshold: float) -> dict | None:
    """Keep the highest and lowest reward when the margin clears the threshold.

    Equal rewards are not a preference. `margin_threshold` of 0 keeps any pair
    whose best reward is strictly higher than its worst.
    """
    if margin_threshold < 0:
        raise ValueError("margin_threshold must be >= 0")
    if len(scored) < 2:
        return None
    ordered = sorted(scored, key=lambda row: (row["reward"], row["text"]))
    worst = ordered[0]
    best = ordered[-1]
    margin = best["reward"] - worst["reward"]
    if margin < margin_threshold or margin <= 0 or best["text"] == worst["text"]:
        return None
    return {
        "chosen": best["text"],
        "rejected": worst["text"],
        "margin": margin,
        "chosen_reward": best["reward"],
        "rejected_reward": worst["reward"],
    }


def reference_fallback(reference: str, sample: str) -> dict | None:
    """Chosen is the reference answer. Rejected is one SFT sample."""
    if reference is None or sample is None:
        return None
    if not reference.strip() or not sample.strip():
        return None
    if reference.strip() == sample.strip():
        return None
    return {"chosen": reference, "rejected": sample, "margin": None}
