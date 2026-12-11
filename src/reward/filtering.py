"""Left-truncate preference pairs and drop pairs that tokenize to the same ids."""


def left_truncate(token_ids: list[int], max_length: int) -> list[int]:
    if max_length < 1:
        raise ValueError("max_length must be at least 1")
    if len(token_ids) <= max_length:
        return list(token_ids)
    return list(token_ids[-max_length:])


def filter_tokenized_pairs(pairs: list[dict], max_length: int) -> tuple[list[dict], dict]:
    """Left-truncate to `max_length` and drop pairs whose ids then match.

    `n_truncated` counts pairs that were longer than `max_length` before the cut.
    Those pairs are kept unless the cut makes chosen and rejected identical.
    """
    stats = {"n_in": 0, "n_truncated": 0, "n_identical": 0, "n_kept": 0}
    kept = []
    for pair in pairs:
        stats["n_in"] += 1
        chosen = list(pair["chosen_ids"])
        rejected = list(pair["rejected_ids"])
        if len(chosen) > max_length or len(rejected) > max_length:
            stats["n_truncated"] += 1
        chosen = left_truncate(chosen, max_length)
        rejected = left_truncate(rejected, max_length)
        if chosen == rejected:
            stats["n_identical"] += 1
            continue
        updated = dict(pair)
        updated["chosen_ids"] = chosen
        updated["rejected_ids"] = rejected
        kept.append(updated)
    stats["n_kept"] = len(kept)
    return kept, stats


def cap_sorted_pairs(pairs: list, max_pairs: int | None) -> list:
    """Keep a prefix of `pairs`. The caller passes them already sorted by hash."""
    if max_pairs is None:
        return list(pairs)
    limit = int(max_pairs)
    if limit < 1:
        raise ValueError("max_pairs must be at least 1")
    return list(pairs[:limit])
