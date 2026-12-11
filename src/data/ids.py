"""Stable row ids from source plus question and answer text."""

import hashlib


def assign_row_ids(rows: list[dict]) -> list[dict]:
    """Return a new list sorted by content hash, with unique ids.

    Input order does not matter. Duplicate text in one source gets a suffix.
    """
    decorated = []
    for row in rows:
        digest = hashlib.sha256(
            f"{row['source']}\n{row['user']}\n{row['assistant']}".encode()
        ).hexdigest()
        decorated.append((digest, row))
    decorated.sort(key=lambda item: (item[0], item[1]["source"]))
    counts: dict[str, int] = {}
    identified = []
    for digest, row in decorated:
        occurrence = counts.get(digest, 0)
        counts[digest] = occurrence + 1
        copied = dict(row)
        copied["id"] = f"{row['source']}:{digest[:16]}:{occurrence}"
        identified.append(copied)
    return identified
