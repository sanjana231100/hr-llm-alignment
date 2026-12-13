"""Fixed-seed splits. Membership depends only on the id list, the seed, and the sizes."""

import json
import random
from pathlib import Path


def assign_splits(
    ids: list[str],
    seed: int = 42,
    test_size: int = 200,
    val_fraction: float = 0.1,
) -> dict[str, list[str]]:
    """Hold out `test_size` ids, then take `val_fraction` of the remainder as validation."""
    if test_size < 1:
        raise ValueError("test_size must be at least 1")
    if not 0 < val_fraction < 1:
        raise ValueError("val_fraction must be between 0 and 1")
    ordered = list(ids)
    if len(ordered) <= test_size:
        raise ValueError(
            f"need more than {test_size} rows to hold out a test set, got {len(ordered)}"
        )
    rng = random.Random(seed)
    rng.shuffle(ordered)
    test = ordered[:test_size]
    rest = ordered[test_size:]
    n_val = int(len(rest) * val_fraction + 0.5)
    n_val = min(max(n_val, 1), len(rest) - 1)
    return {"test": test, "val": rest[:n_val], "train": rest[n_val:]}


def assign_grouped_splits(
    rows: list[dict],
    seed: int = 42,
    test_size: int = 200,
    val_fraction: float = 0.1,
) -> dict[str, list[str]]:
    """Split row ids, keeping identical question/answer text in one split.

    Syncora and strova currently repeat the same dialogues. A row-wise shuffle
    would put one copy in test and the other in train. Groups are assigned
    whole. The test group list stops once it holds at least `test_size` rows.
    """
    if test_size < 1:
        raise ValueError("test_size must be at least 1")
    if not 0 < val_fraction < 1:
        raise ValueError("val_fraction must be between 0 and 1")
    groups: dict[tuple[str, str], list[str]] = {}
    for row in rows:
        groups.setdefault((row["user"], row["assistant"]), []).append(row["id"])
    if not groups:
        raise ValueError("no rows to split")
    keys = sorted(groups)
    rng = random.Random(seed)
    rng.shuffle(keys)

    def take(pending: list[tuple[str, str]], target: int) -> tuple[list, list, int]:
        chosen = []
        count = 0
        rest = []
        started = False
        for key in pending:
            if started and count >= target:
                rest.append(key)
                continue
            chosen.append(key)
            count += len(groups[key])
            started = True
        return chosen, rest, count

    test_keys, rest_keys, n_test = take(keys, test_size)
    if not rest_keys:
        raise ValueError("test set consumed every row")
    n_rest = sum(len(groups[key]) for key in rest_keys)
    n_val_target = int(n_rest * val_fraction + 0.5)
    n_val_target = min(max(n_val_target, 1), n_rest - 1)
    val_keys, train_keys, _n_val = take(rest_keys, n_val_target)
    if not train_keys:
        raise ValueError("validation consumed every remaining row")

    def flatten(selected: list[tuple[str, str]]) -> list[str]:
        chosen_ids = []
        for key in selected:
            chosen_ids.extend(groups[key])
        return chosen_ids

    return {"test": flatten(test_keys), "val": flatten(val_keys), "train": flatten(train_keys)}


def train_val_split(
    ids: list[str],
    seed: int = 42,
    val_fraction: float = 0.1,
) -> tuple[list[str], list[str]]:
    """Shuffle `ids` and hold out `val_fraction` as the validation list."""
    if not 0 < val_fraction < 1:
        raise ValueError("val_fraction must be between 0 and 1")
    ordered = list(ids)
    if len(ordered) < 2:
        raise ValueError("need at least 2 rows to hold out a validation set")
    rng = random.Random(seed)
    rng.shuffle(ordered)
    n_val = int(len(ordered) * val_fraction + 0.5)
    n_val = min(max(n_val, 1), len(ordered) - 1)
    return ordered[n_val:], ordered[:n_val]


def read_ids(path: str) -> list[str]:
    ids = []
    with open(path) as handle:
        for line in handle:
            line = line.strip()
            if line:
                ids.append(line)
    return ids


def write_ids(path: str, ids: list[str]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w") as handle:
        for row_id in ids:
            handle.write(row_id + "\n")


def write_split_files(directory: str, splits: dict[str, list[str]], manifest: dict) -> None:
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    for name in ("train", "val", "test"):
        write_ids(str(out / f"{name}_ids.txt"), sorted(splits[name]))
    with (out / "manifest.json").open("w") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
        handle.write("\n")
