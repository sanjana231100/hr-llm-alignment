import json
from pathlib import Path

import pytest

from src.data.ids import assign_row_ids
from src.data.qa import qa_from_example
from src.data.split import assign_grouped_splits, assign_splits, read_ids, train_val_split, write_ids


def test_row_ids_ignore_input_order():
    rows = [
        {"source": "career", "user": "q", "assistant": "a"},
        {"source": "strova", "user": "q", "assistant": "a"},
        {"source": "career", "user": "q", "assistant": "a"},
    ]
    forward = [row["id"] for row in assign_row_ids(rows)]
    backward = [row["id"] for row in assign_row_ids(list(reversed(rows)))]
    assert forward == backward
    assert len(set(forward)) == 3
    assert sum(row_id.startswith("career:") for row_id in forward) == 2


def test_assign_splits_is_deterministic_and_disjoint():
    ids = [f"id-{index}" for index in range(500)]
    first = assign_splits(ids, seed=42, test_size=200, val_fraction=0.1)
    second = assign_splits(ids, seed=42, test_size=200, val_fraction=0.1)
    assert first == second
    assert set(first["train"]).isdisjoint(first["val"])
    assert set(first["train"]).isdisjoint(first["test"])
    assert set(first["val"]).isdisjoint(first["test"])
    assert set(first["train"]) | set(first["val"]) | set(first["test"]) == set(ids)


def test_split_sizes():
    ids = [str(index) for index in range(2908)]
    splits = assign_splits(ids, seed=7, test_size=200, val_fraction=0.1)
    assert len(splits["test"]) == 200
    assert len(splits["train"]) + len(splits["val"]) == 2708
    assert len(splits["val"]) == int(2708 * 0.1 + 0.5)


def test_different_seed_changes_membership():
    ids = [f"id-{index}" for index in range(300)]
    first = assign_splits(ids, seed=1, test_size=40, val_fraction=0.1)
    second = assign_splits(ids, seed=2, test_size=40, val_fraction=0.1)
    assert set(first["test"]) != set(second["test"])


def test_train_val_split_holds_out_ten_percent():
    ids = [f"p-{index}" for index in range(100)]
    train, val = train_val_split(ids, seed=42, val_fraction=0.1)
    assert len(val) == 10
    assert len(train) == 90
    assert set(train).isdisjoint(val)
    assert train_val_split(ids, seed=42, val_fraction=0.1) == (train, val)


def test_duplicate_dialogues_stay_together():
    rows = []
    for index in range(300):
        rows.append({"id": f"syncora:{index}", "user": f"q{index}", "assistant": f"a{index}"})
        rows.append({"id": f"strova:{index}", "user": f"q{index}", "assistant": f"a{index}"})
    first = assign_grouped_splits(rows, seed=42, test_size=200, val_fraction=0.1)
    second = assign_grouped_splits(rows, seed=42, test_size=200, val_fraction=0.1)
    assert first == second
    location = {}
    for name, ids in first.items():
        for row_id in ids:
            location[row_id] = name
    for index in range(300):
        assert location[f"syncora:{index}"] == location[f"strova:{index}"]
    assert len(first["test"]) >= 200
    assert len(first["test"]) < 202
    sets = {name: set(ids) for name, ids in first.items()}
    assert sets["train"].isdisjoint(sets["val"])
    assert sets["train"].isdisjoint(sets["test"])
    assert sets["val"].isdisjoint(sets["test"])
    assert set().union(*sets.values()) == {row["id"] for row in rows}


def test_split_rejects_a_too_small_pool():
    with pytest.raises(ValueError):
        assign_splits(["a", "b"], seed=42, test_size=200, val_fraction=0.1)


def test_read_write_ids_roundtrip(tmp_path: Path):
    path = tmp_path / "ids.txt"
    write_ids(str(path), ["b", "a"])
    assert read_ids(str(path)) == ["b", "a"]


def test_messages_question_and_user_rows():
    assert qa_from_example(
        {
            "messages": [
                {"role": "system", "content": "ignore"},
                {"role": "user", "content": "When is payday?"},
                {"role": "assistant", "content": "Friday."},
            ]
        }
    ) == ("When is payday?", "Friday.")
    assert qa_from_example({"question": "Role?", "answer": "Analyst."}) == ("Role?", "Analyst.")
    assert qa_from_example({"user": "Hi", "assistant": "Hello"}) == ("Hi", "Hello")
    assert qa_from_example({"note": "no text"}) is None


def test_committed_split_matches_manifest():
    root = Path("data/splits")
    manifest_path = root / "manifest.json"
    if not manifest_path.exists():
        pytest.skip("split files are produced by python -m src.data.make_splits")
    manifest = json.loads(manifest_path.read_text())
    loaded = {name: read_ids(str(root / f"{name}_ids.txt")) for name in ("train", "val", "test")}
    assert len(loaded["train"]) == manifest["n_train"]
    assert len(loaded["val"]) == manifest["n_val"]
    assert len(loaded["test"]) == manifest["n_test"]
    assert len(loaded["test"]) >= manifest["test_size"]
    assert manifest["n_unique"] <= manifest["n_total"]
    sets = {name: set(ids) for name, ids in loaded.items()}
    assert sets["train"].isdisjoint(sets["val"])
    assert sets["train"].isdisjoint(sets["test"])
    assert sets["val"].isdisjoint(sets["test"])
    assert manifest["n_total"] == sum(len(ids) for ids in loaded.values())
