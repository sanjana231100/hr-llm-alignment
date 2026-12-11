"""Load the HR Q&A rows the SFT run was built from.

Policy rows use the messages column. Career rows use question and answer.
A file at data/raw/<source>.jsonl overrides that Hub dataset. Syncora is
optional so a missing Hub repo does not drop the other two sources.
"""

import json
from pathlib import Path

from datasets import load_dataset

from src.data.ids import assign_row_ids
from src.data.qa import qa_from_example
from src.data.split import read_ids

SOURCES = (
    {
        "name": "syncora",
        "hub": "syncora/hr-policies-qa-dataset",
        "optional": True,
    },
    {
        "name": "strova",
        "hub": "strova-ai/hr-policies-qa-dataset",
        "optional": False,
    },
    {
        "name": "career",
        "hub": "Pradeep016/career-guidance-qa-dataset",
        "optional": False,
    },
)


def rows_from_mapping(source: str, example: dict) -> dict:
    pair = qa_from_example(example)
    if pair is None:
        raise ValueError(f"{source} row has no user/assistant, question/answer, or messages text")
    user, assistant = pair
    return {"source": source, "user": user, "assistant": assistant}


def load_local_jsonl(path: Path, source: str) -> list[dict]:
    rows = []
    with path.open() as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            payload = json.loads(line)
            if not isinstance(payload, dict):
                raise ValueError(f"{path}:{line_number} is not a JSON object")
            rows.append(rows_from_mapping(source, payload))
    return rows


def load_hub_split(hub_id: str, source: str) -> list[dict]:
    dataset = load_dataset(hub_id, split="train")
    return [rows_from_mapping(source, example) for example in dataset]


def load_hr_rows(raw_dir: str = "data/raw") -> tuple[list[dict], list[dict]]:
    """Return rows and a per-source report. Optional sources may be missing."""
    raw = Path(raw_dir)
    rows: list[dict] = []
    report: list[dict] = []
    for source in SOURCES:
        local_path = raw / f"{source['name']}.jsonl"
        loaded: list[dict] = []
        status = "loaded"
        origin = source["hub"]
        if local_path.is_file():
            loaded = load_local_jsonl(local_path, source["name"])
            origin = str(local_path)
            status = "loaded-local"
        else:
            try:
                loaded = load_hub_split(source["hub"], source["name"])
            except Exception as exc:
                if not source["optional"]:
                    raise RuntimeError(f"failed to load {source['hub']}") from exc
                status = "missing"
                report.append(
                    {
                        "name": source["name"],
                        "hub": source["hub"],
                        "rows": 0,
                        "status": status,
                        "error": str(exc).splitlines()[0][:300],
                    }
                )
                print(f"{source['name']}: not loaded ({source['hub']} unavailable, no {local_path})")
                continue
        empty = sum(1 for row in loaded if not row["user"] and not row["assistant"])
        if loaded and empty == len(loaded):
            raise RuntimeError(f"{source['name']} loaded {len(loaded)} rows but every row was empty")
        rows.extend(loaded)
        report.append(
            {
                "name": source["name"],
                "hub": origin,
                "rows": len(loaded),
                "empty_rows": empty,
                "status": status,
            }
        )
        print(f"{source['name']}: {len(loaded)} rows from {origin}")
    if not rows:
        raise RuntimeError("no HR rows loaded")
    print(f"total HR rows: {len(rows)}")
    return rows, report


def index_rows(raw_dir: str = "data/raw") -> dict[str, dict]:
    rows, _report = load_hr_rows(raw_dir)
    return {row["id"]: row for row in assign_row_ids(rows)}


def take_split(by_id: dict[str, dict], name: str, split_dir: str = "data/splits") -> list[dict]:
    """Take one split. Raises if a stored id is not in the rows that load today."""
    ids = read_ids(str(Path(split_dir) / f"{name}_ids.txt"))
    missing = [row_id for row_id in ids if row_id not in by_id]
    if missing:
        raise RuntimeError(
            f"{len(missing)} ids in {name} are not in the loaded sources. "
            "Re-run python -m src.data.make_splits if a local file was added or a Hub dataset changed."
        )
    return [by_id[row_id] for row_id in ids]


def load_split_rows(name: str, split_dir: str = "data/splits", raw_dir: str = "data/raw") -> list[dict]:
    return take_split(index_rows(raw_dir), name, split_dir)
