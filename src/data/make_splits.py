"""Write a fixed-seed held-out split of the HR Q&A rows.

Run from the repo root:

    python -m src.data.make_splits

The id of a row is a content hash, so the split does not depend on download order.
"""

import argparse
import hashlib

from src.data.hr_rows import load_hr_rows
from src.data.ids import assign_row_ids
from src.data.split import assign_grouped_splits, write_split_files


def main() -> None:
    parser = argparse.ArgumentParser(description="Write the HR train, val, and test ids.")
    parser.add_argument("--out", default="data/splits")
    parser.add_argument("--raw-dir", default="data/raw")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-size", type=int, default=200)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    args = parser.parse_args()

    rows, report = load_hr_rows(args.raw_dir)
    identified = assign_row_ids(rows)
    splits = assign_grouped_splits(
        identified,
        seed=args.seed,
        test_size=args.test_size,
        val_fraction=args.val_fraction,
    )
    n_unique = len({(row["user"], row["assistant"]) for row in identified})
    id_digest = hashlib.sha256(
        "\n".join(row["id"] for row in identified).encode()
    ).hexdigest()
    manifest = {
        "seed": args.seed,
        "test_size": args.test_size,
        "val_fraction": args.val_fraction,
        "n_total": len(identified),
        "n_unique": n_unique,
        "n_train": len(splits["train"]),
        "n_val": len(splits["val"]),
        "n_test": len(splits["test"]),
        "id_sha256": id_digest,
        "sources": report,
    }
    write_split_files(args.out, splits, manifest)
    print(
        f"wrote {args.out}: train={manifest['n_train']} "
        f"val={manifest['n_val']} test={manifest['n_test']}"
    )


if __name__ == "__main__":
    main()
