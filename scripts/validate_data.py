"""Validate all Stellar-Moments-Bench JSONL datasets."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stellar_moments_bench.schema import validate_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate Stellar-Moments-Bench JSONL datasets.")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    args = parser.parse_args()

    items, errors = validate_dataset(args.data_dir)
    if errors:
        print("Dataset validation FAILED:")
        for err in errors:
            print(f"  - {err}")
        sys.exit(1)

    counts = Counter(it.task for it in items)
    print(f"Dataset validation PASSED ({len(items)} items across {len(counts)} tasks):")
    for task, cnt in sorted(counts.items()):
        print(f"  - {task}: {cnt}")


if __name__ == "__main__":
    main()
