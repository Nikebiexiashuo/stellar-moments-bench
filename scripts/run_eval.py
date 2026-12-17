"""Run candidate models on Stellar-Moments-Bench tasks."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stellar_moments_bench.runner import run_evaluation


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stellar-Moments-Bench evaluation.")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--models-config", type=Path, default=ROOT / "configs" / "models.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "outputs")
    parser.add_argument("--tasks", nargs="*", default=None, help="Subset of tasks to run")
    parser.add_argument("--models", nargs="*", default=None, help="Subset of model IDs to run")
    parser.add_argument("--concurrency", type=int, default=None)
    parser.add_argument("--mock", action="store_true", help="Run with built-in deterministic mock models")
    args = parser.parse_args()

    run_evaluation(
        data_dir=args.data_dir,
        models_config=args.models_config,
        output_dir=args.output_dir,
        tasks=args.tasks,
        model_ids=args.models,
        mock=args.mock,
        concurrency_override=args.concurrency,
    )


if __name__ == "__main__":
    main()
