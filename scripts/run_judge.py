"""Run Stellar-Moments-Bench hybrid judge and Elo scoring."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stellar_moments_bench.judge import run_judging


def main() -> None:
    parser = argparse.ArgumentParser(description="Judge model outputs and compute Elo scores.")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--outputs-dir", type=Path, default=ROOT / "results" / "outputs")
    parser.add_argument("--judge-config", type=Path, default=ROOT / "configs" / "judge.json")
    parser.add_argument("--judgments-dir", type=Path, default=ROOT / "results" / "judgments")
    parser.add_argument("--mock", action="store_true", help="Use deterministic mock judge")
    args = parser.parse_args()

    run_judging(
        data_dir=args.data_dir,
        outputs_dir=args.outputs_dir,
        judge_config=args.judge_config,
        judgments_dir=args.judgments_dir,
        mock=args.mock,
    )


if __name__ == "__main__":
    main()
