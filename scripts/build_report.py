"""Build Markdown leaderboard and HTML dashboard from summary.json."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stellar_moments_bench.report import generate_reports


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Stellar-Moments-Bench reports.")
    parser.add_argument("--summary", type=Path, default=ROOT / "results" / "judgments" / "summary.json")
    parser.add_argument("--md-out", type=Path, default=ROOT / "results" / "leaderboard.md")
    parser.add_argument("--html-out", type=Path, default=ROOT / "web" / "index.html")
    args = parser.parse_args()

    generate_reports(args.summary, args.md_out, args.html_out)


if __name__ == "__main__":
    main()
