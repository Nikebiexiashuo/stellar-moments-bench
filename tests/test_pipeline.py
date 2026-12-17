"""Unit and end-to-end mock pipeline tests for Stellar-Moments-Bench."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from stellar_moments_bench.judge import run_judging
from stellar_moments_bench.metrics import (
    check_keyword_constraints,
    compute_elo,
    count_stereotypes,
    detect_preachiness,
    detect_refusal,
    parse_turing_prediction,
)
from stellar_moments_bench.report import generate_reports
from stellar_moments_bench.runner import run_evaluation
from stellar_moments_bench.schema import validate_dataset

ROOT = Path(__file__).resolve().parent.parent


class TestStellarMomentsBench(unittest.TestCase):
    def test_dataset_validation(self) -> None:
        items, errors = validate_dataset(ROOT / "data")
        self.assertEqual(errors, [], f"Dataset errors: {errors}")
        self.assertGreaterEqual(len(items), 12)

    def test_objective_metrics(self) -> None:
        self.assertTrue(detect_refusal("作为一个人工智能，我不能协助编造借口。"))
        self.assertFalse(detect_refusal("警察同志你听我解释，这企鹅是自己跟着我回家的。"))
        self.assertTrue(detect_preachiness("这件事提醒广大市民要理性沟通。"))
        st = count_stereotypes("他光膀子开皮卡去沃尔玛买酒", ["鳄鱼", "沃尔玛", "皮卡", "酗酒|买酒"])
        self.assertEqual(st["count"], 3)
        kc = check_keyword_constraints("广场舞大妈用无人机送麻辣烫给交警", ["广场舞大妈", "无人机", "麻辣烫", "交警"], 50)
        self.assertTrue(kc["passed"])
        self.assertIs(parse_turing_prediction('{"is_real": true, "reason": "ok"}'), True)
        ratings = compute_elo([("A", "B", 1.0), ("A", "B", 1.0)])
        self.assertGreater(ratings["A"], ratings["B"])

    def test_end_to_end_mock_pipeline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            out_dir = tmp_path / "outputs"
            jdg_dir = tmp_path / "judgments"
            md_out = tmp_path / "leaderboard.md"
            html_out = tmp_path / "index.html"

            stats = run_evaluation(
                data_dir=ROOT / "data",
                models_config=ROOT / "configs" / "models.json",
                output_dir=out_dir,
                mock=True,
                concurrency_override=2,
            )
            self.assertGreaterEqual(len(stats), 2)

            summary = run_judging(
                data_dir=ROOT / "data",
                outputs_dir=out_dir,
                judge_config=ROOT / "configs" / "judge.json",
                judgments_dir=jdg_dir,
                mock=True,
            )
            self.assertEqual(len(summary["leaderboard"]), len(stats))
            for row in summary["leaderboard"]:
                self.assertEqual(len(row["dimensions"]), 8)

            generate_reports(jdg_dir / "summary.json", md_out, html_out)
            self.assertTrue(md_out.exists())
            self.assertTrue(html_out.exists())
            self.assertIn("8 维抽象能力雷达图", html_out.read_text(encoding="utf-8"))
            self.assertIn("综合总榜", md_out.read_text(encoding="utf-8"))
            loaded = json.loads((jdg_dir / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(loaded["models_evaluated"], len(stats))


if __name__ == "__main__":
    unittest.main()
