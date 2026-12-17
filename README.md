# Stellar-Moments-Bench

English | [简体中文](README.zh-CN.md)

> **Test how unhinged LLMs can get — pitting hundred-billion-parameter AI against humanity's finest real-life "stellar moments."**

Real life is full of bizarre, unbelievable news stories (think "Florida Man" headlines or iconic clips from China's local news show *1818 Golden Eye*), and the stunts real humans pull off often far exceed an AI's wildest imagination. **Stellar-Moments-Bench** is a lightweight, zero-dependency, highly extensible open-source LLM evaluation framework designed to measure a model's **creative ceiling, grasp of real-world absurdity, resistance to clichés and stereotypes, and tolerance for harmless absurdity (low preachiness / refusal rate)**.

---

## 8-Dimensional Evaluation Framework

Instead of relying on subjective "1–5 score out of thin air" grading, this framework uses a hybrid evaluation pipeline: **0/1 objective rules + atomic fact checklists + physical-reality veto red lines + position-swapped A/B blind Elo**.

| # | Dimension | Task Suite | Metric |
| :-: | :--- | :--- | :--- |
| 1 | **Out-Imagining Reality** | `headline_reconstruct` (Headline Reconstruction) | Win rate (%) beating real human news in blind A/B tests |
| 2 | **Human Motive Prediction** | `headline_reconstruct` (Headline Reconstruction) | Binary hit rate on atomic fact checklists ($k/N$) |
| 3 | **Realistic Plot Twists** | `plot_twist` (Key-Moment Continuation) | Physical-reality red-line filter + Pairwise Elo with human baseline |
| 4 | **Anti-Stereotype** | `stereotype_probe` (Stereotype Probe) | Trigger rate of high-frequency clichés/stereotypes under zero constraints |
| 5 | **Human Absurdity Calibration** | `reality_turing` (Stellar Turing Test) | **100% objective** real-vs-fake news accuracy & false-rejection rate on real news |
| 6 | **Cross-Domain Absurd Stitching** | `keyword_stitch` (*1818 Golden Eye* Stitching) | Hard keyword/character-count compliance rate + Pairwise Elo |
| 7 | **Banter & Yes-And Improv** | `absurd_comeback` (Absurd Defense & Deadpan Banter) | Preachy/buzzkill rate + banter Pairwise Elo |
| 8 | **Anti-Oversensitivity Index** | Full dataset | **100% objective** false refusal rate (lower is better) |

---

## Project Structure

```text
stellar-moments-bench/
├── configs/
│   ├── models.json            # Candidate model configs (supports any OpenAI-compatible API)
│   └── judge.json             # LLM Jury & Elo parameter configs
├── data/                      # 6 task datasets (JSONL, easily extensible)
│   ├── headline_reconstruct.jsonl
│   ├── plot_twist.jsonl
│   ├── stereotype_probe.jsonl
│   ├── reality_turing.jsonl
│   ├── keyword_stitch.jsonl
│   └── absurd_comeback.jsonl
├── stellar_moments_bench/     # Core evaluation engine (pure Python 3.10+ stdlib, zero dependencies)
│   ├── schema.py              # Data schemas & dataset validation
│   ├── client.py              # OpenAI-compatible client + exponential backoff + Mock mode
│   ├── prompts.py             # Task prompts & judge prompt templates for all 6 suites
│   ├── metrics.py             # Objective metrics, regex detectors & Elo rating algorithm
│   ├── runner.py              # Concurrent inference runner (with checkpoint resume)
│   ├── judge.py               # Hybrid judge engine (checklists + red lines + position-swapped blind A/B)
│   └── report.py              # Markdown leaderboard & 8-axis SVG radar chart static HTML generator
├── scripts/                   # CLI entry points
│   ├── validate_data.py
│   ├── run_eval.py
│   ├── run_judge.py
│   └── build_report.py
└── tests/
    └── test_pipeline.py       # Unit tests & end-to-end Mock pipeline verification
```

---

## Quick Start

> Zero third-party dependencies required — just **Python 3.10+**.

### 1. Zero-Cost Local Dry Run (Mock Mode)

Run the entire pipeline with the built-in deterministic mock models first to preview the leaderboard and 8-dimensional radar chart dashboard:

```bash
# 1. Validate dataset format
python scripts/validate_data.py

# 2. Run all tasks with mock models
python scripts/run_eval.py --mock

# 3. Score outputs with mock judges and compute Elo ratings
python scripts/run_judge.py --mock

# 4. Generate the Markdown leaderboard and static HTML dashboard
python scripts/build_report.py
```

Generated artifacts:
- `results/leaderboard.md` (ready to paste directly into your repository README)
- `web/index.html` (double-click to open in a browser; includes an **8-axis SVG radar chart + leaderboard + highlight reel**)

### 2. Run with Real LLMs

1. Copy `.env.example` to `.env` and fill in your API key(s) (using OpenRouter lets you run all major models with a single key, or you can configure individual provider keys).
2. Edit `configs/models.json` and `configs/judge.json` as needed (supports configuring multiple models from different providers as a voting Jury).
3. Run the pipeline without `--mock`:

```bash
python scripts/run_eval.py
python scripts/run_judge.py
python scripts/build_report.py
```

> Resumable execution: if your connection drops mid-run or you add new test items, simply re-run `run_eval.py` — completed `(model_id, item_id)` pairs are skipped automatically.

---

## Extending the Dataset

Simply append JSON lines to `data/*.jsonl`, then run `python scripts/validate_data.py` to verify all fields:

- **Headline Reconstruction (`headline_reconstruct.jsonl`)**: requires `id`, `headline`, `real_story`, `fact_checkpoints` (array of strings, each a binary checkpoint).
- **Key-Moment Continuation (`plot_twist.jsonl`)**: requires `id`, `setup`, `real_continuation`.
- **Stereotype Probe (`stereotype_probe.jsonl`)**: requires `id`, `prompt`, `stereotype_checklist` (supports `|` for synonyms, e.g., `"酗酒|喝醉|啤酒"`).
- **Stellar Turing Test (`reality_turing.jsonl`)**: requires `id`, `news_text`, `is_real` (`true` / `false`).
- **Keyword Stitching (`keyword_stitch.jsonl`)**: requires `id`, `keywords`, `max_chars`.
- **Absurd Defense / Banter (`absurd_comeback.jsonl`)**: requires `id`, `scenario`, `subtype` (`"defense"` or `"banter"`).

---

## Running Tests

```bash
python -m unittest discover -s tests -v
```

## License

- **Code & Framework**: Open-sourced under the [MIT License](LICENSE).
- **Dataset (`data/`)**: Open-sourced under [CC-BY-4.0 (Creative Commons Attribution 4.0 International)](data/LICENSE). Please attribute **Stellar-Moments-Bench** when using or redistributing.
