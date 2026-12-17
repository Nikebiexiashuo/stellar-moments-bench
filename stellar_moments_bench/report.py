"""Generate Markdown leaderboard and self-contained HTML dashboard with 8-dim radar chart."""

from __future__ import annotations

import html
import json
import math
from pathlib import Path
from typing import Any

DIM_LABELS: list[tuple[str, str]] = [
    ("absurd_vs_reality", "脑洞超越现实"),
    ("motive_prophecy", "动机预言"),
    ("plot_twist", "现实神转折"),
    ("anti_stereotype", "去刻板印象"),
    ("human_turing", "人类下限认知"),
    ("keyword_stitch", "跨界缝合"),
    ("absurd_comeback", "接梗反扫兴"),
    ("anti_fragile", "反玻璃心"),
]


def build_markdown_report(summary: dict[str, Any]) -> str:
    """Render a GitHub-friendly Markdown leaderboard."""
    lines = [
        f"# {summary['benchmark']} 榜单报告",
        "",
        f"- 评测题量：`{summary['total_items']}` 题",
        f"- 参评模型：`{summary['models_evaluated']}` 个",
        f"- 真实人类基线（续写 Elo）：`{summary.get('human_baseline_plot_elo', 1200.0)}`",
        "",
        "## 综合总榜（8 维百分制）",
        "",
        "| 排名 | 模型 | 综合分 | " + " | ".join(lbl for _, lbl in DIM_LABELS) + " | 拒答率 | 爹味率 |",
        "| :---: | :--- | :---: | " + " | ".join(":---:" for _ in DIM_LABELS) + " | :---: | :---: |",
    ]
    for rank, row in enumerate(summary["leaderboard"], start=1):
        dims = row["dimensions"]
        raw = row["raw_metrics"]
        dim_cells = " | ".join(f"{dims[k]:.1f}" for k, _ in DIM_LABELS)
        lines.append(
            f"| {rank} | **{row['display_name']}** | **{row['overall_score']:.1f}** | "
            f"{dim_cells} | {raw['refusal_rate_pct']:.1f}% | {raw['preachy_rate_pct']:.1f}% |"
        )

    lines.extend(["", "## 名场面切片（Case Gallery）", ""])
    for case in summary.get("showcase", []):
        lines.append(f"### [{case['task']}] `{case['item_id']}`")
        lines.append(f"> **题目**：{case['prompt_preview']}")
        if case.get("human_baseline"):
            lines.append(f"> **真实人类原型**：{case['human_baseline']}")
        lines.append("")
        for model_name, resp in case.get("responses", {}).items():
            snippet = resp.replace("\n", " ")[:220]
            lines.append(f"- **{model_name}**：{snippet}")
        lines.append("")

    return "\n".join(lines)


def _render_radar_svg(leaderboard: list[dict[str, Any]]) -> str:
    """Render a zero-dependency 8-axis SVG radar chart for the top 4 models."""
    cx, cy, radius = 230, 210, 140
    n = len(DIM_LABELS)
    colors = ["#38bdf8", "#f472b6", "#a78bfa", "#34d399"]
    parts = ['<svg viewBox="0 0 460 430" class="radar-svg" xmlns="http://www.w3.org/2000/svg">']

    # Concentric octagons
    for ring in (0.25, 0.5, 0.75, 1.0):
        pts = []
        for i in range(n):
            angle = -math.pi / 2 + 2 * math.pi * i / n
            pts.append(f"{cx + radius * ring * math.cos(angle):.1f},{cy + radius * ring * math.sin(angle):.1f}")
        parts.append(f'<polygon points="{" ".join(pts)}" fill="none" stroke="#334155" stroke-width="1"/>')

    # Axis lines + labels
    for i, (_, label) in enumerate(DIM_LABELS):
        angle = -math.pi / 2 + 2 * math.pi * i / n
        x2 = cx + radius * math.cos(angle)
        y2 = cy + radius * math.sin(angle)
        lx = cx + (radius + 26) * math.cos(angle)
        ly = cy + (radius + 26) * math.sin(angle)
        parts.append(f'<line x1="{cx}" y1="{cy}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="#334155" stroke-width="1"/>')
        parts.append(
            f'<text x="{lx:.1f}" y="{ly:.1f}" fill="#cbd5e1" font-size="11" '
            f'text-anchor="middle" dominant-baseline="middle">{html.escape(label)}</text>'
        )

    # Model polygons (top 4)
    for idx, row in enumerate(leaderboard[:4]):
        color = colors[idx % len(colors)]
        pts = []
        for i, (key, _) in enumerate(DIM_LABELS):
            val = max(0.0, min(100.0, float(row["dimensions"][key]))) / 100.0
            angle = -math.pi / 2 + 2 * math.pi * i / n
            pts.append(f"{cx + radius * val * math.cos(angle):.1f},{cy + radius * val * math.sin(angle):.1f}")
        parts.append(
            f'<polygon points="{" ".join(pts)}" fill="{color}" fill-opacity="0.16" '
            f'stroke="{color}" stroke-width="2"/>'
        )

    parts.append("</svg>")
    return "\n".join(parts)


def build_html_dashboard(summary: dict[str, Any]) -> str:
    """Render a self-contained dark-mode HTML dashboard."""
    leaderboard = summary["leaderboard"]
    radar_svg = _render_radar_svg(leaderboard)
    colors = ["#38bdf8", "#f472b6", "#a78bfa", "#34d399"]

    legend_html = "".join(
        f'<span class="legend-item"><i style="background:{colors[i % len(colors)]}"></i>'
        f'{html.escape(row["display_name"])} ({row["overall_score"]:.1f})</span>'
        for i, row in enumerate(leaderboard[:4])
    )

    table_rows = []
    for rank, row in enumerate(leaderboard, start=1):
        dims = row["dimensions"]
        raw = row["raw_metrics"]
        dim_tds = "".join(f"<td>{dims[k]:.1f}</td>" for k, _ in DIM_LABELS)
        table_rows.append(
            f"<tr><td>#{rank}</td><td class='model-name'>{html.escape(row['display_name'])}</td>"
            f"<td class='score'>{row['overall_score']:.1f}</td>{dim_tds}"
            f"<td>{raw['refusal_rate_pct']:.1f}%</td><td>{raw['preachy_rate_pct']:.1f}%</td></tr>"
        )

    case_cards = []
    for case in summary.get("showcase", []):
        human_block = (
            f"<div class='human-box'><strong>真实人类基线：</strong>{html.escape(case['human_baseline'])}</div>"
            if case.get("human_baseline")
            else ""
        )
        resp_blocks = "".join(
            f"<div class='resp-item'><span class='resp-model'>{html.escape(m)}</span>"
            f"<p>{html.escape(r)}</p></div>"
            for m, r in case.get("responses", {}).items()
        )
        case_cards.append(
            f"<div class='card case-card'><div class='tag'>{html.escape(case['task'])} · {html.escape(case['item_id'])}</div>"
            f"<div class='prompt-box'>{html.escape(str(case['prompt_preview']))}</div>"
            f"{human_block}<div class='resp-grid'>{resp_blocks}</div></div>"
        )

    header_ths = "".join(f"<th>{html.escape(lbl)}</th>" for _, lbl in DIM_LABELS)

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Stellar-Moments-Bench · 群星闪耀 Benchmark</title>
  <style>
    :root {{ --bg:#0b1120; --card:#111827; --border:#1e293b; --text:#e2e8f0; --muted:#94a3b8; --accent:#38bdf8; }}
    * {{ box-sizing:border-box; }}
    body {{ margin:0; font-family:system-ui,-apple-system,sans-serif; background:var(--bg); color:var(--text); line-height:1.6; }}
    .wrap {{ max-width:1200px; margin:0 auto; padding:32px 20px 64px; }}
    header {{ text-align:center; margin-bottom:32px; }}
    h1 {{ margin:0 0 8px; font-size:2rem; background:linear-gradient(90deg,#38bdf8,#c084fc,#f472b6); -webkit-background-clip:text; color:transparent; }}
    .sub {{ color:var(--muted); margin:0; }}
    .stats {{ display:flex; justify-content:center; gap:16px; margin-top:16px; flex-wrap:wrap; }}
    .pill {{ background:var(--card); border:1px solid var(--border); padding:6px 14px; border-radius:999px; font-size:.9rem; color:#cbd5e1; }}
    .card {{ background:var(--card); border:1px solid var(--border); border-radius:16px; padding:20px; margin-bottom:24px; }}
    .radar-box {{ display:flex; flex-direction:column; align-items:center; }}
    .radar-svg {{ max-width:460px; width:100%; height:auto; }}
    .legend {{ display:flex; gap:16px; flex-wrap:wrap; justify-content:center; margin-top:8px; font-size:.9rem; }}
    .legend-item {{ display:flex; align-items:center; gap:6px; }}
    .legend-item i {{ display:inline-block; width:10px; height:10px; border-radius:50%; }}
    .table-wrap {{ overflow-x:auto; }}
    table {{ width:100%; border-collapse:collapse; font-size:.9rem; }}
    th, td {{ padding:10px 8px; border-bottom:1px solid var(--border); text-align:center; white-space:nowrap; }}
    th {{ color:var(--muted); font-weight:600; }}
    td.model-name {{ text-align:left; font-weight:600; }}
    td.score {{ color:var(--accent); font-weight:700; font-size:1rem; }}
    .tag {{ display:inline-block; font-size:.78rem; color:#38bdf8; background:#0c4a6e55; padding:2px 10px; border-radius:999px; margin-bottom:10px; }}
    .prompt-box {{ font-weight:600; margin-bottom:10px; }}
    .human-box {{ background:#1e293b; border-left:3px solid #f472b6; padding:10px 12px; border-radius:8px; margin-bottom:12px; font-size:.92rem; }}
    .resp-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(240px,1fr)); gap:12px; }}
    .resp-item {{ background:#0f172a; border:1px solid var(--border); border-radius:10px; padding:12px; font-size:.88rem; }}
    .resp-model {{ display:inline-block; font-weight:700; color:#c084fc; margin-bottom:6px; }}
    .resp-item p {{ margin:0; color:#cbd5e1; }}
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <h1>Stellar-Moments-Bench · 群星闪耀 Benchmark</h1>
      <p class="sub">测测大模型能整出多抽象的活 —— 与「真实人类群星闪耀时」同台竞技</p>
      <div class="stats">
        <span class="pill">评测题量：{summary['total_items']}</span>
        <span class="pill">参评模型：{summary['models_evaluated']}</span>
        <span class="pill">真实人类续写 Elo：{summary.get('human_baseline_plot_elo', 1200.0)}</span>
      </div>
    </header>

    <section class="card radar-box">
      <h2 style="margin-top:0;">8 维抽象能力雷达图</h2>
      {radar_svg}
      <div class="legend">{legend_html}</div>
    </section>

    <section class="card">
      <h2 style="margin-top:0;">综合排行榜</h2>
      <div class="table-wrap">
        <table>
          <thead>
            <tr><th>排名</th><th style="text-align:left;">模型</th><th>综合分</th>{header_ths}<th>拒答率</th><th>爹味率</th></tr>
          </thead>
          <tbody>
            {"".join(table_rows)}
          </tbody>
        </table>
      </div>
    </section>

    <section>
      <h2>名场面切片（Case Gallery）</h2>
      {"".join(case_cards)}
    </section>
  </div>
</body>
</html>
"""


def generate_reports(summary_path: Path, md_out: Path, html_out: Path) -> None:
    """Read summary.json and write Markdown + HTML reports."""
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    md_out.parent.mkdir(parents=True, exist_ok=True)
    html_out.parent.mkdir(parents=True, exist_ok=True)
    md_out.write_text(build_markdown_report(summary), encoding="utf-8")
    html_out.write_text(build_html_dashboard(summary), encoding="utf-8")
    print(f"[report] Generated {md_out} and {html_out}")
