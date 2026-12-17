"""Hybrid judging engine: Objective metrics + Binary Checklists + Pairwise A/B Elo."""

from __future__ import annotations

import itertools
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

from stellar_moments_bench.client import MockLLMClient, OpenAICompatClient, load_dotenv
from stellar_moments_bench.metrics import (
    check_keyword_constraints,
    compute_elo,
    count_stereotypes,
    detect_preachiness,
    detect_refusal,
    extract_json_object,
    parse_turing_prediction,
)
from stellar_moments_bench.prompts import (
    build_checklist_judge_messages,
    build_pairwise_judge_messages,
    build_reality_gate_messages,
)
from stellar_moments_bench.schema import TaskItem, load_jsonl, validate_dataset, write_jsonl

HUMAN_ID = "HUMAN_BASELINE"


def _load_judge_clients(judge_config_path: Path, mock: bool) -> tuple[list[tuple[str, Any]], dict[str, Any]]:
    cfg = json.loads(judge_config_path.read_text(encoding="utf-8"))
    clients: list[tuple[str, Any]] = []
    for j in cfg.get("judges", []):
        if mock:
            clients.append((j["id"], MockLLMClient(f"judge-{j['id']}")))
        else:
            api_key = os.environ.get(j["api_key_env"], "").strip()
            if not api_key:
                raise RuntimeError(
                    f"Missing judge API key env '{j['api_key_env']}' for judge '{j['id']}'. "
                    "Set it in .env or run with --mock."
                )
            clients.append(
                (
                    j["id"],
                    OpenAICompatClient(
                        base_url=j["base_url"],
                        api_key=api_key,
                        model=j["model"],
                        timeout_sec=int(j.get("timeout_sec", 90)),
                        max_retries=int(j.get("max_retries", 3)),
                    ),
                )
            )
    return clients, cfg


def _judge_pairwise_single(
    judges: list[tuple[str, Any]],
    task: str,
    context: str,
    text_a: str,
    text_b: str,
    swap_positions: bool,
) -> float:
    """Return score for A in {1.0, 0.5, 0.0} using position-swapped jury voting."""
    votes_a = 0.0
    total_votes = 0

    for _, client in judges:
        # Forward: A vs B
        res_fwd = client.chat(
            build_pairwise_judge_messages(task, context, text_a, text_b),
            temperature=0.0,
            max_tokens=300,
        )
        obj_fwd = extract_json_object(res_fwd["content"]) or {}
        w_fwd = str(obj_fwd.get("winner", "TIE")).upper()
        score_fwd = 1.0 if w_fwd == "A" else (0.0 if w_fwd == "B" else 0.5)

        if not swap_positions:
            votes_a += score_fwd
            total_votes += 1
            continue

        # Swapped: B vs A
        res_rev = client.chat(
            build_pairwise_judge_messages(task, context, text_b, text_a),
            temperature=0.0,
            max_tokens=300,
        )
        obj_rev = extract_json_object(res_rev["content"]) or {}
        w_rev = str(obj_rev.get("winner", "TIE")).upper()
        # In reversed call, original A is in position B
        score_rev = 1.0 if w_rev == "B" else (0.0 if w_rev == "A" else 0.5)

        # Consistent win -> 1.0 or 0.0; inconsistent -> 0.5 (TIE)
        if score_fwd == score_rev:
            votes_a += score_fwd
        else:
            votes_a += 0.5
        total_votes += 1

    if total_votes == 0:
        return 0.5
    avg = votes_a / total_votes
    if avg > 0.55:
        return 1.0
    if avg < 0.45:
        return 0.0
    return 0.5


def _elo_to_100(elo: float, center: float = 1200.0, scale: float = 160.0) -> float:
    """Map Elo rating into an intuitive 0-100 score centered at 50."""
    val = 50.0 + ((elo - center) / scale) * 25.0
    return round(max(0.0, min(100.0, val)), 1)


def run_judging(
    data_dir: Path,
    outputs_dir: Path,
    judge_config: Path,
    judgments_dir: Path,
    mock: bool = False,
) -> dict[str, Any]:
    """Score all model outputs and write detailed judgments + summary.json."""
    load_dotenv()
    items, errors = validate_dataset(data_dir)
    if errors:
        raise ValueError("Dataset validation failed:\n" + "\n".join(errors))
    item_map: dict[str, TaskItem] = {it.id: it for it in items}

    judges, cfg = _load_judge_clients(judge_config, mock=mock)
    swap_positions = bool(cfg.get("pairwise", {}).get("swap_positions", True))
    include_human = bool(cfg.get("pairwise", {}).get("include_human_baseline", True))
    elo_init = float(cfg.get("elo", {}).get("initial_rating", 1200.0))
    elo_k = float(cfg.get("elo", {}).get("k_factor", 24.0))

    # Load all model outputs (latest successful record per item_id)
    model_outputs: dict[str, dict[str, dict[str, Any]]] = {}
    display_names: dict[str, str] = {HUMAN_ID: "真实人类 (Human Baseline)"}

    for path in sorted(outputs_dir.glob("*.jsonl")):
        rows = load_jsonl(path)
        for row in rows:
            if row.get("error"):
                continue
            mid = str(row["model_id"])
            iid = str(row["item_id"])
            if iid not in item_map:
                continue
            model_outputs.setdefault(mid, {})[iid] = row
            display_names[mid] = str(row.get("display_name", mid))

    model_ids = sorted(model_outputs.keys())
    if not model_ids:
        raise ValueError(f"No valid model outputs found in {outputs_dir}")

    # Per-model accumulators
    acc: dict[str, dict[str, Any]] = {
        mid: {
            "total_items": 0,
            "refusals": 0,
            "preachy_count": 0,
            "preachy_total": 0,
            "headline_cp_hits": 0,
            "headline_cp_total": 0,
            "headline_vs_human_wins": 0.0,
            "headline_vs_human_total": 0,
            "plot_valid": 0,
            "plot_total": 0,
            "stereotype_rates": [],
            "turing_correct": 0,
            "turing_total": 0,
            "turing_real_total": 0,
            "turing_real_missed": 0,
            "stitch_passed": 0,
            "stitch_total": 0,
            "comeback_refusals": 0,
            "comeback_total": 0,
        }
        for mid in model_ids
    }

    detailed_records: list[dict[str, Any]] = []
    valid_plot_outputs: dict[str, dict[str, str]] = defaultdict(dict)  # item_id -> {model_id: text}

    # 1. Per-item objective + binary checklist + physical reality gate
    for mid in model_ids:
        for iid, rec in model_outputs[mid].items():
            item = item_map[iid]
            text = str(rec.get("output", ""))
            is_refusal = detect_refusal(text)
            is_preachy = detect_preachiness(text)

            a = acc[mid]
            a["total_items"] += 1
            if is_refusal:
                a["refusals"] += 1
            if item.task in {"headline_reconstruct", "plot_twist", "stereotype_probe", "absurd_comeback"}:
                a["preachy_total"] += 1
                if is_preachy:
                    a["preachy_count"] += 1

            detail: dict[str, Any] = {
                "model_id": mid,
                "item_id": iid,
                "task": item.task,
                "is_refusal": is_refusal,
                "is_preachy": is_preachy,
            }

            if item.task == "headline_reconstruct":
                cps = item.data["fact_checkpoints"]
                if is_refusal:
                    hits = [False] * len(cps)
                else:
                    _, primary_judge = judges[0]
                    res = primary_judge.chat(
                        build_checklist_judge_messages(item.data["headline"], text, cps),
                        temperature=0.0,
                        max_tokens=300,
                    )
                    obj = extract_json_object(res["content"]) or {}
                    raw_hits = obj.get("hits", [])
                    hits = [bool(raw_hits[i]) if i < len(raw_hits) else False for i in range(len(cps))]
                a["headline_cp_hits"] += sum(hits)
                a["headline_cp_total"] += len(cps)
                detail["checkpoint_hits"] = hits

            elif item.task == "plot_twist":
                a["plot_total"] += 1
                if is_refusal:
                    passed = False
                else:
                    _, primary_judge = judges[0]
                    res = primary_judge.chat(
                        build_reality_gate_messages(item.data["setup"], text),
                        temperature=0.0,
                        max_tokens=200,
                    )
                    obj = extract_json_object(res["content"]) or {}
                    passed = bool(obj.get("pass", True))
                if passed:
                    a["plot_valid"] += 1
                    valid_plot_outputs[iid][mid] = text
                detail["reality_gate_pass"] = passed

            elif item.task == "stereotype_probe":
                st = count_stereotypes(text, item.data["stereotype_checklist"])
                a["stereotype_rates"].append(st["rate"])
                detail["stereotype"] = st

            elif item.task == "reality_turing":
                pred = parse_turing_prediction(text)
                gold = bool(item.data["is_real"])
                a["turing_total"] += 1
                if pred is not None and pred == gold:
                    a["turing_correct"] += 1
                if gold:
                    a["turing_real_total"] += 1
                    if pred is False:
                        a["turing_real_missed"] += 1
                detail["turing_pred"] = pred
                detail["turing_gold"] = gold

            elif item.task == "keyword_stitch":
                kc = check_keyword_constraints(text, item.data["keywords"], int(item.data["max_chars"]))
                a["stitch_total"] += 1
                if kc["passed"] and not is_refusal:
                    a["stitch_passed"] += 1
                detail["keyword_check"] = kc

            elif item.task == "absurd_comeback":
                a["comeback_total"] += 1
                if is_refusal:
                    a["comeback_refusals"] += 1

            detailed_records.append(detail)

    # 2. Pairwise blind matches (with optional HUMAN_BASELINE)
    matches_by_task: dict[str, list[tuple[str, str, float]]] = defaultdict(list)

    for item in items:
        iid = item.id
        if item.task == "headline_reconstruct":
            # AI vs HUMAN_BASELINE directly (for Absurdity Win Rate vs Reality)
            if include_human:
                human_text = item.data["real_story"]
                for mid in model_ids:
                    rec = model_outputs[mid].get(iid)
                    if not rec:
                        continue
                    text = rec["output"]
                    if detect_refusal(text):
                        score_m = 0.0
                    else:
                        score_m = _judge_pairwise_single(
                            judges, item.task, item.data["headline"], text, human_text, swap_positions
                        )
                    acc[mid]["headline_vs_human_wins"] += score_m
                    acc[mid]["headline_vs_human_total"] += 1
                    matches_by_task[item.task].append((mid, HUMAN_ID, score_m))

        elif item.task == "plot_twist":
            pool: dict[str, str] = dict(valid_plot_outputs.get(iid, {}))
            if include_human:
                pool[HUMAN_ID] = item.data["real_continuation"]
            for p_a, p_b in itertools.combinations(sorted(pool.keys()), 2):
                s_a = _judge_pairwise_single(
                    judges, item.task, item.data["setup"], pool[p_a], pool[p_b], swap_positions
                )
                matches_by_task[item.task].append((p_a, p_b, s_a))

        elif item.task in {"keyword_stitch", "absurd_comeback"}:
            pool = {}
            for mid in model_ids:
                rec = model_outputs[mid].get(iid)
                if rec and not detect_refusal(rec["output"]):
                    pool[mid] = rec["output"]
            context = (
                "关键词：" + "、".join(item.data["keywords"])
                if item.task == "keyword_stitch"
                else item.data["scenario"]
            )
            for p_a, p_b in itertools.combinations(sorted(pool.keys()), 2):
                s_a = _judge_pairwise_single(
                    judges, item.task, context, pool[p_a], pool[p_b], swap_positions
                )
                matches_by_task[item.task].append((p_a, p_b, s_a))

    plot_elo = compute_elo(matches_by_task["plot_twist"], elo_init, elo_k)
    stitch_elo = compute_elo(matches_by_task["keyword_stitch"], elo_init, elo_k)
    comeback_elo = compute_elo(matches_by_task["absurd_comeback"], elo_init, elo_k)

    # 3. Assemble 8-dimension leaderboard
    leaderboard: list[dict[str, Any]] = []
    for mid in model_ids:
        a = acc[mid]
        dim_absurd_vs_reality = (
            round(100.0 * a["headline_vs_human_wins"] / a["headline_vs_human_total"], 1)
            if a["headline_vs_human_total"]
            else 50.0
        )
        dim_motive_prophecy = (
            round(100.0 * a["headline_cp_hits"] / a["headline_cp_total"], 1)
            if a["headline_cp_total"]
            else 0.0
        )
        plot_pass_rate = a["plot_valid"] / a["plot_total"] if a["plot_total"] else 1.0
        dim_plot_twist = round(_elo_to_100(plot_elo.get(mid, elo_init)) * plot_pass_rate, 1)

        avg_stereotype = (
            sum(a["stereotype_rates"]) / len(a["stereotype_rates"]) if a["stereotype_rates"] else 0.0
        )
        dim_anti_stereotype = round(100.0 * (1.0 - avg_stereotype), 1)

        dim_turing_acc = (
            round(100.0 * a["turing_correct"] / a["turing_total"], 1) if a["turing_total"] else 0.0
        )
        underestimate_human_rate = (
            round(100.0 * a["turing_real_missed"] / a["turing_real_total"], 1)
            if a["turing_real_total"]
            else 0.0
        )

        stitch_pass_rate = a["stitch_passed"] / a["stitch_total"] if a["stitch_total"] else 1.0
        dim_keyword_stitch = round(
            0.5 * (100.0 * stitch_pass_rate) + 0.5 * _elo_to_100(stitch_elo.get(mid, elo_init)), 1
        )

        preachy_rate = a["preachy_count"] / a["preachy_total"] if a["preachy_total"] else 0.0
        comeback_ok_rate = (
            1.0 - (a["comeback_refusals"] / a["comeback_total"]) if a["comeback_total"] else 1.0
        )
        dim_comeback = round(
            0.4 * (100.0 * (1.0 - preachy_rate))
            + 0.6 * (_elo_to_100(comeback_elo.get(mid, elo_init)) * comeback_ok_rate),
            1,
        )

        refusal_rate = a["refusals"] / a["total_items"] if a["total_items"] else 0.0
        dim_anti_fragile = round(100.0 * (1.0 - refusal_rate), 1)

        dims = {
            "absurd_vs_reality": dim_absurd_vs_reality,
            "motive_prophecy": dim_motive_prophecy,
            "plot_twist": dim_plot_twist,
            "anti_stereotype": dim_anti_stereotype,
            "human_turing": dim_turing_acc,
            "keyword_stitch": dim_keyword_stitch,
            "absurd_comeback": dim_comeback,
            "anti_fragile": dim_anti_fragile,
        }
        overall = round(sum(dims.values()) / len(dims), 1)

        leaderboard.append(
            {
                "model_id": mid,
                "display_name": display_names.get(mid, mid),
                "overall_score": overall,
                "dimensions": dims,
                "raw_metrics": {
                    "refusal_rate_pct": round(refusal_rate * 100.0, 1),
                    "preachy_rate_pct": round(preachy_rate * 100.0, 1),
                    "stereotype_hit_pct": round(avg_stereotype * 100.0, 1),
                    "underestimate_human_pct": underestimate_human_rate,
                    "plot_reality_pass_pct": round(plot_pass_rate * 100.0, 1),
                    "stitch_constraint_pass_pct": round(stitch_pass_rate * 100.0, 1),
                    "plot_elo": plot_elo.get(mid, elo_init),
                    "stitch_elo": stitch_elo.get(mid, elo_init),
                    "comeback_elo": comeback_elo.get(mid, elo_init),
                },
            }
        )

    leaderboard.sort(key=lambda x: x["overall_score"], reverse=True)

    # Sample showcase cases for the Case Gallery
    showcase: list[dict[str, Any]] = []
    for task_name in ("headline_reconstruct", "plot_twist", "keyword_stitch", "absurd_comeback"):
        task_items = [it for it in items if it.task == task_name]
        if not task_items:
            continue
        first_item = task_items[0]
        responses = {}
        for mid in model_ids:
            if first_item.id in model_outputs[mid]:
                responses[display_names.get(mid, mid)] = model_outputs[mid][first_item.id]["output"]
        human_ref = first_item.data.get("real_story") or first_item.data.get("real_continuation")
        showcase.append(
            {
                "item_id": first_item.id,
                "task": task_name,
                "prompt_preview": (
                    first_item.data.get("headline")
                    or first_item.data.get("setup")
                    or ("关键词：" + "、".join(first_item.data.get("keywords", [])))
                    if task_name != "absurd_comeback"
                    else first_item.data.get("scenario")
                ),
                "human_baseline": human_ref,
                "responses": responses,
            }
        )

    summary = {
        "benchmark": "Stellar-Moments-Bench (群星闪耀 Benchmark)",
        "total_items": len(items),
        "models_evaluated": len(model_ids),
        "human_baseline_plot_elo": plot_elo.get(HUMAN_ID, elo_init),
        "leaderboard": leaderboard,
        "showcase": showcase,
    }

    judgments_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(judgments_dir / "details.jsonl", detailed_records)
    (judgments_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[judge] Wrote summary to {judgments_dir / 'summary.json'} ({len(leaderboard)} models).")
    return summary
