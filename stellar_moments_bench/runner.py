"""Concurrent evaluation runner with checkpoint resume and mock mode."""

from __future__ import annotations

import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from stellar_moments_bench.client import MockLLMClient, OpenAICompatClient, load_dotenv
from stellar_moments_bench.prompts import build_candidate_messages
from stellar_moments_bench.schema import (
    ModelConfig,
    TaskItem,
    append_jsonl,
    load_jsonl,
    load_models_config,
    validate_dataset,
)


def _make_client(model_cfg: ModelConfig, mock: bool) -> OpenAICompatClient | MockLLMClient:
    if mock:
        return MockLLMClient(model_cfg.id)
    api_key = os.environ.get(model_cfg.api_key_env, "").strip()
    if not api_key:
        raise RuntimeError(
            f"Missing API key env '{model_cfg.api_key_env}' for model '{model_cfg.id}'. "
            "Set it in .env or run with --mock."
        )
    return OpenAICompatClient(
        base_url=model_cfg.base_url,
        api_key=api_key,
        model=model_cfg.model,
        timeout_sec=model_cfg.timeout_sec,
        max_retries=model_cfg.max_retries,
    )


def run_evaluation(
    data_dir: Path,
    models_config: Path,
    output_dir: Path,
    tasks: list[str] | None = None,
    model_ids: list[str] | None = None,
    mock: bool = False,
    concurrency_override: int | None = None,
) -> dict[str, int]:
    """Run enabled models over selected tasks with resume support."""
    load_dotenv()
    items, errors = validate_dataset(data_dir, tasks=tasks)
    if errors:
        raise ValueError("Dataset validation failed:\n" + "\n".join(errors))

    models, default_concurrency = load_models_config(models_config)
    if model_ids:
        wanted = set(model_ids)
        models = [m for m in models if m.id in wanted]
    if not models:
        raise ValueError("No enabled models matched the selection.")

    concurrency = concurrency_override or default_concurrency
    output_dir.mkdir(parents=True, exist_ok=True)
    stats: dict[str, int] = {}

    for model_cfg in models:
        out_file = output_dir / f"{model_cfg.id}.jsonl"
        existing = load_jsonl(out_file)
        done_ids = {str(r.get("item_id")) for r in existing if not r.get("error")}
        pending = [it for it in items if it.id not in done_ids]

        if not pending:
            print(f"[eval] {model_cfg.id}: all {len(items)} items already completed, skipping.")
            stats[model_cfg.id] = len(done_ids)
            continue

        client = _make_client(model_cfg, mock=mock)
        write_lock = threading.Lock()
        completed_now = 0
        print(f"[eval] {model_cfg.id}: running {len(pending)}/{len(items)} items (concurrency={concurrency})...")

        def _worker(item: TaskItem) -> dict[str, Any]:
            messages = build_candidate_messages(item)
            try:
                res = client.chat(
                    messages=messages,
                    temperature=model_cfg.temperature,
                    max_tokens=model_cfg.max_tokens,
                )
                return {
                    "model_id": model_cfg.id,
                    "display_name": model_cfg.display_name,
                    "item_id": item.id,
                    "task": item.task,
                    "category": item.category,
                    "output": res["content"],
                    "latency_ms": res["latency_ms"],
                    "usage": res.get("usage", {}),
                    "error": None,
                    "timestamp": int(time.time()),
                }
            except Exception as exc:  # noqa: BLE001
                return {
                    "model_id": model_cfg.id,
                    "display_name": model_cfg.display_name,
                    "item_id": item.id,
                    "task": item.task,
                    "category": item.category,
                    "output": "",
                    "latency_ms": 0,
                    "usage": {},
                    "error": str(exc),
                    "timestamp": int(time.time()),
                }

        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            futures = [pool.submit(_worker, item) for item in pending]
            for fut in as_completed(futures):
                record = fut.result()
                with write_lock:
                    append_jsonl(out_file, record)
                    if not record["error"]:
                        completed_now += 1
                    else:
                        print(f"  [warn] {model_cfg.id} / {record['item_id']}: {record['error']}")

        stats[model_cfg.id] = len(done_ids) + completed_now
        print(f"[eval] {model_cfg.id}: finished ({completed_now} new, {stats[model_cfg.id]}/{len(items)} total).")

    return stats
