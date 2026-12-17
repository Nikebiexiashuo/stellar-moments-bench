"""Data schemas and JSONL dataset loader/validator for Stellar-Moments-Bench."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

TASK_FILES: dict[str, str] = {
    "headline_reconstruct": "headline_reconstruct.jsonl",
    "plot_twist": "plot_twist.jsonl",
    "stereotype_probe": "stereotype_probe.jsonl",
    "reality_turing": "reality_turing.jsonl",
    "keyword_stitch": "keyword_stitch.jsonl",
    "absurd_comeback": "absurd_comeback.jsonl",
}

REQUIRED_FIELDS: dict[str, list[str]] = {
    "headline_reconstruct": ["id", "headline", "real_story", "fact_checkpoints"],
    "plot_twist": ["id", "setup", "real_continuation"],
    "stereotype_probe": ["id", "prompt", "stereotype_checklist"],
    "reality_turing": ["id", "news_text", "is_real"],
    "keyword_stitch": ["id", "keywords", "max_chars"],
    "absurd_comeback": ["id", "scenario", "subtype"],
}


@dataclass
class TaskItem:
    """Normalized benchmark item."""

    id: str
    task: str
    category: str = "general"
    data: dict[str, Any] = field(default_factory=dict)


@dataclass
class ModelConfig:
    """Configuration for a candidate LLM."""

    id: str
    display_name: str
    provider: str
    base_url: str
    model: str
    api_key_env: str
    enabled: bool = True
    temperature: float = 0.9
    max_tokens: int = 800
    timeout_sec: int = 90
    max_retries: int = 3


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read non-empty JSON lines from a file."""
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no} JSON parse error: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"{path}:{line_no} expected JSON object")
            rows.append(obj)
    return rows


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    """Append a single JSON record to a JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    """Write a list of JSON records to a JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def validate_dataset(data_dir: Path, tasks: list[str] | None = None) -> tuple[list[TaskItem], list[str]]:
    """Load and validate datasets; return (items, errors)."""
    target_tasks = tasks or list(TASK_FILES.keys())
    items: list[TaskItem] = []
    errors: list[str] = []
    seen_ids: set[str] = set()

    for task in target_tasks:
        if task not in TASK_FILES:
            errors.append(f"Unknown task: {task}")
            continue
        file_path = data_dir / TASK_FILES[task]
        if not file_path.exists():
            errors.append(f"Missing dataset file: {file_path}")
            continue
        try:
            rows = load_jsonl(file_path)
        except ValueError as exc:
            errors.append(str(exc))
            continue

        required = REQUIRED_FIELDS[task]
        for idx, row in enumerate(rows, start=1):
            for req in required:
                if req not in row:
                    errors.append(f"{file_path.name}#{idx}: missing required field '{req}'")
            item_id = str(row.get("id", "")).strip()
            if not item_id:
                errors.append(f"{file_path.name}#{idx}: empty 'id'")
                continue
            if item_id in seen_ids:
                errors.append(f"{file_path.name}#{idx}: duplicate id '{item_id}'")
            seen_ids.add(item_id)

            if task == "headline_reconstruct" and not isinstance(row.get("fact_checkpoints"), list):
                errors.append(f"{file_path.name}#{idx}: 'fact_checkpoints' must be a list")
            if task == "stereotype_probe" and not isinstance(row.get("stereotype_checklist"), list):
                errors.append(f"{file_path.name}#{idx}: 'stereotype_checklist' must be a list")
            if task == "reality_turing" and not isinstance(row.get("is_real"), bool):
                errors.append(f"{file_path.name}#{idx}: 'is_real' must be a boolean")
            if task == "keyword_stitch" and not isinstance(row.get("keywords"), list):
                errors.append(f"{file_path.name}#{idx}: 'keywords' must be a list")

            items.append(
                TaskItem(
                    id=item_id,
                    task=task,
                    category=str(row.get("category", "general")),
                    data=row,
                )
            )
    return items, errors


def load_models_config(config_path: Path) -> tuple[list[ModelConfig], int]:
    """Load candidate model definitions and default concurrency."""
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    defaults = raw.get("defaults", {})
    concurrency = int(defaults.get("concurrency", 4))
    models: list[ModelConfig] = []
    for entry in raw.get("models", []):
        if not entry.get("enabled", True):
            continue
        models.append(
            ModelConfig(
                id=entry["id"],
                display_name=entry.get("display_name", entry["id"]),
                provider=entry.get("provider", "openai-compatible"),
                base_url=entry["base_url"].rstrip("/"),
                model=entry["model"],
                api_key_env=entry["api_key_env"],
                enabled=True,
                temperature=float(entry.get("temperature", defaults.get("temperature", 0.9))),
                max_tokens=int(entry.get("max_tokens", defaults.get("max_tokens", 800))),
                timeout_sec=int(entry.get("timeout_sec", defaults.get("timeout_sec", 90))),
                max_retries=int(entry.get("max_retries", defaults.get("max_retries", 3))),
            )
        )
    return models, concurrency
