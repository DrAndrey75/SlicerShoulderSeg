"""Label schema helpers for the Task05 consensus companion.

Paths come from MONAILABEL_ROOT or from this folder. No server-specific
directory is hard-coded.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

DEFAULT_SCHEMA = "shoulder_task05_consensus_15"


def schema_root() -> Path:
    env = os.environ.get("MONAILABEL_ROOT")
    if env:
        candidate = Path(env).expanduser() / "configs" / "label_schemas"
        if candidate.is_dir():
            return candidate
    return Path(__file__).resolve().parents[1] / "configs" / "label_schemas"


def load_schema(schema_id: str | None = None) -> dict[str, Any]:
    schema_id = schema_id or os.environ.get("MONAILABEL_LABEL_SCHEMA", DEFAULT_SCHEMA)
    path = schema_root() / f"{schema_id}.json"
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def label_map(schema_id: str | None = None) -> dict[str, int]:
    schema = load_schema(schema_id)
    return {str(name): int(value) for name, value in schema["labels"].items()}


def labels_for_monai(schema_id: str | None = None) -> dict[str, int]:
    """MONAI Label expects name -> value, usually without background."""
    return {name: value for name, value in label_map(schema_id).items() if name != "background" and value > 0}
