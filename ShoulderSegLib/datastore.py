"""Refuse paths that are, or sit inside, a MONAI Label datastore."""
from __future__ import annotations

from pathlib import Path


def _is_datastore_root(path: Path) -> bool:
    labels = path / "labels"
    if (labels / "original").is_dir() or (labels / "final").is_dir():
        return True
    if (path / "original").is_dir() and path.name == "labels":
        return True
    return False


def datastore_conflict(path: Path) -> str | None:
    """Return a reason if writing here would touch a MONAI Label datastore."""
    path = Path(path).expanduser().resolve()
    if path.name in {"original", "final"} and path.parent.name == "labels":
        return f"{path} is a MONAI Label labels folder"
    for candidate in (path, *path.parents):
        if _is_datastore_root(candidate):
            return f"{path} is inside a MONAI Label datastore ({candidate})"
    return None
