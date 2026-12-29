"""Refuse paths that are, contain, or sit inside a MONAI Label datastore."""
from __future__ import annotations

import fnmatch
import os
from pathlib import Path


def _resolve(path: Path) -> Path:
    return Path(path).expanduser().resolve()


def _is_datastore_json(name: str) -> bool:
    return fnmatch.fnmatch(name, "datastore*.json")


def _direct_marker(path: Path) -> str | None:
    """Return a reason if this folder is itself a datastore root or labels folder."""
    if not path.is_dir():
        if path.is_file() and _is_datastore_json(path.name):
            return f"{path} is a MONAI Label datastore file"
        return None
    if path.name in {"original", "final"} and path.parent.name == "labels":
        return f"{path} is a MONAI Label labels folder"
    labels = path / "labels"
    if (labels / "original").is_dir() or (labels / "final").is_dir():
        return f"{path} contains labels/original or labels/final"
    if path.name == "imagesTr" and labels.is_dir():
        return f"{path} is an imagesTr folder with labels"
    if (path / "imagesTr" / "labels").is_dir():
        return f"{path} contains imagesTr/labels"
    try:
        for child in path.iterdir():
            if child.is_file() and _is_datastore_json(child.name):
                return f"{path} contains {child.name}"
    except OSError:
        return None
    return None


def _walk_marker(root: Path) -> str | None:
    """Find a datastore marker in root or anywhere below it. Symlinks are resolved."""
    if not root.exists():
        return None
    direct = _direct_marker(root)
    if direct:
        return direct
    if not root.is_dir():
        return None
    seen: set[Path] = set()
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        current = Path(dirpath)
        try:
            resolved = current.resolve()
        except OSError:
            continue
        if resolved in seen:
            dirnames[:] = []
            continue
        seen.add(resolved)
        marker = _direct_marker(resolved)
        if marker and resolved != root:
            return marker
        for name in filenames:
            if _is_datastore_json(name):
                return f"{resolved / name} is a MONAI Label datastore file"
        # Follow directory symlinks one hop so a link to a datastore is not missed.
        kept = []
        for name in list(dirnames):
            child = current / name
            if child.is_symlink():
                try:
                    target = child.resolve()
                except OSError:
                    continue
                marker = _walk_marker(target) if target.exists() else None
                if marker:
                    return marker
                continue
            kept.append(name)
        dirnames[:] = kept
    return None


def datastore_conflict(path: Path, protected_roots: list[Path] | tuple[Path, ...] | None = None) -> str | None:
    """Return a reason if writing here would touch a MONAI Label datastore or a protected root."""
    path = _resolve(path)
    for root in protected_roots or ():
        protected = _resolve(Path(root))
        if path == protected or protected in path.parents:
            return f"{path} is inside the protected root {protected}"
    marker = _direct_marker(path)
    if marker:
        return marker
    for parent in path.parents:
        marker = _direct_marker(parent)
        if marker:
            return f"{path} is inside a MONAI Label datastore ({marker})"
    marker = _walk_marker(path)
    if marker:
        return f"{path} contains a MONAI Label datastore ({marker})"
    return None


def protected_roots_from_settings(settings: dict | None = None, extra: list[str] | None = None) -> list[Path]:
    roots: list[Path] = []
    raw = []
    if extra:
        raw.extend(extra)
    env = os.environ.get("SHOULDERSEG_PROTECTED_ROOT", "")
    if env:
        raw.extend(part for part in env.split(os.pathsep) if part)
    if settings:
        value = settings.get("protected_root") or ""
        if isinstance(value, (list, tuple)):
            raw.extend(str(item) for item in value if item)
        elif value:
            raw.extend(part for part in str(value).split(os.pathsep) if part)
    for item in raw:
        path = Path(item).expanduser()
        if path not in roots:
            roots.append(path)
    return roots
