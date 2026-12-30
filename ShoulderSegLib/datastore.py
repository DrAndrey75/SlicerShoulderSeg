"""Refuse paths that touch a MONAI Label datastore or dataset root.

The check resolves symlinks and runs before any output directory or temp file
is created. A dataset root is a folder that contains datastore*.json, images/,
labels/, or a .lock / datastore marker. Paths inside that root, and ancestors
of that root, are refused. A folder named datasets is refused when it contains
such a root.
"""
from __future__ import annotations

import fnmatch
import os
from pathlib import Path


def _resolve(path: Path) -> Path:
    return Path(path).expanduser().resolve()


def _is_datastore_json(name: str) -> bool:
    return fnmatch.fnmatch(name, "datastore*.json")


def _child_names(path: Path) -> tuple[set[str], set[str]]:
    files: set[str] = set()
    dirs: set[str] = set()
    if not path.is_dir():
        return files, dirs
    try:
        for child in path.iterdir():
            if child.is_dir():
                dirs.add(child.name)
            else:
                files.add(child.name)
    except OSError:
        return files, dirs
    return files, dirs


def datastore_root_reason(path: Path) -> str | None:
    """Return a reason if this existing folder is itself a datastore or dataset root."""
    path = _resolve(path)
    if path.is_file() and (_is_datastore_json(path.name) or path.name in {".lock", "datastore"}):
        return f"{path} is a MONAI Label datastore marker"
    if not path.is_dir():
        return None
    files, dirs = _child_names(path)
    if any(_is_datastore_json(name) for name in files):
        return f"{path} contains a datastore*.json file"
    # A lone .lock file is also used by ordinary tools, including pytest.
    # Treat .lock as a datastore marker only when it is a directory, or when
    # the same folder also contains a datastore name.
    if "datastore" in files or "datastore" in dirs:
        return f"{path} contains a datastore marker"
    if ".lock" in dirs:
        return f"{path} contains a .lock marker directory"
    if "images" in dirs or "labels" in dirs:
        return f"{path} contains images/ or labels/"
    if path.name in {"original", "final"} and path.parent.name == "labels":
        return f"{path} is a MONAI Label labels folder"
    if path.name == "imagesTr" and "labels" in dirs:
        return f"{path} is an imagesTr folder with labels"
    if path.name == "datasets" and _datasets_contains_root(path):
        return f"{path} is a datasets folder that contains a MONAI Label dataset"
    return None


def _datasets_contains_root(path: Path) -> bool:
    try:
        children = list(path.iterdir())
    except OSError:
        return False
    for child in children:
        if not child.is_dir():
            if _is_datastore_json(child.name):
                return True
            continue
        if datastore_root_reason(child):
            return True
        files, dirs = _child_names(child)
        if "images" in dirs or "labels" in dirs or any(_is_datastore_json(name) for name in files):
            return True
    return False


def _find_root_below(root: Path) -> str | None:
    if not root.exists():
        return None
    direct = datastore_root_reason(root)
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
        reason = datastore_root_reason(resolved)
        if reason and resolved != _resolve(root):
            return reason
        for name in filenames:
            if _is_datastore_json(name) or name == "datastore":
                return f"{resolved / name} is a MONAI Label datastore marker"
        kept = []
        for name in list(dirnames):
            child = current / name
            if child.is_symlink():
                try:
                    target = child.resolve()
                except OSError:
                    continue
                nested = _find_root_below(target) if target.exists() else None
                if nested:
                    return nested
                continue
            kept.append(name)
        dirnames[:] = kept
    return None


def _default_protected_roots() -> list[Path]:
    try:
        from .settings import get_settings

        settings = get_settings()
    except Exception:
        settings = None
    return protected_roots_from_settings(settings)


def datastore_conflict(
    path: Path,
    protected_roots: list[Path] | tuple[Path, ...] | None = None,
    search_descendants: bool = True,
) -> str | None:
    """Return a reason if writing here would touch a datastore, dataset root, or protected root."""
    path = _resolve(path)
    if protected_roots is None:
        protected_roots = _default_protected_roots()
    for root in protected_roots or ():
        protected = _resolve(Path(root))
        if path == protected or protected in path.parents or path in protected.parents:
            return f"{path} overlaps the protected root {protected}"

    reason = datastore_root_reason(path)
    if reason:
        return reason
    for parent in path.parents:
        reason = datastore_root_reason(parent)
        if reason:
            return f"{path} is inside a MONAI Label datastore or dataset root ({reason})"
    if search_descendants:
        reason = _find_root_below(path)
        if reason:
            return f"{path} contains a MONAI Label datastore or dataset root ({reason})"
    return None


def refuse_write(
    path: Path,
    protected_roots: list[Path] | tuple[Path, ...] | None = None,
    search_descendants: bool = True,
) -> None:
    reason = datastore_conflict(path, protected_roots, search_descendants=search_descendants)
    if reason:
        raise RuntimeError(f"refusing to write a MONAI Label datastore: {reason}")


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
