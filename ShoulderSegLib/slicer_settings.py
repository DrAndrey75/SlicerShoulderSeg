"""Edit Slicer Additional module paths in a settings INI file.

Slicer 5 stores these paths in the revision settings file, for example
Slicer-34621.ini, under [Modules] AdditionalPaths. The editor is usable
without Slicer so the installer can be tested on a temporary file.
"""
from __future__ import annotations

import shutil
from datetime import datetime
from pathlib import Path

MODULE_DIRS = (
    "Consensus",
    "ShoulderProtocol",
    "ShoulderRefine",
    "MONAILabelExchange",
    "ModelInstaller",
)


def module_paths(extension_root: Path) -> list[str]:
    root = Path(extension_root).resolve()
    return [str((root / name).resolve()) for name in MODULE_DIRS]


def _split_paths(raw: str) -> list[str]:
    text = raw.strip()
    if not text or text == "@Invalid()":
        return []
    if text.startswith('"') and text.endswith('"'):
        text = text[1:-1]
    parts = []
    for item in text.split(","):
        item = item.strip().strip('"')
        if item:
            parts.append(item)
    return parts


def missing_module_paths(settings_file: Path, extension_root: Path) -> list[str]:
    """Return extension module paths that are absent from the settings file."""
    found = {str(Path(item).resolve()) for item in read_additional_paths(settings_file)}
    return [item for item in module_paths(extension_root) if item not in found]


def read_additional_paths(settings_file: Path) -> list[str]:
    path = Path(settings_file)
    if not path.is_file():
        return []
    section = None
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            section = stripped[1:-1]
            continue
        if section == "Modules" and stripped.startswith("AdditionalPaths="):
            return _split_paths(stripped.split("=", 1)[1])
    return []


def _is_shoulderseg_path(path_text: str) -> bool:
    path = Path(path_text)
    if path.name in MODULE_DIRS and (path.parent / "ShoulderSegLib").is_dir():
        return True
    return "SlicerShoulderSeg" in path.parts or path.name == "SlicerShoulderSeg"


def plan_paths(existing: list[str], extension_root: Path) -> tuple[list[str], list[str], list[str]]:
    """Return (new list, added, removed). Older SlicerShoulderSeg module paths are dropped."""
    wanted = module_paths(extension_root)
    kept = []
    removed = []
    for item in existing:
        if _is_shoulderseg_path(item) and str(Path(item).resolve()) not in wanted:
            removed.append(item)
            continue
        if item not in kept:
            kept.append(item)
    added = []
    for item in wanted:
        if item not in kept:
            kept.append(item)
            added.append(item)
    return kept, added, removed


def backup_settings(settings_file: Path) -> Path | None:
    path = Path(settings_file)
    if not path.is_file():
        return None
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    backup = path.with_name(path.name + f".bak-shoulderseg-{stamp}")
    shutil.copy2(path, backup)
    return backup


def write_additional_paths(settings_file: Path, paths: list[str]) -> None:
    path = Path(settings_file)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = path.read_text(encoding="utf-8").splitlines() if path.is_file() else []
    value = ", ".join(paths) if paths else "@Invalid()"
    out = []
    section = None
    seen_section = False
    written = False
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            if section == "Modules" and not written:
                out.append(f"AdditionalPaths={value}")
                written = True
            section = stripped[1:-1]
            if section == "Modules":
                seen_section = True
            out.append(line)
            continue
        if section == "Modules" and stripped.startswith("AdditionalPaths="):
            if not written:
                out.append(f"AdditionalPaths={value}")
                written = True
            continue
        out.append(line)
    if not seen_section:
        if out and out[-1] != "":
            out.append("")
        out.append("[Modules]")
        out.append(f"AdditionalPaths={value}")
    elif not written:
        out.append(f"AdditionalPaths={value}")
    path.write_text("\n".join(out) + "\n", encoding="utf-8")


def install_paths(settings_file: Path, extension_root: Path) -> dict:
    existing = read_additional_paths(settings_file)
    planned, added, removed = plan_paths(existing, extension_root)
    backup = backup_settings(settings_file)
    write_additional_paths(settings_file, planned)
    return {
        "settings_file": str(settings_file),
        "backup": None if backup is None else str(backup),
        "added": added,
        "removed": removed,
        "paths": planned,
    }


def uninstall_paths(settings_file: Path, extension_root: Path | None = None) -> dict:
    existing = read_additional_paths(settings_file)
    wanted = set(module_paths(extension_root)) if extension_root is not None else set()
    kept = []
    removed = []
    for item in existing:
        if item in wanted or _is_shoulderseg_path(item):
            removed.append(item)
            continue
        kept.append(item)
    backup = backup_settings(settings_file)
    write_additional_paths(settings_file, kept)
    return {
        "settings_file": str(settings_file),
        "backup": None if backup is None else str(backup),
        "removed": removed,
        "paths": kept,
    }
