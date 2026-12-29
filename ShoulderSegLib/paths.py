"""Locate extension resources whether running from the source tree or an installed extension."""
from __future__ import annotations

import os
from pathlib import Path

_HERE = Path(__file__).resolve().parent


def extension_root() -> Path:
    """Repository root, or the installed scripted-modules directory."""
    env = os.environ.get("SHOULDERSEG_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    # Source tree: <root>/ShoulderSegLib
    candidate = _HERE.parent
    if (candidate / "CMakeLists.txt").is_file() or (candidate / "Resources").is_dir():
        return candidate
    # Installed layout: ShoulderSegLib sits next to SlicerShoulderSegResources.
    # Scripted modules may live one directory above the library.
    for base in (_HERE.parent, _HERE.parent.parent):
        installed = base / "SlicerShoulderSegResources"
        if installed.is_dir():
            return base
    return candidate


def lib_dir() -> Path:
    return _HERE


def schema_dir() -> Path:
    return _HERE / "schemas"


def protocol_dir() -> Path:
    root = extension_root()
    for candidate in (
        root / "Resources" / "Protocol",
        root / "SlicerShoulderSegResources" / "Protocol",
        _HERE.parent / "Resources" / "Protocol",
    ):
        if candidate.is_dir():
            return candidate
    return root / "Resources" / "Protocol"


def orchestrator_script() -> Path:
    root = extension_root()
    for candidate in (
        root / "orchestrator" / "shoulder_consensus.py",
        root / "SlicerShoulderSegResources" / "orchestrator" / "shoulder_consensus.py",
    ):
        if candidate.is_file():
            return candidate
    return root / "orchestrator" / "shoulder_consensus.py"


def user_data_dir(create: bool = True) -> Path:
    """User data directory. Default is ~/.slicer_shoulder_seg unless SHOULDERSEG_HOME is set.

    Reading settings does not create the directory. Pass create=True before writing.
    """
    env = os.environ.get("SHOULDERSEG_HOME")
    if env:
        path = Path(env).expanduser()
    else:
        path = Path.home() / ".slicer_shoulder_seg"
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path
