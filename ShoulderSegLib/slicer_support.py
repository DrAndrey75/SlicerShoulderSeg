"""Helpers used by scripted modules. Import only from Slicer."""
from __future__ import annotations

import sys
from pathlib import Path


def ensure_lib_on_path() -> Path:
    here = Path(__file__).resolve()
    # Source tree: <root>/ShoulderSegLib/slicer_support.py
    root = here.parents[1]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    # Installed: modules live in qt-scripted-modules, library beside them
    parent = here.parent.parent
    if str(parent) not in sys.path:
        sys.path.insert(0, str(parent))
    return root


def cli_python() -> str:
    ensure_lib_on_path()
    from ShoulderSegLib.settings import python_for_cli

    return python_for_cli()


def orchestrator_path() -> Path:
    ensure_lib_on_path()
    from ShoulderSegLib.paths import orchestrator_script

    return orchestrator_script()
