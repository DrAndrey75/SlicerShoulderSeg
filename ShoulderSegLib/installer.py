"""Record licence acceptance and download model weights from official sources.

Downloads run only after the caller records explicit acceptance for that model.
This module does not bundle weights.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib import request

from .models import MODELS
from .paths import user_data_dir
from .settings import get_settings, load_file_config, save_file_config


def acceptance_path() -> Path:
    return user_data_dir() / "licence_acceptance.json"


def load_acceptance() -> dict[str, Any]:
    path = acceptance_path()
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def record_acceptance(model_key: str, accepted: bool, user_note: str = "") -> dict[str, Any]:
    if model_key not in MODELS:
        raise KeyError(model_key)
    data = load_acceptance()
    data[model_key] = {
        "accepted": bool(accepted),
        "licence": MODELS[model_key]["licence"],
        "recorded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "note": user_note,
    }
    path = acceptance_path()
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    cfg = load_file_config()
    cfg["accepted_licences"] = {k: v.get("accepted", False) for k, v in data.items()}
    save_file_config(cfg)
    return data[model_key]


def is_accepted(model_key: str) -> bool:
    return bool(load_acceptance().get(model_key, {}).get("accepted"))


def weights_root(settings: dict[str, Any] | None = None) -> Path:
    settings = settings or get_settings()
    path = Path(settings["weights_dir"]).expanduser()
    path.mkdir(parents=True, exist_ok=True)
    return path


def status(settings: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    settings = settings or get_settings()
    root = weights_root(settings)
    rows = []
    for key, meta in MODELS.items():
        marker = root / key / "INSTALLED"
        rows.append(
            {
                "key": key,
                "title": meta["title"],
                "licence": meta["licence"],
                "accepted": is_accepted(key),
                "installed": marker.is_file(),
                "path": str(root / key),
                "noncommercial": meta["noncommercial"],
            }
        )
    return rows


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = request.Request(url, headers={"User-Agent": "SlicerShoulderSeg"})
    with request.urlopen(req, timeout=600) as resp, dest.open("wb") as out:
        shutil.copyfileobj(resp, out)


def install_model(model_key: str, settings: dict[str, Any] | None = None) -> dict[str, Any]:
    """Download weights when a direct official URL is known.

    Google Drive and licence-gated TotalSegmentator tasks cannot be fetched
    unattended; those return instructions instead of a silent download.
    """
    if model_key not in MODELS:
        raise KeyError(model_key)
    if not is_accepted(model_key):
        return {"status": "licence_required", "model": model_key, "licence": MODELS[model_key]["licence"]}
    settings = settings or get_settings()
    dest = weights_root(settings) / model_key
    dest.mkdir(parents=True, exist_ok=True)
    meta = MODELS[model_key]

    if model_key == "armslab":
        archive = dest / "model3.zip"
        _download(meta["download"], archive)
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(dest)
        (dest / "INSTALLED").write_text("model3\n", encoding="utf-8")
        return {"status": "installed", "model": model_key, "path": str(dest)}

    if model_key == "totalseg_bones":
        python = settings.get("python_executable") or "python"
        cmd = [python, "-c", "from totalsegmentator.libs import download_pretrained_weights; download_pretrained_weights(850); download_pretrained_weights(851)"]
        # Prefer the official CLI when present.
        cli = shutil.which("totalseg_download_weights")
        if cli:
            subprocess.run([cli, "-t", "total_mr"], check=True)
        else:
            subprocess.run(cmd, check=False)
        (dest / "INSTALLED").write_text("total_mr requested\n", encoding="utf-8")
        return {"status": "requested", "model": model_key, "note": "TotalSegmentator stores weights in its own cache"}

    if model_key == "totalseg_muscles":
        return {
            "status": "manual",
            "model": model_key,
            "note": (
                "Task 857 requires a TotalSegmentator licence. Accept the licence, run "
                "totalseg_set_license with your licence number, then totalseg_download_weights -t thigh_shoulder_muscles_mr."
            ),
            "licence_url": meta["licence_url"],
        }

    if model_key in ("mrannotator", "segmentanybone"):
        return {
            "status": "manual",
            "model": model_key,
            "note": f"Download from the official source after accepting {meta['licence']}: {meta['download']}",
            "download": meta["download"],
        }

    if model_key == "musclemap":
        return {
            "status": "manual",
            "model": model_key,
            "note": "Install MuscleMap in its environment. mm_segment downloads v1.4 weights from Zenodo on first use.",
            "download": meta["download"],
        }

    if model_key == "nninteractive":
        return {
            "status": "manual",
            "model": model_key,
            "note": "nnInteractive downloads CC BY-NC-SA weights from Hugging Face when the server starts.",
            "download": meta["download"],
        }

    return {"status": "unknown", "model": model_key}


def install_python_packages(packages: list[str], settings: dict[str, Any] | None = None) -> dict[str, Any]:
    """Install packages into the configured external Python. Does not touch Slicer Python unless asked."""
    settings = settings or get_settings()
    python = settings.get("python_executable")
    if not python:
        return {"status": "error", "error": "python_executable is not set"}
    cmd = [python, "-m", "pip", "install", *packages]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    return {"status": "ok" if proc.returncode == 0 else "error", "returncode": proc.returncode, "stdout": proc.stdout[-2000:], "stderr": proc.stderr[-2000:]}
