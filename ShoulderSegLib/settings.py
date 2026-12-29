"""Resolve runtime settings from environment variables, a JSON config file, and optional Slicer settings.

Placeholders from the original server tree (${SHOULDER_PIPELINE_ROOT}, ${MONAI_WORKSPACE},
${CONDA_ROOT}, ${SLICER_HOME}) are never used as literals. Every path is a setting.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from .paths import user_data_dir

SETTINGS_PREFIX = "SlicerShoulderSeg/"

ENV_MAP = {
    "python_executable": "SHOULDERSEG_PYTHON",
    "conda_env": "SHOULDERSEG_CONDA_ENV",
    "musclemap_python": "SHOULDERSEG_MUSCLEMAP_PYTHON",
    "weights_dir": "SHOULDERSEG_WEIGHTS",
    "nnunet_results": "SHOULDERSEG_NNUNET_RESULTS",
    "armslab_root": "SHOULDERSEG_ARMSLAB_ROOT",
    "segmentanybone_python": "SHOULDERSEG_SAB_PYTHON",
    "segmentanybone_wrapper": "SHOULDERSEG_SAB_WRAPPER",
    "monai_url": "SHOULDERSEG_MONAI_URL",
    "monai_token": "SHOULDERSEG_MONAI_TOKEN",
    "nninteractive_url": "SHOULDERSEG_NNINTERACTIVE_URL",
    "nninteractive_token": "SHOULDERSEG_NNINTERACTIVE_TOKEN",
    "remote_url": "SHOULDERSEG_REMOTE_URL",
    "remote_token": "SHOULDERSEG_REMOTE_TOKEN",
    "llm_api_key": "SHOULDERSEG_LLM_API_KEY",
    "llm_enabled": "SHOULDERSEG_LLM_ENABLED",
    "llm_base_url": "SHOULDERSEG_LLM_BASE_URL",
    "llm_model": "SHOULDERSEG_LLM_MODEL",
    "llm_max_chars": "SHOULDERSEG_LLM_MAX_CHARS",
    "llm_send_slices": "SHOULDERSEG_LLM_SEND_SLICES",
    "llm_slice_consent": "SHOULDERSEG_LLM_SLICE_CONSENT",
    "gpu": "SHOULDERSEG_GPU",
    "use_slicer_python": "SHOULDERSEG_USE_SLICER_PYTHON",
    "protected_root": "SHOULDERSEG_PROTECTED_ROOT",
}

DEFAULTS: dict[str, Any] = {
    "python_executable": "",
    "conda_env": "",
    "musclemap_python": "",
    "weights_dir": "",
    "nnunet_results": "",
    "armslab_root": "",
    "segmentanybone_python": "",
    "segmentanybone_wrapper": "",
    "monai_url": "http://127.0.0.1:8000",
    "monai_token": "",
    "nninteractive_url": "http://127.0.0.1:1527",
    "nninteractive_token": "",
    "remote_url": "",
    "remote_token": "",
    "llm_api_key": "",
    "llm_enabled": False,
    "llm_base_url": "http://127.0.0.1:11434/v1",
    "llm_model": "qwen2.5:7b",
    "llm_max_chars": 24000,
    "llm_send_slices": False,
    "llm_slice_consent": False,
    "gpu": 0,
    "use_slicer_python": False,
    "protected_root": "",
    "accepted_licences": {},
}


def config_path() -> Path:
    env = os.environ.get("SHOULDERSEG_CONFIG")
    if env:
        return Path(env).expanduser()
    return user_data_dir(create=False) / "config.json"


def _coerce(key: str, value: Any) -> Any:
    if key == "gpu":
        try:
            return int(value)
        except (TypeError, ValueError):
            return 0
    if key in ("llm_enabled", "use_slicer_python", "llm_send_slices", "llm_slice_consent"):
        if isinstance(value, bool):
            return value
        return str(value).strip().lower() in ("1", "true", "yes", "on")
    if key == "llm_max_chars":
        try:
            return max(2000, int(value))
        except (TypeError, ValueError):
            return 24000
    if key == "accepted_licences":
        return value if isinstance(value, dict) else {}
    return "" if value is None else value


def load_file_config() -> dict[str, Any]:
    path = config_path()
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def save_file_config(data: dict[str, Any]) -> Path:
    path = config_path()
    user_data_dir(create=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass
    return path


def _slicer_settings() -> dict[str, Any]:
    try:
        import qt  # type: ignore
    except ImportError:
        return {}
    settings = qt.QSettings()
    out: dict[str, Any] = {}
    for key in DEFAULTS:
        qkey = SETTINGS_PREFIX + key
        if settings.contains(qkey):
            out[key] = settings.value(qkey)
    return out


def get_settings(overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Precedence: explicit overrides > environment > Slicer settings > config file > defaults."""
    merged = dict(DEFAULTS)
    merged.update({k: _coerce(k, v) for k, v in load_file_config().items() if k in DEFAULTS or k == "accepted_licences"})
    merged.update({k: _coerce(k, v) for k, v in _slicer_settings().items()})
    for key, env_name in ENV_MAP.items():
        if env_name in os.environ and os.environ[env_name] != "":
            merged[key] = _coerce(key, os.environ[env_name])
    if overrides:
        merged.update({k: _coerce(k, v) for k, v in overrides.items()})
    if not merged.get("weights_dir"):
        merged["weights_dir"] = str(user_data_dir(create=False) / "weights")
    if not merged.get("python_executable"):
        merged["python_executable"] = _default_python(merged)
    return merged


def _default_python(settings: dict[str, Any]) -> str:
    if settings.get("use_slicer_python"):
        try:
            import slicer  # type: ignore

            return str(Path(slicer.app.slicerHome) / "bin" / "PythonSlicer")
        except Exception:
            pass
    conda = settings.get("conda_env") or ""
    if conda:
        candidate = Path(conda).expanduser()
        if candidate.is_dir():
            py = candidate / "bin" / "python"
            if py.exists():
                return str(py)
            pyw = candidate / "python.exe"
            if pyw.exists():
                return str(pyw)
        if candidate.exists():
            return str(candidate)
    return ""


def python_for_cli(settings: dict[str, Any] | None = None) -> str:
    settings = settings or get_settings()
    exe = settings.get("python_executable") or ""
    if exe and Path(exe).exists():
        return exe
    import sys

    return sys.executable


def llm_is_local(settings: dict[str, Any] | None = None) -> bool:
    from urllib.parse import urlparse

    settings = settings or get_settings()
    host = (urlparse(str(settings.get("llm_base_url") or "")).hostname or "").lower()
    return host in {"localhost", "127.0.0.1", "::1"}


def llm_allowed(settings: dict[str, Any] | None = None) -> bool:
    """Enabled, and either a key is present or the provider URL is local."""
    settings = settings or get_settings()
    if not settings.get("llm_enabled"):
        return False
    if settings.get("llm_api_key"):
        return True
    return llm_is_local(settings)
