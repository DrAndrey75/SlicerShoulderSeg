"""Optional LLM refinement. Off unless the user enables it and supplies a key in settings.

No key is stored in the repository. Enabling this sends image-derived prompts to
an external service chosen by the user.
"""
from __future__ import annotations

from .settings import get_settings, llm_allowed


def status() -> dict:
    settings = get_settings()
    return {
        "enabled": bool(settings.get("llm_enabled")),
        "key_present": bool(settings.get("llm_api_key")),
        "allowed": llm_allowed(settings),
        "warning": (
            "LLM refinement is off by default. If you enable it, slices or derived prompts "
            "leave this computer and go to the API provider you configured. Do not send "
            "identifiable patient images unless your institution allows that transfer."
        ),
    }


def refuse_if_disabled() -> None:
    if not llm_allowed():
        raise RuntimeError("LLM refinement is disabled. Enable it in settings and supply your own API key.")
