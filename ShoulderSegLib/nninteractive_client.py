"""Minimal nnInteractive HTTP client. Default inference port is 1527.

The original server start scripts are reference only. API keys stay in user settings.
This client checks that the server answers; interactive prompting stays in the
official nnInteractive Slicer extension or server UI.
"""
from __future__ import annotations

import json
from typing import Any
from urllib import error, request

from .settings import get_settings


def _headers(token: str) -> dict[str, str]:
    headers = {"Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def ping(url: str | None = None, token: str | None = None) -> dict[str, Any]:
    settings = get_settings()
    url = (url or settings.get("nninteractive_url") or "http://127.0.0.1:1527").rstrip("/")
    token = settings.get("nninteractive_token") if token is None else token
    for path in ("/health", "/docs", "/"):
        req = request.Request(url + path, headers=_headers(token or ""))
        try:
            with request.urlopen(req, timeout=5) as resp:
                body = resp.read(500).decode("utf-8", "replace")
                return {"ok": True, "url": url + path, "status": resp.status, "body": body[:300]}
        except error.HTTPError as exc:
            if exc.code < 500:
                return {"ok": True, "url": url + path, "status": exc.code, "body": "server responded"}
        except Exception:
            continue
    return {"ok": False, "url": url, "error": "nnInteractive server did not respond"}


def describe() -> dict[str, Any]:
    settings = get_settings()
    return {
        "url": settings.get("nninteractive_url"),
        "licence": "CC BY-NC-SA 4.0",
        "note": (
            "Start the official nnInteractive server, then use its Slicer client for prompts. "
            "This extension only checks the connection and stores the URL."
        ),
        "ping": ping(),
    }
