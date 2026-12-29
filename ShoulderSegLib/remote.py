"""Remote consensus client for PCs with a small GPU.

The companion server accepts a NIfTI upload and returns the consensus mask.
Transport is HTTP to a MONAI Label companion endpoint or the small server in monailabel/.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from urllib import error, request

from .settings import get_settings


def submit_series(image_path: Path, dest_mask: Path, settings: dict[str, Any] | None = None) -> dict[str, Any]:
    settings = settings or get_settings()
    base = (settings.get("remote_url") or settings.get("monai_url") or "").rstrip("/")
    if not base:
        return {"status": "error", "error": "remote_url / monai_url is not set"}
    url = base + "/shoulderseg/consensus"
    data = Path(image_path).read_bytes()
    headers = {"Content-Type": "application/octet-stream", "X-Case-Name": Path(image_path).name}
    token = settings.get("remote_token") or settings.get("monai_token") or ""
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = request.Request(url, data=data, headers=headers, method="POST")
    try:
        with request.urlopen(req, timeout=3600) as resp:
            payload = resp.read()
            content_type = resp.headers.get("Content-Type", "")
    except error.URLError as exc:
        return {"status": "error", "error": str(exc), "url": url}
    if "json" in content_type:
        return {"status": "error", "error": payload.decode("utf-8", "replace"), "url": url}
    dest_mask = Path(dest_mask)
    dest_mask.parent.mkdir(parents=True, exist_ok=True)
    dest_mask.write_bytes(payload)
    return {"status": "ok", "path": str(dest_mask), "bytes": len(payload), "expert_verified": False}


def remote_info(settings: dict[str, Any] | None = None) -> dict[str, Any]:
    settings = settings or get_settings()
    base = (settings.get("remote_url") or settings.get("monai_url") or "").rstrip("/")
    if not base:
        return {"status": "error", "error": "remote URL is not set"}
    url = base + "/shoulderseg/info"
    try:
        with request.urlopen(url, timeout=15) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        return {"status": "error", "error": str(exc), "url": url}
