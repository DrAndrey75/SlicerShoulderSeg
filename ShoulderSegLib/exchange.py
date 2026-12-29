"""Validate masks before MONAI Label push/pull. Dry-run by default."""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any
from urllib import error, parse, request

import nibabel as nib
import numpy as np

from .schemas import allowed_values, load_schema


def validate_pair(
    image_path: Path,
    mask_path: Path,
    schema_id: str = "shoulder_task05_consensus_15",
    allowed: set[int] | None = None,
) -> dict[str, Any]:
    image = nib.load(str(image_path))
    mask = nib.load(str(mask_path))
    data = np.asarray(mask.dataobj)
    problems = []
    if image.shape[:3] != mask.shape[:3]:
        problems.append(f"shape mismatch: image {image.shape[:3]} vs mask {mask.shape[:3]}")
    if not np.allclose(image.affine, mask.affine, atol=1e-4):
        problems.append("affine mismatch between image and mask")
    if not np.isfinite(data).all():
        problems.append("mask contains non-finite values")
    rounded = np.rint(data)
    if not np.equal(data, rounded).all():
        problems.append("mask contains non-integer labels")
    values = set(int(v) for v in np.unique(rounded))
    if allowed is None:
        allowed = allowed_values(load_schema(schema_id))
    extra = sorted(values - allowed)
    if extra:
        problems.append(f"label values outside schema: {extra}")
    if data.min() < 0:
        problems.append("negative label values")
    return {
        "ok": not problems,
        "problems": problems,
        "shape": list(mask.shape[:3]),
        "labels_present": sorted(v for v in values if v),
        "schema_id": schema_id,
        "allowed": sorted(allowed),
    }


def push_mask(
    image_path: Path,
    mask_path: Path,
    datastore: Path,
    case_id: str,
    *,
    apply: bool = False,
    schema_id: str = "shoulder_task05_consensus_15",
    tag: str = "original",
) -> dict[str, Any]:
    """Copy a validated mask into a local MONAI Label datastore layout.

    Without apply=True nothing is written.
    """
    check = validate_pair(image_path, mask_path, schema_id=schema_id)
    result = {"dry_run": not apply, "case_id": case_id, "validation": check, "written": []}
    if not check["ok"]:
        result["status"] = "rejected"
        return result
    dest_dir = Path(datastore) / "labels" / tag
    dest = dest_dir / f"{case_id}.nii.gz"
    result["destination"] = str(dest)
    if not apply:
        result["status"] = "dry_run_ok"
        return result
    dest_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(mask_path, dest)
    result["written"].append(str(dest))
    result["status"] = "written"
    result["expert_verified"] = False
    return result


def pull_mask(
    server_url: str,
    case_id: str,
    dest: Path,
    *,
    token: str = "",
    tag: str = "final",
    image_path: Path | None = None,
    schema_id: str = "shoulder_task05_consensus_15",
    apply: bool = False,
) -> dict[str, Any]:
    """Download a label from a MONAI Label server. Validates after download.

    The download itself is a read. Writing dest requires apply=True.
    """
    url = server_url.rstrip("/") + "/download/label?" + parse.urlencode({"image": case_id, "tag": tag})
    headers = {}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = request.Request(url, headers=headers)
    try:
        with request.urlopen(req, timeout=120) as resp:
            payload = resp.read()
    except error.URLError as exc:
        return {"status": "error", "error": str(exc), "url": url}
    tmp = Path(dest).with_suffix(".download.nii.gz")
    tmp.write_bytes(payload)
    result: dict[str, Any] = {"url": url, "bytes": len(payload), "dry_run": not apply}
    if image_path is not None:
        result["validation"] = validate_pair(image_path, tmp, schema_id=schema_id)
        if not result["validation"]["ok"]:
            tmp.unlink(missing_ok=True)
            result["status"] = "rejected"
            return result
    if not apply:
        tmp.unlink(missing_ok=True)
        result["status"] = "dry_run_ok"
        return result
    Path(dest).parent.mkdir(parents=True, exist_ok=True)
    tmp.replace(dest)
    result["status"] = "written"
    result["path"] = str(dest)
    return result


def server_info(server_url: str, token: str = "") -> dict[str, Any]:
    url = server_url.rstrip("/") + "/info/"
    headers = {"Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = request.Request(url, headers=headers)
    try:
        with request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        return {"status": "error", "error": str(exc), "url": url}
