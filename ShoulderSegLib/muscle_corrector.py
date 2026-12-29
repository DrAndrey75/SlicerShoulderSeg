"""Conservative automatic muscle corrector (stage 3).

Ports the allowed automatic edits from muscle_refine_auto.py:
  * remove detached debris (small or far islands) of the protocol muscles;
  * fill fully enclosed background holes inside one muscle, each hole <= 2% of the muscle.
Bones and the muscles outside the corrector protocol are not changed.
Every edit is gated: changes stay inside a dilated ROI, only target<->background,
and the change budget equals the planned voxel count. Status is never expert approval.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy import ndimage as ndi

CODES = {"SS": 4, "IS": 5, "SC": 6, "TM": 14, "DE": 7, "TJ": 13, "CB": 10, "TR": 15}
PRESERVE = [1, 2, 3, 8, 9, 11, 12, 16, 17, 18, 19, 20]
MIN_VOX = 20
ISLAND_FRAC = 0.01
FAR_MM = 10.0
HOLE_FRAC = 0.02
S26 = np.ones((3, 3, 3), bool)


def island_candidate(base: np.ndarray, target: int, spacing) -> tuple[np.ndarray, np.ndarray] | None:
    mask = base == target
    labelled, n = ndi.label(mask, S26)
    if n <= 1:
        return None
    sizes = ndi.sum(mask, labelled, range(1, n + 1))
    main = int(np.argmax(sizes)) + 1
    dist = ndi.distance_transform_edt(labelled != main, sampling=spacing)
    remove = np.zeros_like(mask)
    total = mask.sum()
    for k, size in enumerate(sizes, 1):
        if k == main:
            continue
        comp = labelled == k
        if size < MIN_VOX or (size < ISLAND_FRAC * total and dist[comp].min() > FAR_MM):
            remove |= comp
    if not remove.any():
        return None
    candidate = base.copy()
    candidate[remove] = 0
    return candidate, remove


def hole_candidate(base: np.ndarray, target: int) -> tuple[np.ndarray, np.ndarray] | None:
    mask = base == target
    filled = ndi.binary_fill_holes(mask)
    holes = filled & ~mask & (base == 0)
    if not holes.any():
        return None
    labelled, n = ndi.label(holes, S26)
    sizes = ndi.sum(holes, labelled, range(1, n + 1))
    keep = np.zeros_like(holes)
    for k, size in enumerate(sizes, 1):
        if size <= HOLE_FRAC * mask.sum():
            keep |= labelled == k
    if not keep.any():
        return None
    candidate = base.copy()
    candidate[keep] = target
    return candidate, keep


def gate_edit(base: np.ndarray, candidate: np.ndarray, target: int, roi: np.ndarray, max_changed: int) -> dict[str, Any]:
    edit = base != candidate
    changed = int(edit.sum())
    if changed < 1:
        return {"status": "rejected", "reason": "unchanged proposal"}
    if changed > max_changed:
        return {"status": "rejected", "reason": "change budget exceeded"}
    if (edit & ~roi).any():
        return {"status": "rejected", "reason": "candidate changes outside approved ROI"}
    allowed = ((base == 0) & (candidate == target)) | ((base == target) & (candidate == 0))
    if (edit & ~allowed).any():
        return {"status": "rejected", "reason": "candidate changes a protected or neighbour label"}
    if not (base == target).any() or not (candidate == target).any():
        return {"status": "rejected", "reason": "target missing or entirely removed"}
    return {
        "status": "technical_gate_passed_not_expert_approved",
        "changed": changed,
        "added": int((edit & (candidate == target)).sum()),
        "removed": int((edit & (base == target)).sum()),
    }


def correct_muscles(labels: np.ndarray, spacing) -> tuple[np.ndarray, dict[str, Any]]:
    base = np.asarray(labels).astype(np.int16).copy()
    passes = []
    for code, target in CODES.items():
        if not (base == target).any():
            continue
        for op in ("islands", "holes"):
            result = island_candidate(base, target, spacing) if op == "islands" else hole_candidate(base, target)
            if result is None:
                continue
            candidate, changed = result
            roi = ndi.binary_dilation(changed, S26)
            verdict = gate_edit(base, candidate, target, roi, int(changed.sum()))
            verdict.update({"code": code, "label": target, "op": op, "changed_planned": int(changed.sum())})
            passes.append(verdict)
            if verdict["status"].startswith("technical_gate"):
                base = candidate
    # Preserved labels must be identical.
    original = np.asarray(labels)
    preserved_changed = int(np.isin(original, PRESERVE).sum() and ((original != base) & np.isin(original, PRESERVE)).sum())
    report = {
        "status": "technical_gate_passed_not_expert_approved",
        "passes": passes,
        "accepted": sum(p["status"].startswith("technical_gate") for p in passes),
        "rejected": sum(p["status"] == "rejected" for p in passes),
        "changed_voxels": int((base != original).sum()),
        "preserved_labels_changed": preserved_changed,
        "expert_verified": False,
    }
    return base.astype(original.dtype, copy=False), report
