"""Stage-3 deterministic bone healing for Task05 consensus masks (labels 1-3).

Port of heal_bones_stage3.py. Muscles 4-15 are left unchanged except where a
filled bone hole would otherwise overwrite them: holes are filled only into
background, and a 1-voxel guard stops a bone from growing into another bone.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy import ndimage as ndi

BONES = {1: "humerus", 2: "scapula", 3: "clavicle"}
S26 = np.ones((3, 3, 3), bool)
MAX_ADD_FRAC = 0.15


def ball(spacing, radius_mm):
    rad = [max(1, int(round(radius_mm / s))) for s in spacing]
    grid = np.ogrid[tuple(slice(-k, k + 1) for k in rad)]
    dist = sum((gi / k) ** 2 for gi, k in zip(grid, rad))
    return dist <= 1.0


def _contact(labels, i, j) -> int:
    return int(((labels == i) & ndi.binary_dilation(labels == j, S26)).sum())


def _guard_zone(labels, bone):
    other = np.isin(labels, [k for k in BONES if k != bone])
    return ndi.binary_dilation(other, S26)


def remove_islands(mask, spacing, frac=0.005, min_vox=30, far_mm=5.0):
    labelled, n = ndi.label(mask, S26)
    if n <= 1:
        return mask, 0
    sizes = ndi.sum(mask, labelled, range(1, n + 1))
    main = labelled == (int(np.argmax(sizes)) + 1)
    dist = ndi.distance_transform_edt(~main, sampling=spacing)
    threshold = max(min_vox, frac * mask.sum())
    out = mask.copy()
    removed = 0
    main_id = int(np.argmax(sizes)) + 1
    for k, size in enumerate(sizes, 1):
        if k == main_id:
            continue
        comp = labelled == k
        if size < min_vox or (size < threshold and dist[comp].min() > far_mm):
            out[comp] = False
            removed += int(size)
    return out, removed


def heal_labels(labels: np.ndarray, spacing, closing_mm: float = 2.0) -> tuple[np.ndarray, dict[str, Any]]:
    original = np.asarray(labels)
    saved_fragments = None
    if original.size and int(original.max()) > 15:
        from .schema_convert import collapse_for_bone_edit

        original_work, saved_fragments = collapse_for_bone_edit(original)
    else:
        original_work = original
    out = original_work.copy()
    spacing = tuple(float(x) for x in spacing[:3])
    slice_axis = int(np.argmax(spacing))
    report: dict[str, Any] = {"spacing": spacing, "slice_axis": slice_axis}
    contact_before = {f"{i}-{j}": _contact(original_work, i, j) for i, j in ((1, 2), (1, 3), (2, 3))}

    # 1) scapula closing, only into background and outside the guard zone
    bone = 2
    mask = out == bone
    if mask.any():
        closed = ndi.binary_closing(mask, ball(spacing, closing_mm), border_value=0)
        add = closed & ~mask & (out == 0) & ~_guard_zone(out, bone)
        if add.sum() <= MAX_ADD_FRAC * mask.sum():
            out[add] = bone
            report["scapula_closing_added"] = int(add.sum())
        else:
            report["scapula_closing_added"] = 0
            report["scapula_closing_reverted"] = int(add.sum())

    # 2) islands
    for bone, name in BONES.items():
        mask = out == bone
        if not mask.any():
            report[f"{name}_islands_removed_vox"] = 0
            continue
        kept, removed = remove_islands(mask, spacing)
        out[mask & ~kept] = 0
        report[f"{name}_islands_removed_vox"] = removed

    # 3) holes, 3D and slice-wise
    for bone, name in BONES.items():
        mask = out == bone
        if not mask.any():
            report[f"{name}_holes_filled_vox"] = 0
            continue
        filled = ndi.binary_fill_holes(mask)
        filled2 = filled.copy()
        for k in range(filled.shape[slice_axis]):
            sl = [slice(None)] * 3
            sl[slice_axis] = k
            sl = tuple(sl)
            if filled[sl].any():
                filled2[sl] = ndi.binary_fill_holes(filled[sl])
        # Original stage-3 rule: fill holes that are not already another bone and
        # that stay outside the 1-voxel guard around other bones. Interior bone
        # holes may replace a muscle label that leaked into the bone.
        add = filled2 & ~mask & ~np.isin(out, list(BONES)) & ~_guard_zone(out, bone)
        if add.sum() <= MAX_ADD_FRAC * max(int(mask.sum()), 1):
            out[add] = bone
            report[f"{name}_holes_filled_vox"] = int(add.sum())
        else:
            report[f"{name}_holes_filled_vox"] = 0
            report[f"{name}_holes_reverted"] = int(add.sum())

    contact_after = {f"{i}-{j}": _contact(out, i, j) for i, j in ((1, 2), (1, 3), (2, 3))}
    report["contact_before"] = contact_before
    report["contact_after"] = contact_after
    report["joint_bridge_ok"] = all(contact_after[k] <= contact_before[k] for k in contact_before)
    report["muscle_vox_relabelled_as_bone"] = int(((original_work >= 4) & (original_work <= 15) & (out != original_work)).sum())
    if saved_fragments is not None:
        from .schema_convert import restore_fragments

        out = restore_fragments(out, saved_fragments)
    report["changed_voxels"] = int((out != original).sum())
    return out, report
