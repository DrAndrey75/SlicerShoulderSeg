"""Cutoff-plane geometry from protocol v3.1 (geometry_and_cutoffs.py).

Planes are defined in the same physical system as the image affine (nibabel RAS, mm).
A voxel with (x - point) · normal >= 0 stays in the segment. Unresolved planes are not applied.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

CLASS_IDS = {
    "humeral_head_to_surgical_neck": 1,
    "glenoid": 2,
    "lateral_clavicle": 3,
    "acromion": 4,
    "coracoid": 5,
}
CLASS_CUTOFF = {
    "humeral_head_to_surgical_neck": "H",
    "glenoid": "G",
    "lateral_clavicle": "M",
    "acromion": "A",
    "coracoid": "C",
}


def lps_to_ras(point: Sequence[float]) -> np.ndarray:
    out = np.asarray(point, float).copy()
    out[..., 0] *= -1
    out[..., 1] *= -1
    return out


ras_to_lps = lps_to_ras


@dataclass
class CutPlane:
    name: str
    point_mm: Tuple[float, float, float]
    normal: Tuple[float, float, float]
    status: str = "draft"

    def unit(self) -> np.ndarray:
        normal = np.asarray(self.normal, float)
        length = float(np.linalg.norm(normal))
        if length < 1e-8:
            raise ValueError(f"plane {self.name} has a zero normal")
        return normal / length


def plane_from_dict(name: str, data: dict) -> CutPlane:
    if data.get("status") == "unresolved" or data.get("point_mm") is None or data.get("normal") is None:
        raise ValueError(f"plane {name} is unresolved; do not invent coordinates")
    return CutPlane(name, tuple(data["point_mm"]), tuple(data["normal"]), data.get("status", "draft"))


def signed_distance_map(shape: Sequence[int], affine: np.ndarray, plane: CutPlane) -> np.ndarray:
    affine = np.asarray(affine, float)
    normal = plane.unit()
    point = np.asarray(plane.point_mm, float)
    weights = affine[:3, :3].T @ normal
    constant = float(normal @ (affine[:3, 3] - point))
    ii = (weights[0] * np.arange(shape[0]))[:, None, None]
    jj = (weights[1] * np.arange(shape[1]))[None, :, None]
    kk = (weights[2] * np.arange(shape[2]))[None, None, :]
    return (ii + jj + kk + constant).astype(np.float32)


def cut_mask(mask: np.ndarray, affine: np.ndarray, plane: CutPlane) -> np.ndarray:
    return mask.astype(bool) & (signed_distance_map(mask.shape, affine, plane) >= 0)


def apply_cutoffs(
    label_map: np.ndarray,
    affine: np.ndarray,
    planes: Dict[str, CutPlane],
    require_approved: bool = False,
) -> Tuple[np.ndarray, dict]:
    out = np.zeros_like(label_map)
    report = {}
    for name, class_id in CLASS_IDS.items():
        mask = label_map == class_id
        if not mask.any():
            report[name] = {"before": 0, "after": 0, "note": "empty"}
            continue
        key = CLASS_CUTOFF[name]
        if key not in planes:
            report[name] = {
                "before": int(mask.sum()),
                "after": int(mask.sum()),
                "note": f"plane {key} not set; not cut; status at most partial/cutoff_unresolved",
            }
            out[mask] = class_id
            continue
        plane = planes[key]
        if require_approved and plane.status != "approved":
            raise ValueError(f"plane {key} is not approved")
        kept = cut_mask(mask, affine, plane)
        out[kept] = class_id
        report[name] = {
            "before": int(mask.sum()),
            "after": int(kept.sum()),
            "removed": int(mask.sum() - kept.sum()),
            "plane": key,
            "plane_status": plane.status,
        }
    return out, report


def plane_from_three_points(name, p1, p2, p3, keep_point, status: str = "draft") -> CutPlane:
    a, b, c, keep = (np.asarray(x, float) for x in (p1, p2, p3, keep_point))
    normal = np.cross(b - a, c - a)
    length = np.linalg.norm(normal)
    if length < 1e-6:
        raise ValueError(f"three points are collinear: plane {name} is undefined")
    normal = normal / length
    side = float(normal @ (keep - a))
    if abs(side) < 1e-6:
        raise ValueError(f"keep_point lies on plane {name}")
    if side < 0:
        normal = -normal
    return CutPlane(name, tuple((a + b + c) / 3.0), tuple(normal), status)


def plane_at_distance_along_axis(name, end_point, axis_dir, distance_mm: float, status: str = "draft") -> CutPlane:
    end = np.asarray(end_point, float)
    axis = np.asarray(axis_dir, float)
    length = np.linalg.norm(axis)
    if length < 1e-9:
        raise ValueError("zero axis")
    axis = axis / length
    return CutPlane(name, tuple(end + distance_mm * axis), tuple(-axis), status)


def geometry_report(affine: np.ndarray, shape: Sequence[int]) -> dict:
    import nibabel as nib

    affine = np.asarray(affine, float)
    spacing = np.linalg.norm(affine[:3, :3], axis=0)
    rotation = affine[:3, :3] / spacing
    report = {
        "shape": list(shape),
        "spacing_mm": spacing.round(4).tolist(),
        "axcodes": "".join(nib.aff2axcodes(affine)),
        "det_sign": float(np.sign(np.linalg.det(affine[:3, :3]))),
        "voxel_volume_mm3": float(abs(np.linalg.det(affine[:3, :3]))),
        "orthogonality_error": float(np.abs(rotation.T @ rotation - np.eye(3)).max()),
        "warnings": [],
    }
    if report["orthogonality_error"] > 1e-3:
        report["warnings"].append("affine has shear; check before resampling")
    if report["det_sign"] < 0:
        report["warnings"].append("left-handed system (det<0); confirm laterality anatomically")
    return report


def overlap_matrix(masks: Dict[str, np.ndarray]) -> Dict[str, int]:
    names = list(masks)
    result = {}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            count = int(np.logical_and(masks[names[i]], masks[names[j]]).sum())
            if count:
                result[names[i] + "&" + names[j]] = count
    return result
