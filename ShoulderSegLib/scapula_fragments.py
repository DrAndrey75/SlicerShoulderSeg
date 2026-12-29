"""Protocol-oriented glenoid, acromion, and coracoid cuts.

G, A, and C are not nested half-spaces of one lateral axis.
  G uses the glenoid normal.
  A uses the scapular spine axis and keeps the superior plate over the humeral head.
  C uses the coracoid axis and keeps the anterior superior process.
Overlapping voxels go to the nearest fragment seed. They are not deleted from every fragment.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy import ndimage as ndi

from .cutoffs import CutPlane, cut_mask, plane_from_dict
from .stage4.shoulder_frame import HUM, SCAP, build_frame, phys_of

S26 = np.ones((3, 3, 3), bool)
PLANE_VARIANT = {
    "G": "G_neck_transition",
    "A": "A_spine_transition",
    "C": "C_two_point_axis",
}


def _unit(vector: np.ndarray) -> np.ndarray:
    length = float(np.linalg.norm(vector))
    if length < 1e-8:
        return vector
    return vector / length


def _principal_axis(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    center = points.mean(axis=0)
    _, _, vt = np.linalg.svd(points - center, full_matrices=False)
    return center, _unit(vt[0])


def _ends(points: np.ndarray, axis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    proj = (points - points.mean(axis=0)) @ axis
    low = points[proj <= np.quantile(proj, 0.08)].mean(axis=0)
    high = points[proj >= np.quantile(proj, 0.92)].mean(axis=0)
    return low, high


def _plane_record(name: str, point: np.ndarray, normal: np.ndarray, note: str) -> dict[str, Any]:
    normal = _unit(np.asarray(normal, float))
    return {
        "status": "draft",
        "variant": PLANE_VARIANT[name],
        "point_mm": [round(float(v), 2) for v in point],
        "normal": [round(float(v), 4) for v in normal],
        "note": note,
    }


def _bones(labels: np.ndarray) -> np.ndarray:
    src = np.asarray(labels)
    bones = np.zeros(src.shape, np.uint8)
    bones[np.isin(src, (1, 16))] = 1
    bones[np.isin(src, (2, 17, 19, 20))] = 2
    bones[np.isin(src, (3, 18))] = 3
    return bones


class MappedFrame:
    """Anatomical frame already expressed in the target series coordinates."""

    def __init__(self, record: dict[str, Any], affine: np.ndarray, shape: tuple[int, ...]):
        self.affine = np.asarray(affine, float)
        self.shape = tuple(int(v) for v in shape[:3])
        self.head_center = np.asarray(record["head_center"], float)
        self.head_radius = float(record["head_radius"])
        self.shaft_axis = _unit(np.asarray(record["shaft_axis"], float))
        self.glenoid_center = np.asarray(record["glenoid_center"], float)
        self.L = _unit(np.asarray(record["L"], float))
        self.A = _unit(np.asarray(record["A"], float))
        self.S = _unit(np.asarray(record["S"], float))
        self.face_extent = {key: float(value) for key, value in (record.get("face_extent") or {}).items()}
        self.flags = list(record.get("flags") or [])

    def las(self, phys: np.ndarray) -> np.ndarray:
        delta = np.asarray(phys, float) - self.glenoid_center
        return np.stack([delta @ self.L, delta @ self.A, delta @ self.S], axis=1)


def frame_record(frame) -> dict[str, Any]:
    return {
        "head_center": [float(v) for v in frame.head_center],
        "head_radius": float(frame.head_radius),
        "shaft_axis": [float(v) for v in frame.shaft_axis],
        "glenoid_center": [float(v) for v in frame.glenoid_center],
        "L": [float(v) for v in frame.L],
        "A": [float(v) for v in frame.A],
        "S": [float(v) for v in frame.S],
        "face_extent": {key: float(value) for key, value in (frame.face_extent or {}).items()},
        "flags": list(getattr(frame, "flags", []) or []),
    }


def map_frame_record(record: dict[str, Any], rotation: np.ndarray, translation: np.ndarray) -> dict[str, Any]:
    """Map a frame with p' = R @ p + t. Directions use R only."""
    rotation = np.asarray(rotation, float)
    translation = np.asarray(translation, float)

    def point(name: str) -> list[float]:
        return [float(v) for v in (rotation @ np.asarray(record[name], float) + translation)]

    def direction(name: str) -> list[float]:
        return [float(v) for v in _unit(rotation @ np.asarray(record[name], float))]

    mapped = dict(record)
    mapped["head_center"] = point("head_center")
    mapped["glenoid_center"] = point("glenoid_center")
    mapped["shaft_axis"] = direction("shaft_axis")
    mapped["L"] = direction("L")
    mapped["A"] = direction("A")
    mapped["S"] = direction("S")
    return mapped


def _frame_for(labels: np.ndarray, affine: np.ndarray, frame=None):
    bones = _bones(labels)
    if frame is not None:
        return frame, bones
    zooms = tuple(float(v) for v in np.linalg.norm(np.asarray(affine, float)[:3, :3], axis=0))
    return build_frame(bones, np.asarray(affine, float), zooms), bones


def _spine_axis(frame, scap_phys: np.ndarray, las: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    face = frame.face_extent
    ridge = (las[:, 2] >= float(np.percentile(las[:, 2], 68))) & (las[:, 1] <= face["a_ant"] + 0.15 * frame.head_radius)
    if int(ridge.sum()) < 30:
        ridge = las[:, 2] >= float(np.percentile(las[:, 2], 60))
    if int(ridge.sum()) < 20:
        return None
    points = scap_phys[ridge]
    _center, axis = _principal_axis(points)
    low, high = _ends(points, axis)
    if (high - frame.glenoid_center) @ frame.L < (low - frame.glenoid_center) @ frame.L:
        axis = -axis
        low, high = high, low
    return axis, low, high


def _spine_transition(points: np.ndarray, axis: np.ndarray, medial: np.ndarray, lateral: np.ndarray) -> np.ndarray:
    proj = (points - medial) @ axis
    length = float((lateral - medial) @ axis)
    if length < 8.0 or len(points) < 20:
        return medial + 0.55 * max(length, 0.0) * axis
    edges = np.linspace(float(proj.min()), float(proj.max()), 11)
    widths = []
    centers = []
    for left, right in zip(edges[:-1], edges[1:]):
        sel = (proj >= left) & (proj < right)
        if int(sel.sum()) < 6:
            widths.append(np.nan)
            centers.append(0.5 * (left + right))
            continue
        sub = points[sel]
        delta = sub - sub.mean(axis=0)
        perp = delta - np.outer(delta @ axis, axis)
        widths.append(float(np.sqrt((perp ** 2).sum(axis=1).mean())))
        centers.append(0.5 * (left + right))
    widths_arr = np.asarray(widths, float)
    finite = widths_arr[np.isfinite(widths_arr)]
    if len(finite) < 4:
        return medial + 0.55 * length * axis
    medial_width = float(np.nanmedian(widths_arr[: max(3, len(widths_arr) // 2)]))
    transition = None
    for index, width in enumerate(widths_arr):
        if not np.isfinite(width):
            continue
        if centers[index] < 0.25 * length:
            continue
        if width >= 1.22 * max(medial_width, 1.0):
            transition = centers[index]
            break
    if transition is None:
        transition = 0.58 * length
    transition = float(np.clip(transition, 0.30 * length, 0.82 * length))
    return medial + transition * axis


def _coracoid_axis(frame, scap_phys: np.ndarray, las: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    face = frame.face_extent
    radius = frame.head_radius
    hook = (
        (las[:, 1] >= face["a_ant"] + 0.05 * radius)
        & (las[:, 2] >= face["s_sup"] - 0.35 * radius)
        & (las[:, 0] >= -0.35 * radius)
    )
    if int(hook.sum()) < 20:
        return None
    points = scap_phys[hook]
    _center, axis = _principal_axis(points)
    low, high = _ends(points, axis)
    if (high - frame.glenoid_center) @ frame.A < (low - frame.glenoid_center) @ frame.A:
        axis = -axis
        low, high = high, low
    # The base is the process end nearer the glenoid, even if the shaft is short.
    if np.linalg.norm(high - frame.glenoid_center) < np.linalg.norm(low - frame.glenoid_center):
        axis = -axis
        low, high = high, low
    return axis, low, high


def estimate_scapula_planes(labels: np.ndarray, affine: np.ndarray, frame=None) -> dict[str, dict[str, Any]]:
    """Return draft G, A, and C planes with distinct axes, or an empty dict."""
    try:
        frame, bones = _frame_for(labels, affine, frame)
    except Exception:
        return {}
    scap = bones == SCAP
    if not scap.any():
        return {}
    scap_idx = np.argwhere(scap)
    scap_phys = phys_of(scap_idx, np.asarray(affine, float))
    las = frame.las(scap_phys)
    planes: dict[str, dict[str, Any]] = {}
    g_point = frame.glenoid_center - 0.60 * frame.head_radius * frame.L
    planes["G"] = _plane_record(
        "G",
        g_point,
        frame.L,
        "Glenoid neck plane across the glenoid normal. Lateral side kept.",
    )
    spine = _spine_axis(frame, scap_phys, las)
    if spine is not None:
        axis, medial, lateral = spine
        ridge = scap_phys[(las[:, 2] >= float(np.percentile(las[:, 2], 68))) & (las[:, 1] <= frame.face_extent["a_ant"])]
        if len(ridge) < 20:
            ridge = scap_phys
        point = _spine_transition(ridge, axis, medial, lateral)
        planes["A"] = _plane_record(
            "A",
            point,
            axis,
            "A_spine_transition across the scapular spine axis. Acromial side kept.",
        )
    coracoid = _coracoid_axis(frame, scap_phys, las)
    if coracoid is not None:
        axis, base, _tip = coracoid
        planes["C"] = _plane_record(
            "C",
            base,
            axis,
            "C_two_point_axis across the coracoid axis. Process side kept.",
        )
    return planes


def _resolved_plane(name: str, spec: dict[str, Any] | None) -> CutPlane | None:
    if not spec:
        return None
    variant = spec.get("variant") or PLANE_VARIANT[name]
    if variant != PLANE_VARIANT[name]:
        return None
    try:
        plane = plane_from_dict(name, spec)
        plane.unit()
    except ValueError:
        return None
    if plane.status not in ("draft", "approved"):
        return None
    return plane


def _keep_component(mask: np.ndarray, seed_phys: np.ndarray, affine: np.ndarray) -> np.ndarray:
    if not mask.any():
        return mask
    labelled, count = ndi.label(mask, structure=S26)
    if count <= 1:
        return mask
    best = None
    best_dist = None
    for index in range(1, count + 1):
        piece = labelled == index
        center = phys_of(np.argwhere(piece), affine).mean(axis=0)
        dist = float(np.linalg.norm(center - seed_phys))
        if best is None or dist < best_dist:
            best = piece
            best_dist = dist
    return best if best is not None else mask


def _assign_overlaps(masks: dict[str, np.ndarray], seeds: dict[str, np.ndarray], affine: np.ndarray) -> dict[str, np.ndarray]:
    names = [name for name in ("G", "A", "C") if name in masks]
    if len(names) < 2:
        return masks
    stacked = np.stack([masks[name] for name in names], axis=0)
    overlap = stacked.sum(axis=0) > 1
    if not overlap.any():
        return masks
    coords = np.argwhere(overlap)
    phys = phys_of(coords, affine)
    resolved = {name: masks[name].copy() for name in names}
    for name in names:
        resolved[name][overlap] = False
    for point, index in zip(phys, coords):
        distances = []
        for name in names:
            distances.append(float(np.linalg.norm(point - seeds[name])))
        winner = names[int(np.argmin(distances))]
        resolved[winner][tuple(index)] = True
    return resolved


def carve_scapula_fragments(
    labels: np.ndarray,
    affine: np.ndarray,
    planes: dict[str, Any] | None = None,
    frame=None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Carve glenoid, acromion, and coracoid. Returns masks and a geometry report."""
    affine = np.asarray(affine, float)
    labels = np.asarray(labels)
    scapula = np.isin(labels, (2, 17, 19, 20))
    report: dict[str, Any] = {"planes": {}, "seeds_mm": {}, "flags": []}
    empty = {name: np.zeros(labels.shape, bool) for name in ("G", "A", "C")}
    if not scapula.any():
        report["reason"] = "parent bone absent"
        return empty, report
    try:
        frame, bones = _frame_for(labels, affine, frame)
    except Exception as exc:
        report["reason"] = f"frame_unavailable: {type(exc).__name__}: {exc}"
        return empty, report

    supplied = planes or {}
    estimated = estimate_scapula_planes(labels, affine, frame)
    chosen: dict[str, CutPlane] = {}
    for name in ("G", "A", "C"):
        plane = _resolved_plane(name, supplied.get(name))
        source = "supplied"
        if plane is None:
            plane = _resolved_plane(name, estimated.get(name))
            source = "estimated"
        if plane is None:
            report["planes"][name] = {"reason": "cutoff_unresolved"}
            continue
        chosen[name] = plane
        report["planes"][name] = {
            "point_mm": [round(float(v), 2) for v in plane.point_mm],
            "normal": [round(float(v), 4) for v in plane.unit()],
            "variant": PLANE_VARIANT[name],
            "status": plane.status,
            "source": source,
        }

    scap_idx = np.argwhere(scapula)
    scap_phys = phys_of(scap_idx, affine)
    las = frame.las(scap_phys)
    face = frame.face_extent
    radius = float(frame.head_radius)
    head = frame.head_center

    def mask_from(sel: np.ndarray) -> np.ndarray:
        out = np.zeros(labels.shape, bool)
        out[tuple(scap_idx[sel].T)] = True
        return out

    candidates = dict(empty)
    if "G" in chosen:
        kept = cut_mask(scapula, affine, chosen["G"])
        block = (
            (las[:, 1] >= face["a_post"] - 0.20 * radius)
            & (las[:, 1] <= face["a_ant"] + 0.20 * radius)
            & (las[:, 2] >= face["s_inf"] - 0.30 * radius)
            & (las[:, 2] <= face["s_sup"] + 0.25 * radius)
        )
        candidates["G"] = kept & mask_from(block)
    if "A" in chosen:
        kept = cut_mask(scapula, affine, chosen["A"])
        dist_head = np.linalg.norm(scap_phys - head, axis=1)
        region = (
            (las[:, 2] >= face["s_sup"] - 0.45 * radius)
            & (las[:, 1] <= 0.55 * radius)
            & (dist_head <= 2.8 * radius)
        )
        candidates["A"] = kept & mask_from(region)
    if "C" in chosen:
        kept = cut_mask(scapula, affine, chosen["C"])
        region = (las[:, 1] >= face["a_ant"] - 0.20 * radius) & (las[:, 2] >= face["s_sup"] - 0.85 * radius)
        candidates["C"] = kept & mask_from(region)

    seeds = {
        "G": frame.glenoid_center,
        "A": head + 0.85 * radius * frame.S - 0.15 * radius * frame.A,
        "C": frame.glenoid_center + 0.9 * radius * frame.A + 0.7 * radius * frame.S,
    }
    for name, mask in candidates.items():
        if mask.any():
            seeds[name] = phys_of(np.argwhere(mask), affine).mean(axis=0)
    report["seeds_mm"] = {name: [round(float(v), 2) for v in point] for name, point in seeds.items()}

    # Glenoid face voxels stay with the glenoid when a neighbouring cut claims them.
    face_mask = getattr(frame, "_face_mask", None)
    assigned = _assign_overlaps(candidates, seeds, affine)
    if face_mask is not None and assigned["G"].any():
        stolen = face_mask & scapula & ~assigned["G"]
        if stolen.any():
            assigned["G"] |= stolen
            assigned["A"] &= ~stolen
            assigned["C"] &= ~stolen

    for name in ("G", "A", "C"):
        assigned[name] = _keep_component(assigned[name] & scapula, seeds[name], affine)

    # A medial spine or body slab is not the acromion over the humeral head.
    if assigned["A"].any():
        center = phys_of(np.argwhere(assigned["A"]), affine).mean(axis=0)
        lateral = float((center - frame.glenoid_center) @ frame.L)
        superior = float((center - frame.glenoid_center) @ frame.S)
        near_head = float(np.linalg.norm(center - head))
        if lateral < -0.15 * radius or superior < 0.15 * radius or near_head > 2.6 * radius:
            assigned["A"][:] = False
            report["flags"].append("acromion_rejected_not_over_head")
    if assigned["C"].any():
        center = phys_of(np.argwhere(assigned["C"]), affine).mean(axis=0)
        if float((center - frame.glenoid_center) @ frame.A) < 0.15 * radius:
            assigned["C"][:] = False
            report["flags"].append("coracoid_rejected_not_anterior")
    if assigned["G"].any():
        center = phys_of(np.argwhere(assigned["G"]), affine).mean(axis=0)
        if float(np.linalg.norm(center - frame.glenoid_center)) > 1.6 * radius:
            assigned["G"][:] = False
            report["flags"].append("glenoid_rejected_off_face")

    report["frame_L"] = [round(float(v), 4) for v in frame.L]
    report["voxels"] = {name: int(assigned[name].sum()) for name in ("G", "A", "C")}
    return assigned, report


def axis_angle_deg(left: np.ndarray, right: np.ndarray) -> float:
    a = _unit(np.asarray(left, float))
    b = _unit(np.asarray(right, float))
    cosine = float(np.clip(np.dot(a, b), -1.0, 1.0))
    return float(np.degrees(np.arccos(cosine)))


def median_lateral_axis(axes: list[np.ndarray]) -> np.ndarray | None:
    usable = [_unit(np.asarray(axis, float)) for axis in axes if axis is not None and np.linalg.norm(axis) > 1e-8]
    if not usable:
        return None
    reference = usable[0]
    aligned = [axis if float(np.dot(axis, reference)) >= 0 else -axis for axis in usable]
    median = np.median(np.stack(aligned, axis=0), axis=0)
    if float(np.linalg.norm(median)) < 1e-8:
        return reference
    return _unit(median)
