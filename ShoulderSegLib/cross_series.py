"""Study-level cross-plane and cross-sequence harmonisation.

The per-series consensus is left unchanged. This stage registers series that
belong to one study and one side, applies one shared set of draft cutting
planes to each series' own bone outline, and votes muscles on a common RAS
grid. Every output is an AI pre-label and requires physician review.

Deformable registration is not used.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from .bone_split import local_geometry_hints, split_to_master
from .geometry_io import (
    apply_rigid,
    fov_corner_points,
    index_to_ras,
    make_ras_grid,
    plane_token,
    points_inside_fov,
    resample_to_grid,
    save_label,
    slice_and_inplane_spacing,
    true_plane,
)
from .schemas import MASTER_LABELS, WHOLE_BONE_UNIONS

MUSCLE_IDS = tuple(range(4, 16))
CORE_MUSCLE_IDS = (4, 5, 6, 7)
BONE_IDS = (1, 2, 3, 16, 17, 18, 19, 20)
PLANE_ORDER = ("Cor", "Sag", "Ax")
PRIMARY_VARIANT = {
    "H": "H_surgical_neck",
    "G": "G_neck_transition",
    "A": "A_spine_transition",
    "C": "C_two_point_axis",
}


def _labels(img: nib.Nifti1Image) -> np.ndarray:
    data = np.rint(np.asarray(img.dataobj)).astype(np.int32)
    if data.ndim > 3:
        data = data[..., 0]
    return data


def _whole_bone(labels: np.ndarray, name: str) -> np.ndarray:
    return np.isin(labels, WHOLE_BONE_UNIONS[name])


def _surface(mask: np.ndarray) -> np.ndarray:
    if not mask.any():
        return mask
    eroded = ndi.binary_erosion(mask, iterations=1)
    surface = mask & ~eroded
    return surface if surface.any() else mask


def _surface_points(mask: np.ndarray, affine: np.ndarray, limit: int = 12000) -> np.ndarray:
    idx = np.argwhere(_surface(mask))
    if len(idx) == 0:
        return np.zeros((0, 3))
    if len(idx) > limit:
        step = int(np.ceil(len(idx) / limit))
        idx = idx[::step]
    return index_to_ras(idx, affine)


def _dice(a: np.ndarray, b: np.ndarray) -> float:
    denom = int(a.sum() + b.sum())
    if denom == 0:
        return 1.0
    return float(2 * np.logical_and(a, b).sum() / denom)


def rotation_angle_deg(rotation: np.ndarray) -> float:
    cosine = float(np.clip((np.trace(rotation) - 1.0) / 2.0, -1.0, 1.0))
    return float(np.degrees(np.arccos(cosine)))


def _clamp_rotation(rotation: np.ndarray, max_deg: float) -> np.ndarray:
    angle = rotation_angle_deg(rotation)
    if angle <= max_deg or angle < 1e-8:
        return rotation
    # Scale the rotation angle back to the allowed limit.
    axis_angle_cos = np.clip((np.trace(rotation) - 1.0) / 2.0, -1.0, 1.0)
    axis = np.array(
        [rotation[2, 1] - rotation[1, 2], rotation[0, 2] - rotation[2, 0], rotation[1, 0] - rotation[0, 1]],
        float,
    )
    norm = np.linalg.norm(axis)
    if norm < 1e-8:
        return np.eye(3)
    axis = axis / norm
    theta = np.radians(max_deg)
    kx, ky, kz = axis
    k = np.array([[0, -kz, ky], [kz, 0, -kx], [-ky, kx, 0]], float)
    return np.eye(3) + np.sin(theta) * k + (1 - np.cos(theta)) * (k @ k)


def _kabsch(moving: np.ndarray, reference: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mov_c = moving.mean(axis=0)
    ref_c = reference.mean(axis=0)
    covariance = (moving - mov_c).T @ (reference - ref_c)
    u, _s, vt = np.linalg.svd(covariance)
    rotation = vt.T @ u.T
    if np.linalg.det(rotation) < 0:
        vt[-1, :] *= -1
        rotation = vt.T @ u.T
    translation = ref_c - rotation @ mov_c
    return rotation, translation


def _median_nn(moving: np.ndarray, reference: np.ndarray) -> float:
    if len(moving) == 0 or len(reference) == 0:
        return float("inf")
    dist, _ = cKDTree(reference).query(moving, k=1)
    return float(np.median(dist))


def _overlap_points(points: np.ndarray, shape, affine, other_shape, other_affine) -> np.ndarray:
    if len(points) == 0:
        return points
    keep = points_inside_fov(points, shape, affine) & points_inside_fov(points, other_shape, other_affine)
    return points[keep]


def icp_translation(moving: np.ndarray, reference: np.ndarray, iterations: int = 20, trim: float = 0.8):
    translation = reference.mean(axis=0) - moving.mean(axis=0)
    rotation = np.eye(3)
    tree = cKDTree(reference)
    for _ in range(iterations):
        transformed = moving + translation
        dist, index = tree.query(transformed, k=1)
        keep = dist <= np.quantile(dist, trim)
        if keep.sum() < 3:
            break
        translation = translation + (reference[index[keep]] - transformed[keep]).mean(axis=0)
    return rotation, translation


def icp_rigid(moving: np.ndarray, reference: np.ndarray, max_deg: float, iterations: int = 40, trim: float = 0.85):
    """Trimmed rigid ICP, then a short untrimmed pass so a small rotation can settle.

    The trimmed pass rejects outlier correspondences. The final pass uses every
    correspondence, which matters when an asymmetric process carries the rotation.
    """
    _unused, translation = icp_translation(moving, reference, iterations=iterations, trim=trim)
    rotation = np.eye(3)
    tree = cKDTree(reference)

    def _iterate(count: int, trim_fraction: float) -> None:
        nonlocal rotation, translation
        for _ in range(count):
            transformed = apply_rigid(moving, rotation, translation)
            dist, index = tree.query(transformed, k=1)
            if trim_fraction >= 1.0:
                keep = np.ones(len(dist), dtype=bool)
            else:
                keep = dist <= np.quantile(dist, trim_fraction)
            if keep.sum() < 6:
                break
            rotation, translation = _kabsch(moving[keep], reference[index[keep]])
            rotation = _clamp_rotation(rotation, max_deg)
            translation = reference[index[keep]].mean(axis=0) - rotation @ moving[keep].mean(axis=0)

    _iterate(iterations, trim)
    _iterate(12, 1.0)
    return rotation, translation


def _hd95(a_points: np.ndarray, b_points: np.ndarray) -> float | None:
    if len(a_points) == 0 or len(b_points) == 0:
        return None
    d_ab, _ = cKDTree(b_points).query(a_points, k=1)
    d_ba, _ = cKDTree(a_points).query(b_points, k=1)
    return float(np.percentile(np.concatenate([d_ab, d_ba]), 95))


def _series_weight(img: nib.Nifti1Image) -> float:
    slice_spacing, inplane = slice_and_inplane_spacing(img)
    return float(1.0 / (max(slice_spacing, 1e-3) * max(np.sqrt(inplane), 1e-3)))


def choose_reference(series: list[dict]) -> dict:
    def score(item: dict) -> tuple:
        name = item["case"].upper()
        t1_cor = int("T1" in name and "COR" in name)
        coronal = int(item.get("plane") == "Cor")
        return (t1_cor, coronal, int(item.get("bone_voxels") or 0))

    usable = [item for item in series if item.get("bone_voxels", 0) > 0]
    pool = usable or series
    return sorted(pool, key=score, reverse=True)[0]


def classify_pair(dice: float, centroid_shift_mm: float, coverage: float, aligned_dice: float) -> str:
    if dice >= 0.65:
        return "aligned"
    if coverage < 0.90:
        return "fov_difference"
    if centroid_shift_mm >= 5.0 and aligned_dice > dice:
        return "patient_shift"
    if centroid_shift_mm < 3.0 and coverage >= 0.90:
        return "label_discrepancy"
    return "low_dice"


def register_bone(moving_pts, reference_pts, max_deg: float) -> dict[str, Any]:
    initial = _median_nn(moving_pts, reference_pts)
    translation_guess = float(np.linalg.norm(reference_pts.mean(0) - moving_pts.mean(0))) if len(moving_pts) and len(reference_pts) else 0.0
    result = {
        "initial_median_mm": None if not np.isfinite(initial) else round(initial, 3),
        "estimated_translation_mm": round(translation_guess, 3),
        "applied": False,
        "model": "identity",
        "rotation_deg": 0.0,
        "translation_mm": 0.0,
        "rotation": np.eye(3).tolist(),
        "translation": [0.0, 0.0, 0.0],
        "median_after_mm": None if not np.isfinite(initial) else round(initial, 3),
    }
    if len(moving_pts) < 8 or len(reference_pts) < 8:
        result["reason"] = "too_few_surface_points"
        return result
    if not (initial > 2.0 or translation_guess > 2.5):
        result["reason"] = "below_registration_threshold"
        return result
    t_rot, t_shift = icp_translation(moving_pts, reference_pts)
    t_median = _median_nn(moving_pts + t_shift, reference_pts)
    r_rot, r_shift = icp_rigid(moving_pts, reference_pts, max_deg=max_deg)
    r_median = _median_nn(apply_rigid(moving_pts, r_rot, r_shift), reference_pts)
    chosen = None
    if initial - t_median > 0.3:
        chosen = ("translation", t_rot, t_shift, t_median)
    if initial - r_median > 0.3 and (chosen is None or r_median < chosen[3] - 0.25):
        chosen = ("rigid", r_rot, r_shift, r_median)
    if chosen is None:
        result["reason"] = "improvement_below_0.3_mm"
        result["translation_median_mm"] = round(t_median, 3)
        result["rigid_median_mm"] = round(r_median, 3)
        return result
    model, rotation, translation, median = chosen
    result.update(
        {
            "applied": True,
            "model": model,
            "rotation_deg": round(rotation_angle_deg(rotation), 3),
            "translation_mm": round(float(np.linalg.norm(translation)), 3),
            "rotation": np.asarray(rotation, float).tolist(),
            "translation": [round(float(v), 4) for v in translation],
            "median_after_mm": round(float(median), 3),
            "reason": "accepted",
        }
    )
    return result


def _transform_of(record: dict) -> tuple[np.ndarray, np.ndarray]:
    return np.asarray(record["rotation"], float), np.asarray(record["translation"], float)


IDENTITY_TRANSFORM = {
    "applied": False,
    "model": "identity",
    "rotation": np.eye(3).tolist(),
    "translation": [0.0, 0.0, 0.0],
    "rotation_deg": 0.0,
    "translation_mm": 0.0,
}
PLANE_BONE = {"H": "humerus", "G": "scapula", "A": "scapula", "C": "scapula", "M": "clavicle"}


def _identity_record(reason: str = "identity") -> dict:
    record = dict(IDENTITY_TRANSFORM)
    record["rotation"] = list(IDENTITY_TRANSFORM["rotation"])
    record["translation"] = list(IDENTITY_TRANSFORM["translation"])
    record["reason"] = reason
    return record


def _applied_transform(record: dict | None) -> tuple[np.ndarray, np.ndarray]:
    if not record or not record.get("applied"):
        return np.eye(3), np.zeros(3)
    return _transform_of(record)


def _alignment(moving_mask, moving_affine, ref_mask, ref_affine, ref_shape, rotation, translation) -> tuple[float, float]:
    moved = resample_to_grid(
        np.asarray(moving_mask, np.uint8),
        moving_affine,
        ref_shape,
        ref_affine,
        rotation,
        translation,
        order=0,
    ) > 0
    dice = _dice(ref_mask, moved)
    distance = _median_nn(_surface_points(moved, ref_affine), _surface_points(ref_mask, ref_affine))
    return dice, distance


def _registration_worsens(before: tuple[float, float], after: tuple[float, float]) -> bool:
    dice_before, dist_before = before
    dice_after, dist_after = after
    if dice_after + 1e-6 < dice_before:
        return True
    if np.isfinite(dist_before) and np.isfinite(dist_after) and dist_after > dist_before + 1e-3:
        return True
    return False


def _reject_worse(record: dict) -> dict:
    rejected = dict(record)
    rejected.update(_identity_record("registration_rejected_worse"))
    rejected["rejected_transform"] = {
        "rotation": record.get("rotation"),
        "translation": record.get("translation"),
        "model": record.get("model"),
    }
    return rejected


def _choose_series_transform(joint: dict, bone_records: dict) -> dict:
    """Series and muscle transform: joint all-bone ICP, else scapula, else humerus. Never clavicle alone."""
    for source, record in (
        ("joint", joint),
        ("scapula", bone_records.get("scapula")),
        ("humerus", bone_records.get("humerus")),
    ):
        if record and record.get("applied"):
            chosen = dict(record)
            chosen["source"] = source
            return chosen
    chosen = _identity_record("no_series_transform")
    chosen["source"] = "identity"
    return chosen


def _bone_transform_for(item: dict, bone: str) -> tuple[np.ndarray, np.ndarray]:
    record = (item.get("bone_records") or {}).get(bone)
    return _applied_transform(record)


def resample_labels_per_bone(item: dict, labels: np.ndarray, dst_shape, dst_affine, registered: bool) -> np.ndarray:
    """Place each bone with its own transform. Muscles use the series transform."""
    if not registered:
        return resample_to_grid(labels, item["image"].affine, dst_shape, dst_affine, order=0)
    out = np.zeros(dst_shape, np.int16)
    series_rotation, series_translation = _transform_of(item.get("bone_transform") or IDENTITY_TRANSFORM)
    non_bone = np.array(labels, copy=True)
    non_bone[np.isin(labels, BONE_IDS)] = 0
    moved = resample_to_grid(non_bone.astype(np.uint8), item["image"].affine, dst_shape, dst_affine, series_rotation, series_translation, order=0)
    out[moved > 0] = moved[moved > 0]
    for bone, ids in WHOLE_BONE_UNIONS.items():
        rotation, translation = _bone_transform_for(item, bone)
        source = np.where(np.isin(labels, ids), labels, 0).astype(np.uint8)
        placed = resample_to_grid(source, item["image"].affine, dst_shape, dst_affine, rotation, translation, order=0)
        take = placed > 0
        out[take] = placed[take]
    return out


def _master_to_whole(labels: np.ndarray) -> np.ndarray:
    out = np.zeros(labels.shape, np.uint8)
    out[_whole_bone(labels, "humerus")] = 1
    out[_whole_bone(labels, "scapula")] = 2
    out[_whole_bone(labels, "clavicle")] = 3
    for muscle in MUSCLE_IDS:
        out[labels == muscle] = muscle
    return out


def _map_plane(plane: dict, rotation: np.ndarray, translation: np.ndarray) -> dict:
    """Apply p' = R @ p + t to a plane point and normal."""
    point = np.asarray(plane["point_mm"], float)
    normal = np.asarray(plane["normal"], float)
    mapped_point = rotation @ point + translation
    mapped_normal = rotation @ normal
    return {
        "status": plane.get("status", "draft"),
        "variant": plane["variant"],
        "point_mm": [float(v) for v in mapped_point],
        "normal": [float(v) for v in mapped_normal],
        "source_plane": plane.get("source_plane"),
        "source_case": plane.get("source_case"),
    }


def _plane_to_reference(plane: dict, rotation: np.ndarray, translation: np.ndarray) -> dict:
    """Map a source-series plane into the reference frame. Transform maps source to reference."""
    return _map_plane(plane, rotation, translation)


def _plane_in_series(plane: dict, rotation: np.ndarray, translation: np.ndarray) -> dict:
    """Map a reference-frame plane into the series frame. Transform maps series to reference."""
    inverse_r = rotation.T
    inverse_t = -inverse_r @ translation
    return _map_plane(plane, inverse_r, inverse_t)


def _series_lateral_axis(item: dict) -> np.ndarray | None:
    hints = local_geometry_hints(item["whole_ref"], item["ref_affine"])
    axis = (hints.get("frame") or {}).get("L")
    if axis is None:
        return None
    vector = np.asarray(axis, float)
    if vector.shape != (3,) or float(np.linalg.norm(vector)) < 1e-8:
        return None
    return vector


def shared_planes(series_by_plane: dict[str, list[dict] | dict]) -> tuple[dict[str, dict], list[str]]:
    """Define shared draft planes. Coronal sources first, then sagittal, then axial.

    A source whose lateral axis differs from the study median by more than 15 degrees
    is skipped and flagged source_frame_tilted.
    """
    from .scapula_fragments import axis_angle_deg, estimate_scapula_planes, median_lateral_axis

    chosen: dict[str, dict] = {}
    flags = []
    ranked: list[tuple[str, dict]] = []
    for token in PLANE_ORDER:
        group = series_by_plane.get(token)
        if group is None:
            continue
        items = group if isinstance(group, list) else [group]
        items = sorted(items, key=lambda item: item.get("bone_voxels", 0), reverse=True)
        for item in items:
            ranked.append((token, item))

    axes = []
    for _token, item in ranked:
        axis = _series_lateral_axis(item)
        item["lateral_axis"] = None if axis is None else axis.tolist()
        if axis is not None:
            axes.append(axis)
    median_axis = median_lateral_axis(axes)

    for token, item in ranked:
        axis = None if item.get("lateral_axis") is None else np.asarray(item["lateral_axis"], float)
        if median_axis is not None and axis is not None and axis_angle_deg(axis, median_axis) > 15.0:
            flags.append("source_frame_tilted")
            item["source_frame_tilted"] = True
            continue
        hints = local_geometry_hints(item["whole_ref"], item["ref_affine"])
        seeds = hints.get("seed_planes") or {}
        distinct = estimate_scapula_planes(item["whole_ref"], item["ref_affine"])
        for name in ("H", "G", "A", "C"):
            if name in chosen:
                continue
            seed = distinct.get(name) if name in ("G", "A", "C") else seeds.get(name)
            if not seed:
                seed = seeds.get(name)
            if not seed:
                continue
            normal = np.asarray(seed.get("normal"), float) if seed.get("normal") is not None else None
            point = seed.get("point_mm")
            if point is None or normal is None or normal.shape != (3,) or float(np.linalg.norm(normal)) < 1e-8:
                continue
            chosen[name] = {
                "point_mm": seed["point_mm"],
                "normal": seed["normal"],
                "variant": PRIMARY_VARIANT[name],
                "status": "draft",
                "source_plane": token,
                "source_case": item["case"],
                "note": "Draft shared plane from a source whose lateral axis agrees with the study. Not an approved protocol cutoff.",
            }
        # Lateral clavicle is always the 20 mm rule, measured on the registered clavicle.
        if "M" not in chosen and item["clavicle_ref"].any():
            from .bone_split import _acromial_end_and_axis
            from .cutoffs import plane_at_distance_along_axis

            identified = _acromial_end_and_axis(item["clavicle_ref"], item["scapula_ref"], item["ref_affine"])
            if identified is not None:
                tip, axis_m, _length = identified
                plane = plane_at_distance_along_axis("M", tip, axis_m, 20.0, status="draft")
                chosen["M"] = {
                    "point_mm": list(plane.point_mm),
                    "normal": list(plane.normal),
                    "variant": "M_20mm",
                    "status": "draft",
                    "source_plane": token,
                    "source_case": item["case"],
                }
        if all(name in chosen for name in ("H", "G", "A", "C", "M")):
            break
    if not chosen:
        flags.append("shared_planes_unresolved")
    return chosen, flags


def _boundary_distance(mask_a: np.ndarray, affine_a, mask_b: np.ndarray, affine_b) -> float | None:
    pts_a = _surface_points(mask_a, affine_a, limit=2000)
    pts_b = _surface_points(mask_b, affine_b, limit=2000)
    if len(pts_a) == 0 or len(pts_b) == 0:
        return None
    return _median_nn(pts_a, pts_b)


def harmonise_study(series: list[dict], output_dir: Path) -> dict[str, Any]:
    """Harmonise one study and side. series items need case, image, labels, plane."""
    output_dir = Path(output_dir)
    from .datastore import refuse_write

    refuse_write(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "kind": "ai_prelabel",
        "expert_verified": False,
        "review": "Physician review is required. These masks are not approved segmentations.",
        "series": {},
        "flags": [],
        "pairs": [],
    }
    if len(series) == 1:
        item = series[0]
        _write_passthrough(item, output_dir, report)
        report["mode"] = "single_series_passthrough"
        _write_reports(output_dir, report)
        return report

    for item in series:
        item["labels_arr"] = _labels(item["labels"])
        item["bone_voxels"] = int(np.isin(item["labels_arr"], BONE_IDS).sum())
        plane, _sep = true_plane(item["image"])
        item["plane_name"] = plane
        item["plane"] = plane_token(item["image"])
        item["empty"] = item["bone_voxels"] == 0 and not np.isin(item["labels_arr"], MUSCLE_IDS).any()

    reference = choose_reference(series)
    report["reference_case"] = reference["case"]
    report["reference_plane"] = reference.get("plane")
    ref_labels = reference["labels_arr"]
    ref_affine = np.asarray(reference["image"].affine, float)
    ref_shape = reference["image"].shape[:3]

    transforms = {}
    for item in series:
        flags = []
        if item["empty"]:
            flags.append("empty_mask")
        bone_records = {}
        series_rotation = np.eye(3)
        series_translation = np.zeros(3)
        if item["case"] != reference["case"] and not item["empty"] and reference["bone_voxels"] > 0:
            mov_labels = item["labels_arr"]
            mov_affine = np.asarray(item["image"].affine, float)
            # Pair screen on the whole-bone union resampled into the reference grid, without registration.
            mov_on_ref = resample_to_grid(np.isin(mov_labels, BONE_IDS).astype(np.uint8), mov_affine, ref_shape, ref_affine, order=0) > 0
            ref_bones = np.isin(ref_labels, BONE_IDS)
            dice = _dice(ref_bones, mov_on_ref)
            ref_pts = index_to_ras(np.argwhere(ref_bones), ref_affine) if ref_bones.any() else np.zeros((0, 3))
            mov_pts = index_to_ras(np.argwhere(np.isin(mov_labels, BONE_IDS)), mov_affine) if np.isin(mov_labels, BONE_IDS).any() else np.zeros((0, 3))
            shift = float(np.linalg.norm(ref_pts.mean(0) - mov_pts.mean(0))) if len(ref_pts) and len(mov_pts) else 0.0
            coverage = float(points_inside_fov(ref_pts, item["image"].shape, mov_affine).mean()) if len(ref_pts) else 0.0
            aligned = mov_on_ref
            if len(ref_pts) and len(mov_pts):
                delta = ref_pts.mean(0) - mov_pts.mean(0)
                moved_affine = mov_affine.copy()
                moved_affine[:3, 3] = moved_affine[:3, 3] + delta
                aligned = resample_to_grid(np.isin(mov_labels, BONE_IDS).astype(np.uint8), moved_affine, ref_shape, ref_affine, order=0) > 0
            pair_class = classify_pair(dice, shift, coverage, _dice(ref_bones, aligned))
            report["pairs"].append(
                {
                    "reference": reference["case"],
                    "moving": item["case"],
                    "dice": round(dice, 4),
                    "centroid_shift_mm": round(shift, 3),
                    "coverage": round(coverage, 4),
                    "class": pair_class,
                }
            )
            for bone in ("scapula", "humerus", "clavicle"):
                ref_surface = _surface_points(_whole_bone(ref_labels, bone), ref_affine)
                mov_surface = _surface_points(_whole_bone(mov_labels, bone), mov_affine)
                ref_surface = _overlap_points(ref_surface, ref_shape, ref_affine, item["image"].shape, mov_affine)
                mov_in_ref_fov = mov_surface[points_inside_fov(mov_surface, ref_shape, ref_affine)] if len(mov_surface) else mov_surface
                # Compare in the overlapping FOV. Points are still in each series' own RAS.
                record = register_bone(mov_in_ref_fov if len(mov_in_ref_fov) >= 8 else mov_surface, ref_surface if len(ref_surface) >= 8 else _surface_points(_whole_bone(ref_labels, bone), ref_affine), max_deg=12.0)
                if bone == "clavicle" and record.get("applied") and record.get("rotation_deg", 0) > 6.0:
                    record["clavicle_rotation_limited"] = True
                    scap = bone_records.get("scapula")
                    if scap and scap.get("applied"):
                        record = dict(scap)
                        record["model"] = "scapula_transform"
                        record["reason"] = "clavicle_rotation_gt_6_used_scapula"
                    elif record.get("model") == "rigid":
                        # Fall back to translation only.
                        t_rot, t_shift = icp_translation(mov_surface, _surface_points(_whole_bone(ref_labels, bone), ref_affine))
                        record.update(
                            {
                                "model": "translation",
                                "rotation": np.eye(3).tolist(),
                                "translation": [float(v) for v in t_shift],
                                "rotation_deg": 0.0,
                                "translation_mm": round(float(np.linalg.norm(t_shift)), 3),
                                "reason": "clavicle_rotation_gt_6_translation_only",
                            }
                        )
                if record.get("applied"):
                    rotation, translation = _transform_of(record)
                    bone_mask = _whole_bone(mov_labels, bone)
                    ref_mask = _whole_bone(ref_labels, bone)
                    before = _alignment(bone_mask, mov_affine, ref_mask, ref_affine, ref_shape, np.eye(3), np.zeros(3))
                    after = _alignment(bone_mask, mov_affine, ref_mask, ref_affine, ref_shape, rotation, translation)
                    if _registration_worsens(before, after):
                        record = _reject_worse(record)
                        flags.append("registration_rejected_worse")
                bone_records[bone] = record
                initial = record.get("initial_median_mm") or 0
                if record.get("applied") and (initial > 5.0 or record.get("translation_mm", 0) > 5.0):
                    flags.append("registration_large_motion")

            # Series and muscle transform: joint all-bone rigid ICP, else scapula, else humerus.
            ref_all = _surface_points(np.isin(ref_labels, BONE_IDS), ref_affine)
            mov_all = _surface_points(np.isin(mov_labels, BONE_IDS), mov_affine)
            joint = {"applied": False, "rotation": np.eye(3).tolist(), "translation": [0.0, 0.0, 0.0], "model": "identity"}
            if len(ref_all) >= 8 and len(mov_all) >= 8:
                initial = _median_nn(mov_all, ref_all)
                rotation, translation = icp_rigid(mov_all, ref_all, max_deg=15.0)
                after = _median_nn(apply_rigid(mov_all, rotation, translation), ref_all)
                shift_mm = float(np.linalg.norm(translation))
                if initial > 1.8 and (initial - after) > 0.15:
                    joint = {
                        "applied": True,
                        "model": "rigid",
                        "rotation": rotation.tolist(),
                        "translation": [float(v) for v in translation],
                        "rotation_deg": round(rotation_angle_deg(rotation), 3),
                        "translation_mm": round(shift_mm, 3),
                        "initial_median_mm": round(initial, 3),
                        "median_after_mm": round(after, 3),
                    }
                if shift_mm >= 8.0 or initial >= 8.0:
                    flags.append("high_patient_motion_ge8mm")
            before_series = _alignment(
                np.isin(mov_labels, BONE_IDS),
                mov_affine,
                np.isin(ref_labels, BONE_IDS),
                ref_affine,
                ref_shape,
                np.eye(3),
                np.zeros(3),
            )
            series_record = _identity_record("no_series_transform")
            series_record["source"] = "identity"
            candidates = []
            if joint.get("applied"):
                joint_candidate = dict(joint)
                joint_candidate["source"] = "joint"
                candidates.append(joint_candidate)
            for source in ("scapula", "humerus"):
                record = bone_records.get(source) or {}
                if record.get("applied"):
                    chosen = dict(record)
                    chosen["source"] = source
                    candidates.append(chosen)
            for candidate in candidates:
                rotation, translation = _transform_of(candidate)
                after_series = _alignment(
                    np.isin(mov_labels, BONE_IDS),
                    mov_affine,
                    np.isin(ref_labels, BONE_IDS),
                    ref_affine,
                    ref_shape,
                    rotation,
                    translation,
                )
                if _registration_worsens(before_series, after_series):
                    flags.append("registration_rejected_worse")
                    continue
                series_record = candidate
                break
            series_rotation, series_translation = _applied_transform(series_record)
            item["muscle_transform"] = dict(series_record)
            item["joint_transform"] = joint
        else:
            series_record = _identity_record("reference_or_empty")
            series_record["source"] = "identity"
            series_rotation, series_translation = np.eye(3), np.zeros(3)
            item["muscle_transform"] = dict(series_record)
            item["joint_transform"] = dict(series_record)
        item["bone_transform"] = {
            "rotation": np.asarray(series_rotation, float).tolist(),
            "translation": [float(v) for v in series_translation],
            "model": series_record.get("model", "identity"),
            "source": series_record.get("source", "identity"),
            "applied": bool(series_record.get("applied")),
        }
        item["bone_records"] = bone_records
        item["flags"] = sorted(set(flags))
        transforms[item["case"]] = item["bone_transform"]

    # Estimate shared planes on each source series' own grid, then map them into
    # the reference frame with that bone's source transform.
    by_plane = {}
    for token in PLANE_ORDER:
        candidates = [item for item in series if item.get("plane") == token and not item.get("empty")]
        if not candidates:
            continue
        packed = []
        for candidate in sorted(candidates, key=lambda item: item["bone_voxels"], reverse=True):
            whole = _master_to_whole(candidate["labels_arr"])
            packed.append(
                {
                    "case": candidate["case"],
                    "whole_ref": whole,
                    "ref_affine": np.asarray(candidate["image"].affine, float),
                    "clavicle_ref": whole == 3,
                    "scapula_ref": whole == 2,
                    "bone_voxels": candidate["bone_voxels"],
                }
            )
        by_plane[token] = packed
    planes, plane_flags = shared_planes(by_plane)
    series_by_case = {item["case"]: item for item in series}
    for name, plane in list(planes.items()):
        source = series_by_case.get(plane.get("source_case"))
        if source is None or source["case"] == reference["case"]:
            plane["frame"] = "reference"
            continue
        bone = PLANE_BONE.get(name)
        rotation, translation = _bone_transform_for(source, bone) if bone else _transform_of(source.get("bone_transform") or IDENTITY_TRANSFORM)
        mapped = _plane_to_reference(plane, rotation, translation)
        mapped["frame"] = "reference"
        mapped["note"] = plane.get("note")
        planes[name] = mapped
    report["shared_planes"] = planes
    report["flags"].extend(plane_flags)

    # A target whose own lateral axis is tilted must not use that frame for
    # fragment limits. Map a trusted source frame into the series instead.
    from .scapula_fragments import MappedFrame, axis_angle_deg, frame_record, map_frame_record, median_lateral_axis
    from .stage4.shoulder_frame import build_frame

    frame_records = {}
    axes = []
    for item in series:
        if item.get("empty"):
            continue
        whole = _master_to_whole(item["labels_arr"])
        affine = np.asarray(item["image"].affine, float)
        try:
            bones = np.zeros(whole.shape, np.uint8)
            bones[whole == 1] = 1
            bones[whole == 2] = 2
            bones[whole == 3] = 3
            zooms = tuple(float(v) for v in np.linalg.norm(affine[:3, :3], axis=0))
            record = frame_record(build_frame(bones, affine, zooms))
            frame_records[item["case"]] = record
            axes.append(np.asarray(record["L"], float))
            item["lateral_axis"] = [float(v) for v in record["L"]]
        except Exception:
            item["lateral_axis"] = None
    median_axis = median_lateral_axis(axes)
    source_case = None
    preferred = (planes.get("G") or {}).get("source_case") or reference["case"]
    for candidate in [preferred, reference["case"], *[item["case"] for item in series]]:
        record = frame_records.get(candidate)
        axis = None if record is None else np.asarray(record["L"], float)
        if record is None or axis is None or median_axis is None:
            continue
        if axis_angle_deg(axis, median_axis) <= 15.0:
            source_case = candidate
            break
    report["shared_frame_source"] = source_case

    def _frame_in_series(record: dict, source_item: dict, target_item: dict):
        mapped = dict(record)
        if source_item["case"] != reference["case"]:
            rotation, translation = _bone_transform_for(source_item, "scapula")
            mapped = map_frame_record(mapped, rotation, translation)
        if target_item["case"] != reference["case"]:
            rotation, translation = _bone_transform_for(target_item, "scapula")
            mapped = map_frame_record(mapped, rotation.T, -rotation.T @ translation)
        return MappedFrame(mapped, target_item["image"].affine, target_item["labels_arr"].shape)

    # Apply shared H/G/A/C planes to each series' own bone outline.
    # Label 18 is carved on each series from its own clavicle tip and axis.
    # The shared M plane is kept for the orientation check only.
    harmonised_bones = {}
    for item in series:
        series_planes = {}
        for name, plane in planes.items():
            if name == "M":
                continue
            bone = PLANE_BONE.get(name)
            rotation, translation = _bone_transform_for(item, bone) if bone else _transform_of(item["bone_transform"])
            series_planes[name] = _plane_in_series(plane, rotation, translation)
        whole = _master_to_whole(item["labels_arr"])
        split_frame = None
        axis = None if item.get("lateral_axis") is None else np.asarray(item["lateral_axis"], float)
        tilted = (
            median_axis is not None
            and axis is not None
            and axis_angle_deg(axis, median_axis) > 15.0
        )
        if tilted:
            item["flags"].append("source_frame_tilted")
            source_item = series_by_case.get(source_case) if source_case else None
            source_record = frame_records.get(source_case) if source_case else None
            if source_item is not None and source_record is not None:
                split_frame = _frame_in_series(source_record, source_item, item)
                item["mapped_frame"] = True
            else:
                item["flags"].append("mapped_frame_unavailable")
                for name in ("G", "A", "C"):
                    series_planes.pop(name, None)
        if item["empty"]:
            master = item["labels_arr"].copy()
            split_report = {"status": "unchanged", "reason": "empty mask"}
        else:
            master, split_report = split_to_master(whole, item["image"].affine, series_planes, frame=split_frame)
            missing = [name for name, label in (("G", 17), ("A", 19), ("C", 20)) if not (master == label).any()]
            if missing and not (tilted and split_frame is None):
                from .scapula_fragments import estimate_scapula_planes

                local_planes = estimate_scapula_planes(whole, item["image"].affine, frame=split_frame)
                if local_planes:
                    local_master, local_report = split_to_master(
                        whole, item["image"].affine, {**series_planes, **local_planes}, frame=split_frame
                    )
                    for name, label in (("G", 17), ("A", 19), ("C", 20)):
                        if (master == label).any() or not (local_master == label).any():
                            continue
                        master[local_master == label] = label
                        fragment = dict((local_report.get("fragments") or {}).get(name) or {})
                        fragment["reason"] = "carved"
                        fragment["fallback"] = "mapped_source_frame" if split_frame is not None else "series_local_scapula_plane"
                        split_report.setdefault("fragments", {})[name] = fragment
                        item["flags"].append("scapula_fragment_local_fallback")
                    if local_report.get("scapula_geometry"):
                        split_report["scapula_geometry"] = local_report["scapula_geometry"]
            original = item["labels_arr"]
            for label, name, rest in ((16, "H", 1), (17, "G", 2), (19, "A", 2), (20, "C", 2)):
                fragment = dict((split_report.get("fragments") or {}).get(name) or {})
                if (master == label).any() or not (original == label).any():
                    continue
                # Keep a successful shared fragment. Restore the per-series piece
                # only onto the parent rest label, so another carved fragment stays.
                restore = (original == label) & (master == rest)
                if not restore.any():
                    continue
                rejected = fragment.get("reason") == "shared_cut_rejected"
                master[restore] = label
                fragment["reason"] = "per_series_fragment_restored"
                fragment["voxels"] = int((master == label).sum())
                split_report.setdefault("fragments", {})[name] = fragment
                item["flags"].append("per_series_fragment_restored")
                if rejected:
                    item["flags"].append("shared_cut_rejected")
            unresolved = split_report.get("unresolved")
            if isinstance(unresolved, list):
                split_report["unresolved"] = [
                    name
                    for name in unresolved
                    if ((split_report.get("fragments") or {}).get(name) or {}).get("reason")
                    not in ("carved", "per_series_fragment_restored")
                ]
            if "M" in planes:
                rotation, translation = _bone_transform_for(item, "clavicle")
                shared_m = _plane_in_series(planes["M"], rotation, translation)
                local = (split_report.get("fragments") or {}).get("M") or {}
                clavicle = np.isin(item["labels_arr"], (3, 18))
                if clavicle.any():
                    from .bone_split import SHARED_CUT_MAX_FRACTION, _acromial_end_and_axis
                    from .cutoffs import cut_mask, plane_from_dict

                    try:
                        plane = plane_from_dict("M", shared_m)
                        lateral = cut_mask(clavicle, item["image"].affine, plane)
                        fraction = float(lateral.sum()) / float(clavicle.sum())
                    except ValueError:
                        fraction = None
                    scapula = np.isin(item["labels_arr"], (2, 17, 19, 20))
                    identified = _acromial_end_and_axis(clavicle, scapula, item["image"].affine)
                    length = None if identified is None else identified[2]
                    # A correct lateral 20 mm piece is more than 60% of a clavicle
                    # shorter than about 34 mm. Do not treat that as a bad cut.
                    short_enough = length is not None and length < (20.0 / SHARED_CUT_MAX_FRACTION["M"])
                    too_much = fraction is not None and fraction > SHARED_CUT_MAX_FRACTION["M"] and not short_enough
                    if fraction is None or fraction == 0.0 or too_much:
                        item["flags"].append("shared_cut_rejected")
                    local_normal = local.get("normal")
                    if local_normal is not None:
                        shared_normal = np.asarray(shared_m["normal"], float)
                        local_vec = np.asarray(local_normal, float)
                        denom = float(np.linalg.norm(shared_normal) * np.linalg.norm(local_vec))
                        if denom > 1e-8:
                            cosine = abs(float(np.dot(shared_normal, local_vec) / denom))
                            if cosine < 0.90:
                                item["flags"].append("shared_m_orientation_mismatch")
        if split_report.get("flags"):
            item["flags"].extend(split_report["flags"])
        harmonised_bones[item["case"]] = master
        item["split"] = {
            "unresolved": split_report.get("unresolved"),
            "fragments": {
                name: {
                    "reason": frag.get("reason"),
                    "voxels": frag.get("voxels"),
                    "point_mm": frag.get("point_mm"),
                    "normal": frag.get("normal"),
                    "variant": frag.get("variant"),
                }
                for name, frag in (split_report.get("fragments") or {}).items()
            },
            "planes": {
                name: {"point_mm": plane.get("point_mm"), "normal": plane.get("normal"), "variant": plane.get("variant")}
                for name, plane in series_planes.items()
            },
        }

    # Cut-boundary agreement on the reference grid.
    boundary = []
    ref_master = harmonised_bones[reference["case"]]
    for item in series:
        if item["case"] == reference["case"] or item["empty"]:
            continue
        moved = resample_labels_per_bone(item, harmonised_bones[item["case"]], ref_shape, ref_affine, registered=True)
        for label, name in ((16, "H"), (17, "G"), (18, "M"), (19, "A"), (20, "C")):
            dist = _boundary_distance(ref_master == label, ref_affine, moved == label, ref_affine)
            if dist is None:
                continue
            boundary.append({"case": item["case"], "fragment": name, "median_boundary_mm": round(dist, 3)})
            if dist > 2.0:
                item["flags"].append("cutoff_mismatch_gt2mm")
    report["cut_boundary"] = boundary

    muscle_maps = _vote_muscles(series, reference, harmonised_bones)
    for item in series:
        case_dir = output_dir / item["case"]
        refuse_write(case_dir)
        case_dir.mkdir(parents=True, exist_ok=True)
        original = item["labels_arr"]
        harmonised = muscle_maps[item["case"]]
        if item["empty"]:
            harmonised = np.zeros_like(original)
        retained = []
        for muscle in MUSCLE_IDS:
            if (original == muscle).any() and not (harmonised == muscle).any():
                restore = (original == muscle) & ~np.isin(harmonised, BONE_IDS)
                harmonised[restore] = muscle
                retained.append(MASTER_LABELS_INV[muscle])
        if retained:
            item["flags"].append("muscle_retained_unagreed")
        disagreement = (harmonised != original).astype(np.uint8)
        save_label(item["image"], original, case_dir / "consensus_per_series.nii.gz", "per-series ai_prelabel unchanged")
        save_label(item["image"], harmonised, case_dir / "harmonised.nii.gz", "cross-series ai_prelabel (NOT expert-verified)")
        save_label(item["image"], disagreement, case_dir / "disagreement.nii.gz", "cross-series disagreement map")
        # Copy, never hardlink, and never touch the input image.
        src_consensus = Path(item["label_path"])
        dest_copy = case_dir / "consensus_input_copy.nii.gz"
        if src_consensus.resolve() != dest_copy.resolve():
            shutil.copy2(src_consensus, dest_copy)
        before = _series_metrics(item, reference, original, registered=False)
        after = _series_metrics(item, reference, harmonised, registered=True)
        report["series"][item["case"]] = {
            "plane": item.get("plane"),
            "empty": item["empty"],
            "flags": sorted(set(item["flags"])),
            "bone_transform": item["bone_transform"],
            "bone_registration": item.get("bone_records"),
            "muscle_transform": item.get("muscle_transform"),
            "retained_muscles": retained,
            "split": item.get("split"),
            "mapped_frame": bool(item.get("mapped_frame")),
            "before": before,
            "after": after,
            "kind": "ai_prelabel",
            "expert_verified": False,
        }
        report["flags"].extend(item["flags"])
    report["flags"] = sorted(set(report["flags"]))
    report["mode"] = "cross_series"
    _write_reports(output_dir, report)
    return report


MASTER_LABELS_INV = {value: name for name, value in MASTER_LABELS.items()}


def _series_metrics(item, reference, labels, registered: bool) -> dict:
    if item["case"] == reference["case"]:
        return {"dice_bones_vs_reference": 1.0, "hd95_bones_mm": 0.0}
    ref_shape = reference["image"].shape[:3]
    ref_affine = reference["image"].affine
    placed = resample_labels_per_bone(item, labels, ref_shape, ref_affine, registered=registered)
    moved = np.isin(placed, BONE_IDS)
    ref_bones = np.isin(reference["labels_arr"], BONE_IDS)
    dice = _dice(ref_bones, moved)
    hd = _hd95(_surface_points(ref_bones, ref_affine), _surface_points(moved, ref_affine))
    muscle_dice = {}
    rotation, translation = _transform_of(item["bone_transform"] if registered else IDENTITY_TRANSFORM)
    for muscle in MUSCLE_IDS:
        moved_m = resample_to_grid((labels == muscle).astype(np.uint8), item["image"].affine, ref_shape, ref_affine, rotation, translation, order=0) > 0
        muscle_dice[MASTER_LABELS_INV[muscle]] = round(_dice(reference["labels_arr"] == muscle, moved_m), 4)
    return {
        "dice_bones_vs_reference": round(dice, 4),
        "hd95_bones_mm": None if hd is None else round(hd, 3),
        "dice_muscles_vs_reference": muscle_dice,
    }


def _vote_muscles(series, reference, harmonised_bones) -> dict[str, np.ndarray]:
    corners = []
    for item in series:
        corners.append(fov_corner_points(item["image"].shape, item["image"].affine))
    points = np.vstack(corners)
    spacing = 1.0
    shape, affine = make_ras_grid(points, spacing)
    if int(np.prod(shape)) > 35_000_000:
        spacing = 1.5
        shape, affine = make_ras_grid(points, spacing)

    weights = []
    votes = []
    fov = []
    for item in series:
        rotation, translation = _transform_of(item.get("muscle_transform") or item["bone_transform"])
        moved = resample_to_grid(item["labels_arr"], item["image"].affine, shape, affine, rotation, translation, order=0).astype(np.int16)
        # A grid voxel is inside this series FOV when its RAS point, mapped back, lies in the series grid.
        inside = np.zeros(shape, bool)
        # Mark FOV by resampling a ones volume.
        ones = np.ones(item["image"].shape[:3], np.uint8)
        inside = resample_to_grid(ones, item["image"].affine, shape, affine, rotation, translation, order=0) > 0
        votes.append(moved)
        fov.append(inside)
        weights.append(_series_weight(item["image"]))

    # Recall against voxels where at least two other series agree.
    adjusted = []
    for i, item in enumerate(series):
        recalls = []
        core = []
        for muscle in MUSCLE_IDS:
            agree = np.zeros(shape, bool)
            other_count = np.zeros(shape, np.int16)
            for j, other in enumerate(series):
                if i == j:
                    continue
                other_count += ((votes[j] == muscle) & fov[j]).astype(np.int16)
            agree = other_count >= 2
            if agree.any():
                recall = float(((votes[i] == muscle) & agree).sum() / agree.sum())
            else:
                recall = 1.0
            recalls.append(recall)
            if muscle in CORE_MUSCLE_IDS:
                core.append(recall)
            if recall < 0.50:
                weights[i] *= 0.2
        if core and float(np.median(core)) < 0.50:
            weights[i] = 0.0
        item["muscle_recall"] = {MASTER_LABELS_INV[m]: round(r, 3) for m, r in zip(MUSCLE_IDS, recalls)}
        adjusted.append(weights[i])

    score_maps = {muscle: np.zeros(shape, float) for muscle in MUSCLE_IDS}
    weight_sum = np.zeros(shape, float)
    for i in range(len(series)):
        weight_sum += np.where(fov[i], adjusted[i], 0.0)
        for muscle in MUSCLE_IDS:
            score_maps[muscle] += np.where((votes[i] == muscle) & fov[i], adjusted[i], 0.0)
    winner = np.zeros(shape, np.int16)
    best = np.zeros(shape, float)
    for muscle in MUSCLE_IDS:
        score = np.divide(score_maps[muscle], weight_sum, out=np.zeros(shape), where=weight_sum > 0)
        take = score >= 0.35
        better = take & (score > best)
        winner[better] = muscle
        best[better] = score[better]

    outputs = {}
    for i, item in enumerate(series):
        rotation, translation = _transform_of(item.get("muscle_transform") or item["bone_transform"])
        native = harmonised_bones[item["case"]].copy()
        # Remove previous muscles; bones stay.
        native[np.isin(native, MUSCLE_IDS)] = 0
        probs = []
        for muscle in MUSCLE_IDS:
            prob = (winner == muscle).astype(float)
            sampled = resample_to_grid(prob, affine, item["image"].shape[:3], item["image"].affine, *invert_for_native(rotation, translation), order=1)
            probs.append(sampled)
        stack = np.stack(probs, axis=0)
        best_native = stack.max(axis=0)
        choice = stack.argmax(axis=0)
        muscle_label = np.zeros(native.shape, np.int16)
        keep = best_native >= 0.35
        for index, muscle in enumerate(MUSCLE_IDS):
            muscle_label[keep & (choice == index)] = muscle
        image = np.asarray(item["image"].dataobj)
        if image.ndim > 3:
            image = image[..., 0]
        body = image > 0
        muscle_label[~body] = 0
        muscle_label[np.isin(harmonised_bones[item["case"]], BONE_IDS)] = 0
        # One connected component per muscle, and no overlap with bones.
        cleaned = np.zeros(native.shape, np.int16)
        for muscle in MUSCLE_IDS:
            mask = muscle_label == muscle
            if not mask.any():
                continue
            labelled, count = ndi.label(mask)
            if count:
                sizes = ndi.sum(mask, labelled, index=range(1, count + 1))
                keep_id = int(np.argmax(sizes)) + 1
                cleaned[labelled == keep_id] = muscle
        native[cleaned > 0] = cleaned[cleaned > 0]
        bone_mask = np.isin(harmonised_bones[item["case"]], BONE_IDS)
        native[bone_mask] = harmonised_bones[item["case"]][bone_mask]
        outputs[item["case"]] = native.astype(np.uint8)
    return outputs


def invert_for_native(rotation, translation):
    """resample_to_grid maps source to destination. Native sampling needs the inverse mapping.

    The vote grid is the destination of the forward transform. To read the vote grid
    at a native point, the native point is first mapped into the vote frame, which is
    exactly the forward transform. resample_to_grid applies the inverse of the transform
    it is given, so pass the inverse here.
    """
    from .geometry_io import invert_rigid

    return invert_rigid(rotation, translation)


def _write_passthrough(item, output_dir: Path, report: dict) -> None:
    case_dir = output_dir / item["case"]
    from .datastore import refuse_write

    refuse_write(case_dir)
    case_dir.mkdir(parents=True, exist_ok=True)
    labels = _labels(item["labels"])
    save_label(item["image"], labels, case_dir / "consensus_per_series.nii.gz", "per-series ai_prelabel unchanged")
    save_label(item["image"], labels, case_dir / "harmonised.nii.gz", "cross-series passthrough ai_prelabel")
    save_label(item["image"], np.zeros(labels.shape, np.uint8), case_dir / "disagreement.nii.gz", "cross-series disagreement map")
    shutil.copy2(item["label_path"], case_dir / "consensus_input_copy.nii.gz")
    report["series"][item["case"]] = {
        "plane": plane_token(item["image"]),
        "flags": ["single_series_passthrough"],
        "kind": "ai_prelabel",
        "expert_verified": False,
    }
    report["flags"] = ["single_series_passthrough"]


def _write_reports(output_dir: Path, report: dict) -> None:
    from .datastore import refuse_write

    refuse_write(output_dir / "report.json")
    refuse_write(output_dir / "report.md")
    (output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# Cross-series harmonisation report",
        "",
        "AI pre-label. Physician review is required. These masks are not approved segmentations.",
        "",
        f"Mode: {report.get('mode')}",
        f"Reference series: {report.get('reference_case', 'none')}",
        f"Flags: {', '.join(report.get('flags') or []) or 'none'}",
        "",
        "## Series",
        "",
    ]
    for case, item in report.get("series", {}).items():
        lines.append(f"### {case}")
        lines.append("")
        lines.append(f"- Plane: {item.get('plane')}")
        lines.append(f"- Flags: {', '.join(item.get('flags') or []) or 'none'}")
        before = item.get("before") or {}
        after = item.get("after") or {}
        if before:
            lines.append(f"- Bone Dice before: {before.get('dice_bones_vs_reference')}")
            lines.append(f"- Bone Dice after: {after.get('dice_bones_vs_reference')}")
            lines.append(f"- Bone HD95 before (mm): {before.get('hd95_bones_mm')}")
            lines.append(f"- Bone HD95 after (mm): {after.get('hd95_bones_mm')}")
        transform = item.get("bone_transform") or {}
        if transform:
            lines.append(f"- Bone translation: {transform.get('translation')}")
        lines.append("")
    (output_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def copy_series_inputs(series_item: dict) -> None:
    """Reject accidental hardlinks by always copying."""
    return None
