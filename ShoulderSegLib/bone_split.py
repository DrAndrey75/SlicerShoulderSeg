"""Carve protocol fragments out of whole-bone consensus labels.

The local no-API stage-4 path (shoulder_frame + shoulder_split) builds anatomical
hints. Those radius seeds are not protocol v3.1 boundaries, so they are recorded
and not written into the mask.

A fragment is carved only when its cutoff is resolved:
  H, G, A, C — a planes file with point_mm, normal, and status draft or approved.
  A accepts only variant A_spine_transition.
  C accepts only the working variant C_two_point_axis.
  Label 18 follows the master schema M_20mm: lateral 20 mm from the acromial end,
  and only when that end and the clavicle axis can be identified. A resolved M
  plane in the planes file is used instead.

Unresolved fragments stay empty. The parent bone stays on the rest label.
G, A, and C must not overlap. Overlapping voxels go to the nearest fragment seed.
The conflict is reported. A fragment is not invented when its cutoff is unresolved.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .cutoffs import CutPlane, cut_mask, plane_at_distance_along_axis, plane_from_dict
from .schema_convert import task05_to_master_rest

FRAGMENT_OF_PLANE = {
    "H": (16, 1, "humeral_head_to_surgical_neck"),
    "G": (17, 2, "glenoid"),
    "A": (19, 2, "acromion"),
    "C": (20, 2, "coracoid"),
}
PRIMARY_VARIANT = {
    "H": "H_surgical_neck",
    "G": "G_neck_transition",
    "A": "A_spine_transition",
    "C": "C_two_point_axis",
    "M": "M_20mm",
}
SCAPULA_PLANES = ("G", "C", "A")
# Hard rejects: an empty fragment, and a clavicle cut that takes more than 60%
# of the bone. H, G, A, and C have no upper fraction limit. A cropped humerus
# can be almost entirely head, and a raw acromion half-space can cover most of
# the scapula before the G/A/C overlap is resolved.
SHARED_CUT_MAX_FRACTION = {
    "M": 0.60,
}
SHORT_CLAVICLE_MM = 25.0


def load_planes(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() in {".yaml", ".yml"}:
        import yaml

        data = yaml.safe_load(text) or {}
    else:
        data = json.loads(text)
    if isinstance(data, dict) and "cut_planes" in data:
        data = data["cut_planes"]
    return data if isinstance(data, dict) else {}


def _resolve_plane(name: str, spec: dict[str, Any] | None) -> tuple[CutPlane | None, str]:
    if not spec:
        return None, "cutoff_unresolved"
    variant = spec.get("variant") or PRIMARY_VARIANT[name]
    if variant != PRIMARY_VARIANT[name]:
        return None, f"plane {name} variant {variant} is not {PRIMARY_VARIANT[name]}"
    try:
        plane = plane_from_dict(name, spec)
        plane.unit()
    except ValueError as exc:
        return None, str(exc)
    if plane.status not in ("draft", "approved"):
        return None, f"plane {name} status {plane.status} is not draft or approved"
    return plane, "resolved"


def local_geometry_hints(task05_labels: np.ndarray, affine: np.ndarray) -> dict[str, Any]:
    """Run the local stage-4 frame and radius seeds. Seeds are not applied."""
    report: dict[str, Any] = {
        "applied": False,
        "role": "local_prepare_hints",
        "note": (
            "Radius seeds from the local no-API stage-4 path are hints only. "
            "They are not protocol v3.1 boundaries and are not written into the mask."
        ),
    }
    bones = np.zeros(np.asarray(task05_labels).shape, np.uint8)
    src = np.asarray(task05_labels)
    bones[src == 1] = 1
    bones[src == 2] = 2
    bones[src == 3] = 3
    affine = np.asarray(affine, float)
    zooms = tuple(float(x) for x in np.linalg.norm(affine[:3, :3], axis=0))
    try:
        from .stage4.shoulder_frame import build_frame
        from .stage4.shoulder_split import split_parents

        frame = build_frame(bones, affine, zooms)
        _hint_labels, split_rep = split_parents(bones, frame)
    except Exception as exc:
        report["status"] = "hints_unavailable"
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["side_true"] = "unknown"
        report["side_by_header_position"] = "unknown"
        report["side_by_anatomy_handedness"] = "unknown"
        report["header_stack_mirrored"] = "unknown"
        return report
    frame_report = frame.report()
    report["status"] = "hints_only"
    report["frame"] = frame_report
    report["side_true"] = frame_report.get("side_true") or "unknown"
    report["side_by_header_position"] = frame_report.get("side_by_header_position") or "unknown"
    report["side_by_anatomy_handedness"] = frame_report.get("side_by_anatomy_handedness") or "unknown"
    report["header_stack_mirrored"] = frame_report.get("header_stack_mirrored", "unknown")
    report["seed_planes"] = split_rep.get("planes")
    report["flags"] = split_rep.get("flags")
    report["head_radius_mm"] = split_rep.get("head_radius_mm")
    return report


def _acromial_end_and_axis(clavicle: np.ndarray, scapula: np.ndarray, affine: np.ndarray):
    """Return (tip_mm, axis_toward_medial, length_mm) or None if the end is ambiguous."""
    idx = np.argwhere(clavicle)
    if len(idx) < 20 or not scapula.any():
        return None
    phys = idx @ affine[:3, :3].T + affine[:3, 3]
    scap_phys = np.argwhere(scapula) @ affine[:3, :3].T + affine[:3, 3]
    scap_c = scap_phys.mean(axis=0)
    center = phys.mean(axis=0)
    _, _, vt = np.linalg.svd(phys - center, full_matrices=False)
    axis = vt[0]
    proj = (phys - center) @ axis
    end_a = phys[proj <= np.quantile(proj, 0.05)].mean(axis=0)
    end_b = phys[proj >= np.quantile(proj, 0.95)].mean(axis=0)
    dist_a = float(np.linalg.norm(end_a - scap_c))
    dist_b = float(np.linalg.norm(end_b - scap_c))
    if abs(dist_a - dist_b) < 5.0:
        return None
    tip = end_a if dist_a < dist_b else end_b
    other = end_b if dist_a < dist_b else end_a
    medial = other - tip
    length = float(np.linalg.norm(medial))
    if length < 8.0:
        return None
    return tip, medial / length, length


def _carve_m20(clavicle: np.ndarray, scapula: np.ndarray, affine: np.ndarray):
    identified = _acromial_end_and_axis(clavicle, scapula, affine)
    if identified is None:
        return None, "acromial end or clavicle axis could not be identified; fragment left empty"
    tip, axis, length = identified
    plane = plane_at_distance_along_axis("M", tip, axis, 20.0, status="draft")
    # Label 18 is always the lateral piece, measured from the tip nearest the
    # scapula. A short clavicle can put more than 60% of the bone in that piece.
    # Do not flip the cut onto the medial end.
    lateral = cut_mask(clavicle, affine, plane)
    if not lateral.any():
        return None, "M_20mm plane did not separate a lateral clavicle fragment; fragment left empty"
    if lateral.sum() == clavicle.sum() and length >= 20.0:
        return None, "M_20mm plane did not separate a lateral clavicle fragment; fragment left empty"
    return (lateral, plane, length), "carved"


def _humeral_head_seed(labels: np.ndarray, affine: np.ndarray, frame=None) -> np.ndarray | None:
    if frame is not None and getattr(frame, "head_center", None) is not None:
        return np.asarray(frame.head_center, float)
    humerus = np.isin(labels, (1, 16))
    if not humerus.any():
        return None
    from scipy import ndimage as ndi

    zooms = tuple(float(v) for v in np.linalg.norm(np.asarray(affine, float)[:3, :3], axis=0))
    distance = ndi.distance_transform_edt(humerus, sampling=zooms)
    index = np.array(np.unravel_index(int(np.argmax(distance)), distance.shape), dtype=float)
    return index @ np.asarray(affine, float)[:3, :3].T + np.asarray(affine, float)[:3, 3]


def _keep_head_component(mask: np.ndarray, affine: np.ndarray, seed: np.ndarray | None) -> np.ndarray:
    """Keep the humeral-head component that contains the seed, or the nearest one."""
    if not mask.any() or seed is None:
        return mask
    from scipy import ndimage as ndi

    labelled, count = ndi.label(mask, structure=np.ones((3, 3, 3), bool))
    if count <= 1:
        return mask
    coords = np.argwhere(mask)
    phys = coords @ np.asarray(affine, float)[:3, :3].T + np.asarray(affine, float)[:3, 3]
    nearest = int(np.argmin(np.linalg.norm(phys - np.asarray(seed, float), axis=1)))
    chosen = int(labelled[tuple(coords[nearest])])
    # Prefer the component that contains the seed voxel when the seed lands inside the cut.
    inverse = np.linalg.inv(np.asarray(affine, float))
    seed_index = np.rint(inverse[:3, :3] @ np.asarray(seed, float) + inverse[:3, 3]).astype(int)
    if np.all(seed_index >= 0) and np.all(seed_index < np.asarray(mask.shape)):
        seed_label = int(labelled[tuple(seed_index)])
        if seed_label > 0:
            chosen = seed_label
    return labelled == chosen


def split_to_master(
    task05_labels: np.ndarray,
    affine: np.ndarray,
    planes: dict[str, Any] | None = None,
    frame=None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Return a master-schema label map and a split report."""
    whole = np.asarray(task05_labels)
    out = task05_to_master_rest(whole)
    affine = np.asarray(affine, float)
    planes = planes or {}
    hints = local_geometry_hints(whole, affine)
    report: dict[str, Any] = {
        "schema": "shoulder_master_v1",
        "acromion_standard": "A_spine_transition",
        "label_18_definition": "lateral_clavicle_20mm",
        "protocol_primary_M": "M_morph",
        "local_seeds_applied": False,
        "local_hints": hints,
        "note": (
            "Local stage-4 radius seeds are hints only and are not written. "
            "Unresolved fragments stay empty. Label 18 uses master-schema M_20mm "
            "when the acromial end and axis resolve; protocol primary M remains M_morph."
        ),
        "fragments": {},
        "side_true": hints.get("side_true") or "unknown",
        "side_by_header_position": hints.get("side_by_header_position") or "unknown",
        "side_by_anatomy_handedness": hints.get("side_by_anatomy_handedness") or "unknown",
        "header_stack_mirrored": hints.get("header_stack_mirrored", "unknown"),
    }

    kept_masks: dict[str, np.ndarray] = {}
    plane_seeds: dict[str, np.ndarray] = {}
    for name in ("H",) + SCAPULA_PLANES:
        frag, rest, frag_name = FRAGMENT_OF_PLANE[name]
        parent = out == rest
        plane, reason = _resolve_plane(name, planes.get(name))
        entry = {
            "label": frag,
            "name": frag_name,
            "status": "cutoff_unresolved",
            "reason": reason,
            "voxels": 0,
            "variant": PRIMARY_VARIANT[name],
        }
        if plane is None or not parent.any():
            if plane is not None and not parent.any():
                entry["reason"] = "parent bone absent"
            report["fragments"][name] = entry
            continue
        kept = cut_mask(parent, affine, plane)
        kept_masks[name] = kept
        plane_seeds[name] = np.asarray(plane.point_mm, float)
        entry.update(
            {
                "status": plane.status,
                "reason": "carved",
                "plane_status": plane.status,
                "point_mm": [round(float(v), 2) for v in plane.point_mm],
                "normal": [round(float(v), 4) for v in plane.unit()],
            }
        )
        report["fragments"][name] = entry

    scap_requested = any(name in kept_masks or planes.get(name) for name in SCAPULA_PLANES)
    if scap_requested and (out == 2).any():
        from .scapula_fragments import carve_scapula_fragments

        supplied = {name: planes.get(name) for name in SCAPULA_PLANES if name in kept_masks}
        masks, geom = carve_scapula_fragments(whole, affine, supplied, frame=frame)
        report["scapula_geometry"] = {
            "planes": geom.get("planes"),
            "seeds_mm": geom.get("seeds_mm"),
            "flags": geom.get("flags"),
            "frame_L": geom.get("frame_L"),
        }
        if geom.get("flags"):
            report.setdefault("flags", []).extend(geom["flags"])
        if not str(geom.get("reason") or "").startswith("frame_unavailable"):
            for name in SCAPULA_PLANES:
                if name not in kept_masks and not planes.get(name):
                    continue
                if planes.get(name) and name not in kept_masks:
                    # Wrong variant or unresolved supplied plane stays unused.
                    continue
                mask = masks.get(name)
                if mask is None or not mask.any():
                    kept_masks.pop(name, None)
                    entry = report["fragments"].setdefault(name, {"label": FRAGMENT_OF_PLANE[name][0], "name": FRAGMENT_OF_PLANE[name][2]})
                    entry["reason"] = "shared_cut_rejected"
                    entry["status"] = "cutoff_unresolved"
                    entry["voxels"] = 0
                    report.setdefault("flags", []).append("shared_cut_rejected")
                    continue
                kept_masks[name] = mask
                plane_info = (geom.get("planes") or {}).get(name) or {}
                report["fragments"][name].update(
                    {
                        "status": plane_info.get("status") or report["fragments"][name].get("status"),
                        "reason": "carved",
                        "point_mm": plane_info.get("point_mm") or report["fragments"][name].get("point_mm"),
                        "normal": plane_info.get("normal") or report["fragments"][name].get("normal"),
                        "plane_source": plane_info.get("source"),
                    }
                )
        else:
            # No anatomical frame: keep the half-space, then give overlaps to the nearest plane origin.
            scap_names = [name for name in SCAPULA_PLANES if name in kept_masks]
            conflict = np.zeros(out.shape, bool)
            for i, left in enumerate(scap_names):
                for right in scap_names[i + 1 :]:
                    conflict |= kept_masks[left] & kept_masks[right]
            if conflict.any():
                report["scapula_fragment_conflict_voxels"] = int(conflict.sum())
                coords = np.argwhere(conflict)
                phys = coords @ affine[:3, :3].T + affine[:3, 3]
                for name in scap_names:
                    kept_masks[name] = kept_masks[name] & ~conflict
                for point, index in zip(phys, coords):
                    winner = min(scap_names, key=lambda name: float(np.linalg.norm(point - plane_seeds[name])))
                    kept_masks[winner][tuple(index)] = True
                for name in scap_names:
                    report["fragments"][name]["conflict"] = (
                        "G/A/C overlap assigned to the nearest plane origin"
                    )

    for name, mask in list(kept_masks.items()):
        if mask.any():
            continue
        kept_masks.pop(name)
        report["fragments"][name]["reason"] = "shared_cut_rejected"
        report["fragments"][name]["status"] = "cutoff_unresolved"
        report["fragments"][name]["voxels"] = 0
        report.setdefault("flags", []).append("shared_cut_rejected")

    if "H" in kept_masks:
        seed = _humeral_head_seed(whole, affine, frame)
        kept_masks["H"] = _keep_head_component(kept_masks["H"], affine, seed)
        if seed is not None:
            report["fragments"]["H"]["head_seed_mm"] = [round(float(v), 2) for v in seed]
        if not kept_masks["H"].any():
            kept_masks.pop("H")
            report["fragments"]["H"]["reason"] = "shared_cut_rejected"
            report["fragments"]["H"]["status"] = "cutoff_unresolved"
            report["fragments"]["H"]["voxels"] = 0
            report.setdefault("flags", []).append("shared_cut_rejected")
        else:
            report["fragments"]["H"]["component"] = "humeral_head_seed"

    for name, mask in kept_masks.items():
        frag = FRAGMENT_OF_PLANE[name][0]
        out[mask] = frag
        report["fragments"][name]["voxels"] = int(mask.sum())

    m_entry = {
        "label": 18,
        "name": "lateral_clavicle_20mm",
        "status": "cutoff_unresolved",
        "voxels": 0,
        "variant": "M_20mm",
    }
    clav = out == 3
    scap = np.isin(out, (2, 17, 19, 20))
    supplied = planes.get("M")
    use_supplied = False
    if supplied:
        plane, reason = _resolve_plane("M", supplied)
        if plane is None or not clav.any():
            m_entry["reason"] = reason if plane is None else "parent bone absent"
        else:
            lateral = cut_mask(clav, affine, plane)
            fraction = float(lateral.sum()) / float(max(int(clav.sum()), 1))
            if lateral.sum() == 0 or fraction > SHARED_CUT_MAX_FRACTION["M"]:
                m_entry["shared_cut_rejected"] = True
                m_entry["fraction"] = round(fraction, 3)
                report.setdefault("flags", []).append("shared_cut_rejected")
            else:
                out[lateral] = 18
                m_entry.update({"status": plane.status, "reason": "carved", "voxels": int(lateral.sum())})
                use_supplied = True
    if not use_supplied and (not supplied or m_entry.get("shared_cut_rejected")):
        if not clav.any():
            m_entry["reason"] = "parent bone absent"
        else:
            carved, reason = _carve_m20(clav, scap, affine)
            if carved is None:
                if not m_entry.get("shared_cut_rejected"):
                    m_entry["reason"] = reason
                else:
                    m_entry["reason"] = "shared_cut_rejected"
                    m_entry["fallback"] = reason
            else:
                lateral, plane, length = carved
                out[lateral] = 18
                m_entry.update(
                    {
                        "status": "draft",
                        "reason": "carved",
                        "voxels": int(lateral.sum()),
                        "clavicle_length_mm": round(length, 1),
                        "point_mm": [round(float(x), 2) for x in plane.point_mm],
                        "normal": [round(float(x), 4) for x in plane.normal],
                    }
                )
                if length < SHORT_CLAVICLE_MM:
                    m_entry["short_clavicle_m20"] = True
                    report.setdefault("flags", []).append("short_clavicle_m20")
                if m_entry.get("shared_cut_rejected"):
                    m_entry["fallback"] = "per-series M_20mm"
    report["fragments"]["M"] = m_entry
    report["unresolved"] = [
        name for name, item in report["fragments"].items() if item.get("reason") != "carved"
    ]
    return out.astype(np.uint8), report
