#!/usr/bin/env python3
"""shoulder_frame — anatomical coordinate frame of a shoulder MRI from the parent bone masks.

Concept
-------
The NIfTI header is treated as *a* metric space ("H-space", mm) but NOT as the source of anatomical
directions: stacks are oblique, and a large part of the converted series has the slice order
mirrored relative to the header normal (slices stacked by InstanceNumber, normal = cross(row, col)).
Inside such a file every in-plane distance is right, the bone shapes are right, but the shoulder is
a mirror image and "RAS anterior" points nowhere useful.

So the frame is built from the anatomy itself (parent masks 1=humerus, 2=scapula, 3=clavicle):

  S  superior : humeral shaft axis (distal -> proximal), made orthogonal to L
  L  lateral  : glenoid face centre -> humeral head centre
  A  anterior : +-(S x L); the sign is the side where the scapula lies UNDER the clavicle
                (coracoid) as opposed to the scapular roof OVER the humeral head (acromion)

All three are unit vectors in H-space, so the frame is valid for coronal, sagittal, axial and
oblique stacks, and for mirrored files alike.

Laterality
----------
  apparent side = handedness of (L, A, S) in H-space  (right shoulder: A = S x L)
  header side   = sign of the joint position along header X (RAS: +X = patient right)
  apparent != header  ->  the stack is mirrored (true side = header side).

Usage
-----
  PythonSlicer shoulder_frame.py <image.nii.gz> <bones.nii.gz> [out.json]
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

HUM, SCAP, CLAV = 1, 2, 3


def unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


def phys_of(idx: np.ndarray, affine: np.ndarray) -> np.ndarray:
    """(N,3) voxel indices -> (N,3) H-space mm."""
    return idx @ affine[:3, :3].T + affine[:3, 3]


@dataclass
class Frame:
    affine: np.ndarray
    shape: Tuple[int, int, int]
    zooms: Tuple[float, float, float]
    head_center: np.ndarray            # H-space mm
    head_radius: float
    shaft_axis: np.ndarray             # unit, distal -> proximal
    shaft_ok: bool
    glenoid_center: np.ndarray         # centre of the glenoid face (frame origin)
    L: np.ndarray
    A: np.ndarray
    S: np.ndarray
    side_apparent: str                 # handedness of the anatomy in H-space
    side_header: str                   # from joint position along header X
    mirrored: Optional[bool]
    a_sign_votes: Dict[str, float] = field(default_factory=dict)
    flags: List[str] = field(default_factory=list)
    face_extent: Dict[str, float] = field(default_factory=dict)

    # ---- coordinates ---------------------------------------------------------------------
    def las(self, phys: np.ndarray) -> np.ndarray:
        """H-space mm -> (l, a, s) mm relative to the glenoid face centre."""
        d = phys - self.glenoid_center
        return np.stack([d @ self.L, d @ self.A, d @ self.S], axis=1)

    def las_of_voxels(self, idx: np.ndarray) -> np.ndarray:
        return self.las(phys_of(idx, self.affine))

    @property
    def side_true(self) -> str:
        """Best estimate of the real patient side."""
        if self.side_header in ("right", "left"):
            return self.side_header
        return self.side_apparent

    # ---- description of the array axes in anatomical terms -----------------------------------
    def axis_semantics(self) -> List[Dict[str, Any]]:
        out = []
        names = (("lateral", "medial"), ("anterior", "posterior"), ("superior", "inferior"))
        for k in range(3):
            e = unit(self.affine[:3, k])
            comps = [float(e @ self.L), float(e @ self.A), float(e @ self.S)]
            parts = sorted(
                [(abs(c), names[i][0] if c >= 0 else names[i][1], c) for i, c in enumerate(comps)], reverse=True
            )
            main = parts[0]
            text = " + ".join(f"{nm} ({abs(c):.2f})" for _, nm, c in parts if abs(c) >= 0.25)
            out.append({
                "nib_axis": k, "ws_axis": 2 - k, "size": int(self.shape[k]), "spacing_mm": round(self.zooms[k], 3),
                "increasing_index_goes": text, "main_direction": main[1], "main_cos": round(main[0], 2),
                "lat_ant_sup_cos": [round(c, 2) for c in comps],
            })
        return out

    def plane_type(self) -> str:
        k = int(np.argmax(self.zooms))
        e = unit(self.affine[:3, k])
        comps = {"sagittal (stack along medial-lateral)": abs(float(e @ self.L)),
                 "coronal (stack along anterior-posterior)": abs(float(e @ self.A)),
                 "axial (stack along superior-inferior)": abs(float(e @ self.S))}
        best = max(comps, key=comps.get)
        tilt = float(np.degrees(np.arccos(min(1.0, comps[best]))))
        return f"{'oblique ' if tilt > 10 else ''}{best}, tilt {tilt:.0f} deg from the scapular frame"

    def report(self) -> Dict[str, Any]:
        r3 = lambda v: [round(float(x), 3) for x in v]
        return {
            "plane": self.plane_type(),
            "side_true": str(self.side_true or "unknown"),
            "side_by_header_position": str(self.side_header or "unknown"),
            "side_by_anatomy_handedness": str(self.side_apparent or "unknown"),
            "header_stack_mirrored": "unknown" if self.mirrored is None else bool(self.mirrored),
            "axes": self.axis_semantics(),
            "head_center_mm": r3(self.head_center), "head_radius_mm": round(self.head_radius, 1),
            "glenoid_face_center_mm": r3(self.glenoid_center),
            "L": r3(self.L), "A": r3(self.A), "S": r3(self.S),
            "shaft_axis": r3(self.shaft_axis), "shaft_axis_reliable": self.shaft_ok,
            "anterior_sign_votes": {k: round(float(v), 2) for k, v in self.a_sign_votes.items()},
            "glenoid_face_extent_mm": {k: round(float(v), 1) for k, v in self.face_extent.items()},
            "flags": self.flags,
        }

    def text_for_prompt(self) -> str:
        """Orientation block for the agent, in WORKSPACE axes (ws axis = 2 - nib axis)."""
        ax = sorted(self.axis_semantics(), key=lambda d: d["ws_axis"])
        lines = [
            f"Shoulder side: {self.side_true.upper()}"
            + (" (file is stored as a mirror image along the stack; ignore the affine, use the directions below)"
               if self.mirrored else ""),
            f"Acquisition: {self.plane_type()}.",
            "Directions of INCREASING index, derived from the bones themselves (not from the affine):",
        ]
        for d in ax:
            lines.append(f"- ws axis{d['ws_axis']} (size {d['size']}, {d['spacing_mm']} mm): {d['increasing_index_goes']}")
        return "\n".join(lines)


# ------------------------------------------------------------------------------------------------
def _column_bins(l: np.ndarray, a: np.ndarray, b: float) -> Tuple[np.ndarray, np.ndarray]:
    return np.floor(l / b).astype(np.int64), np.floor(a / b).astype(np.int64)


class ColumnMap:
    """Top / bottom height of a bone in every (l, a) column of the frame (for 'above / below' tests)."""

    def __init__(self, las: np.ndarray, bin_mm: float, dilate: int = 1):
        self.b = bin_mm
        bl, ba = _column_bins(las[:, 0], las[:, 1], bin_mm)
        self.l0, self.a0 = int(bl.min()) - dilate - 1, int(ba.min()) - dilate - 1
        nl, na = int(bl.max()) - self.l0 + dilate + 2, int(ba.max()) - self.a0 + dilate + 2
        top = np.full((nl, na), -np.inf)
        bot = np.full((nl, na), np.inf)
        np.maximum.at(top, (bl - self.l0, ba - self.a0), las[:, 2])
        np.minimum.at(bot, (bl - self.l0, ba - self.a0), las[:, 2])
        if dilate:
            fp = np.ones((2 * dilate + 1, 2 * dilate + 1))
            top = ndi.maximum_filter(top, footprint=fp, mode="constant", cval=-np.inf)
            bot = ndi.minimum_filter(bot, footprint=fp, mode="constant", cval=np.inf)
        self.top, self.bot = top, bot

    def lookup(self, las: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        bl, ba = _column_bins(las[:, 0], las[:, 1], self.b)
        i, j = bl - self.l0, ba - self.a0
        ok = (i >= 0) & (i < self.top.shape[0]) & (j >= 0) & (j < self.top.shape[1])
        top = np.full(len(las), -np.inf)
        bot = np.full(len(las), np.inf)
        top[ok] = self.top[i[ok], j[ok]]
        bot[ok] = self.bot[i[ok], j[ok]]
        return top, bot


def build_frame(bones: np.ndarray, affine: np.ndarray, zooms) -> Frame:
    zooms = tuple(float(z) for z in zooms[:3])
    flags: List[str] = []
    hum = bones == HUM
    scap = bones == SCAP
    clav = bones == CLAV
    for nm, m in (("humerus", hum), ("scapula", scap), ("clavicle", clav)):
        if not m.any():
            raise ValueError(f"parent {nm} mask is empty")

    # ---- humeral head: largest inscribed sphere of the humerus --------------------------------
    edt = ndi.distance_transform_edt(hum, sampling=zooms)
    r_h = float(edt.max())
    c_idx = np.array(np.unravel_index(int(np.argmax(edt)), edt.shape), dtype=float)
    # average the plateau of near-maximal voxels (stable centre on thick slices)
    plateau = np.argwhere(edt >= r_h - 0.5 * min(zooms))
    c_idx = plateau.mean(axis=0)
    c_h = phys_of(c_idx[None, :], affine)[0]

    hum_idx = np.argwhere(hum)
    hum_p = phys_of(hum_idx, affine)

    # ---- shaft axis (distal -> proximal) ------------------------------------------------------
    # 1st guess: humerus centroid -> head centre. Then the part of the humerus below the head is
    # isolated along that guess; if it is a real shaft segment (elongated) a line is fitted to it,
    # otherwise the axis is "centre of the sub-capital part -> head centre".
    hc = hum_p.mean(axis=0)
    u = unit(c_h - hc)
    shaft_ok = False
    for _ in range(2):
        t = (hum_p - c_h) @ u
        sub = hum_p[t < -1.15 * r_h]
        if len(sub) < 200:
            break
        sc = sub.mean(axis=0)
        length = float(np.ptp((sub - sc) @ u))
        perp = (sub - sc) - np.outer((sub - sc) @ u, u)
        width = 4.0 * float(np.sqrt((perp ** 2).sum(axis=1).mean() / 2.0))      # ~ diameter
        u_new = unit(c_h - sc)
        if length >= 1.2 * width and length >= 25.0:
            _, _, vt = np.linalg.svd(sub[:: max(1, len(sub) // 40000)] - sc, full_matrices=False)
            u_fit = vt[0] if vt[0] @ u_new > 0 else -vt[0]
            if u_fit @ u_new > 0.9:                      # a fitted line must agree with the coarse axis
                u_new = unit(u_fit)
                shaft_ok = True
        u = u_new
    if not shaft_ok:
        flags.append("shaft_short_in_fov:axis_from_subcapital_centroid")

    # ---- glenoid face: scapular surface facing the head around the head's equator --------------
    scap_idx = np.argwhere(scap)
    scap_p = phys_of(scap_idx, affine)
    v = scap_p - c_h
    d = np.linalg.norm(v, axis=1)
    cos_u = (v @ u) / np.maximum(d, 1e-6)
    equator = np.abs(cos_u) <= 0.70                       # excludes the acromial roof above the head
    if equator.sum() < 30:
        raise ValueError("glenoid face not found: no scapula around the humeral head")
    d_ref = float(np.percentile(d[equator], 1.0))         # closest scapular bone = articular surface
    if d_ref - r_h > 14.0:
        flags.append(f"glenoid_far_from_head({d_ref - r_h:.0f}mm)")
    cand = equator & (d <= d_ref + 8.0)
    m = np.zeros(bones.shape, bool)
    ci = scap_idx[cand]
    m[ci[:, 0], ci[:, 1], ci[:, 2]] = True
    lab, n = ndi.label(ndi.binary_dilation(m, np.ones((3, 3, 3), bool)))
    lab = lab * m
    sizes = np.bincount(lab.ravel())[1:]
    face_mask = lab == (1 + int(np.argmax(sizes)))
    face_idx = np.argwhere(face_mask)
    face_p = phys_of(face_idx, affine)
    g = face_p.mean(axis=0)

    L = c_h - g
    L = unit(L - (L @ u) * u)
    S = u.copy()
    A0 = np.cross(S, L)                     # anterior for a RIGHT shoulder

    # ---- anterior sign: where the scapula is under the clavicle vs where it roofs the head -----
    tmp = Frame(affine, bones.shape, zooms, c_h, r_h, u, shaft_ok, g, L, A0, S, "?", "?", None)
    las_s = tmp.las(scap_p)
    las_h = tmp.las(hum_p)
    clav_p = phys_of(np.argwhere(clav), affine)
    las_c = tmp.las(clav_p)
    b = max(max(zooms) + 0.5, 2.0)
    top_h, _ = ColumnMap(las_h, b, dilate=1).lookup(las_s)
    _, bot_c = ColumnMap(las_c, b, dilate=1).lookup(las_s)
    roof = las_s[:, 2] > top_h                         # scapula above the humerus top in its column
    roof &= np.isfinite(top_h)
    under = (las_s[:, 2] < bot_c) & np.isfinite(bot_c) & ~roof
    s_sup = float(np.percentile(tmp.las(face_p)[:, 2], 97))
    under &= las_s[:, 2] > s_sup                        # only the part above the glenoid (coracoid side)
    votes: Dict[str, float] = {}
    if roof.sum() > 50 and under.sum() > 50:
        votes["under_clavicle_minus_roof_mm"] = float(las_s[under, 1].mean() - las_s[roof, 1].mean())
    if roof.sum() > 50:
        votes["clavicle_minus_roof_mm"] = float(las_c[:, 1].mean() - las_s[roof, 1].mean())
    votes["clavicle_minus_glenoid_mm"] = float(las_c[:, 1].mean())
    key = "under_clavicle_minus_roof_mm" if "under_clavicle_minus_roof_mm" in votes else (
        "clavicle_minus_roof_mm" if "clavicle_minus_roof_mm" in votes else "clavicle_minus_glenoid_mm")
    sign = 1.0 if votes[key] >= 0 else -1.0
    if abs(votes[key]) < 5.0:
        flags.append(f"anterior_sign_weak({key}={votes[key]:.1f}mm)")
    signs = {np.sign(x) for x in votes.values() if abs(x) >= 5.0}
    if len(signs) > 1:
        flags.append("anterior_sign_votes_disagree")
    A = sign * A0
    votes = {k: sign * x for k, x in votes.items()}      # express in the final frame (positive = consistent)

    side_app = "right" if sign > 0 else "left"
    x_joint = float(0.5 * (c_h[0] + g[0]))
    side_hdr = "right" if x_joint > 40 else ("left" if x_joint < -40 else "unknown")
    mirrored = None if side_hdr == "unknown" else (side_hdr != side_app)
    if side_hdr == "unknown":
        flags.append(f"header_side_unknown(joint_x={x_joint:.0f}mm)")
    if mirrored:
        flags.append("header_stack_mirrored")

    fr = Frame(affine, tuple(int(x) for x in bones.shape), zooms, c_h, r_h, u, shaft_ok, g, L, A, S,
               side_app, side_hdr, mirrored, votes, flags)
    fl = fr.las(face_p)
    fr.face_extent = {
        "s_sup": float(np.percentile(fl[:, 2], 97)), "s_inf": float(np.percentile(fl[:, 2], 3)),
        "a_ant": float(np.percentile(fl[:, 1], 97)), "a_post": float(np.percentile(fl[:, 1], 3)),
        "l_med": float(np.percentile(fl[:, 0], 3)), "l_lat": float(np.percentile(fl[:, 0], 97)),
        "n_vox": float(len(fl)),
    }
    fr._face_mask = face_mask                            # type: ignore[attr-defined]
    return fr


def frame_from_files(image_or_mask_path: Path, bones_path: Path) -> Tuple[Frame, np.ndarray, Any]:
    bimg = nib.load(str(bones_path))
    bones = np.asarray(bimg.dataobj).astype(np.uint8)
    fr = build_frame(bones, bimg.affine, bimg.header.get_zooms()[:3])
    return fr, bones, bimg


if __name__ == "__main__":
    fr, _, _ = frame_from_files(Path(sys.argv[1]), Path(sys.argv[2]))
    rep = fr.report()
    if len(sys.argv) > 3:
        Path(sys.argv[3]).write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    print(fr.text_for_prompt())
