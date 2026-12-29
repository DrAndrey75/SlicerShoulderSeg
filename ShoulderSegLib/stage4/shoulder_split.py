# PROTOCOL v3.1 NOTE (2026-12-13): the head-radius planes below produce ONLY initial geometry SEEDS for the agent.
# They are NOT the v3.1 boundaries. Final cut = protocol v3.1 planes H/G/A(=A_spine_transition)/C(C_two_point_axis)/M(M_morph)
# applied by Resources/Protocol/scripts/geometry_and_cutoffs.py (cut ... planes.yaml).
# Trial variants C_3pt / M_10mm are computed separately for the pilot. lateral_clavicle seed != final M limit.
#!/usr/bin/env python3
"""shoulder_split — deterministic split of the parent bones into the 5 project structures.

Everything is decided in the anatomical frame of `shoulder_frame` (l = lateral, a = anterior,
s = superior, mm, origin = centre of the glenoid face, scale = humeral head radius r), so the same
rules work for coronal / sagittal / axial / oblique stacks and for mirrored files.

Project cutting planes (the [PROJ] planes H / G / A / C of the manual, made operational):

  H  surgical neck : plane perpendicular to the humeral shaft axis, 1.5 r below the head centre
  N  scapular neck : plane perpendicular to L, 0.6 r medial to the glenoid face centre.
                     It is the common medial limit of glenoid (G), acromion (A) and coracoid (C);
                     bone medial to it is scapular body / spine and stays unlabelled.
  lateral to N the scapula is divided by the glenoid itself:
     glenoid  = bone within the antero-posterior and supero-inferior span of the articular face
     above / in front of / behind that block the bone forms two separate bodies:
     coracoid = the body under the clavicle (anterior),
     acromion = the body roofing the humeral head and continuing into the spine (posterior).
  The two processes are told apart by connected components + "roof over the humerus / under the
  clavicle" + antero-posterior position; they are never told apart by header directions.

Outputs a label map: 1 head, 2 glenoid, 3 lateral clavicle, 4 acromion, 5 coracoid,
6 scapula remainder (body / spine / inferior neck), 7 humeral shaft remainder.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy import ndimage as ndi

from .shoulder_frame import CLAV, HUM, SCAP, ColumnMap, Frame, phys_of

HEAD, GLEN, LCLAV, ACR, COR, REST_SCAP, REST_HUM = 1, 2, 3, 4, 5, 6, 7
NAMES = {HEAD: "humeral_head_to_surgical_neck", GLEN: "glenoid", LCLAV: "lateral_clavicle",
         ACR: "acromion", COR: "coracoid", REST_SCAP: "rest_scapula", REST_HUM: "rest_humerus_shaft"}
S26 = np.ones((3, 3, 3), bool)


@dataclass
class SplitParams:
    """All distances in units of the humeral head radius r (r ~ 20 mm for an adult).

    G / A / C of the atlas are NOT the same medial plane:
      G (glenoid)   — medial at neck_plane (N)
      C (coracoid)  — root may sit slightly medial to N; tip is always lateral
      A (acromion)  — base continues into the spine, so A_med is more medial than N
    """
    surgical_neck_below_head_centre: float = 1.50     # H seed only (v3.1: H_surgical_neck by landmarks)
    neck_plane_medial_to_face: float = 0.60           # G seed only (v3.1: G_neck_transition)
    acromion_medial_to_face: float = 1.50             # A seed only (v3.1: A_spine_transition, sole standard)
    coracoid_medial_to_face: float = 0.80             # C seed only (v3.1: C_two_point_axis; trial C_3pt)
    glenoid_ap_margin: float = 0.10                   # beyond the anterior / posterior rim
    glenoid_sup_margin: float = 0.15                  # above the superior rim
    glenoid_inf_margin: float = 0.20                  # below the inferior rim
    coracoid_below_sup_rim: float = 0.55              # coracoid root may descend in front of the anterior rim
    acromion_below_sup_rim: float = 1.00              # acromial plate sits lower than the superior rim on oblique stacks
    min_piece_mm3: float = 60.0                       # smaller isolated pieces are not a structure


def _components(mask: np.ndarray) -> Tuple[np.ndarray, int]:
    return ndi.label(mask, structure=S26)


def split_parents(bones: np.ndarray, fr: Frame, params: SplitParams | None = None) -> Tuple[np.ndarray, Dict[str, Any]]:
    p = params or SplitParams()
    r = fr.head_radius
    vox_mm3 = float(np.prod(fr.zooms))
    out = np.zeros(bones.shape, np.uint8)
    rep: Dict[str, Any] = {"params": asdict(p), "head_radius_mm": round(r, 1), "planes": {}, "flags": [], "pieces": []}

    # ---------------- humerus: plane H -----------------------------------------------------------
    hum_idx = np.argwhere(bones == HUM)
    t = (phys_of(hum_idx, fr.affine) - fr.head_center) @ fr.shaft_axis
    t_H = -p.surgical_neck_below_head_centre * r
    above = t >= t_H
    m = np.zeros(bones.shape, bool)
    m[tuple(hum_idx[above].T)] = True
    lab, n = _components(m)
    if n > 1:                                             # keep the body that contains the head centre
        sizes = np.bincount(lab.ravel())[1:]
        m = lab == (1 + int(np.argmax(sizes)))
    out[m] = HEAD
    out[(bones == HUM) & ~m] = REST_HUM
    rep["planes"]["H"] = {
        "point_mm": [round(float(x), 1) for x in (fr.head_center + t_H * fr.shaft_axis)],
        "normal": [round(float(x), 3) for x in fr.shaft_axis], "retained_side": "proximal (+normal)",
        "definition": f"perpendicular to the humeral shaft axis, {p.surgical_neck_below_head_centre:.2f} r below the head centre",
        "shaft_visible_below_plane_mm": round(float(t_H - t.min()), 1),
    }
    if t.min() > t_H:
        rep["flags"].append("humerus_truncated_above_surgical_neck")

    # ---------------- clavicle: whole visible bone -----------------------------------------------
    out[bones == CLAV] = LCLAV

    # ---------------- scapula --------------------------------------------------------------------
    # Order: glenoid (locks the fossa) → coracoid (anterior hook only) → acromion (roof + base) → rest.
    # Coracoid must never keep posterior / glenoid-face voxels. Acromion may extend medial of N into A.
    scap_idx = np.argwhere(bones == SCAP)
    las = fr.las_of_voxels(scap_idx)
    l, a, s = las[:, 0], las[:, 1], las[:, 2]
    fe = fr.face_extent
    l_G = -p.neck_plane_medial_to_face * r
    l_C = -p.coracoid_medial_to_face * r
    l_A = -p.acromion_medial_to_face * r
    a_lo = fe["a_post"] - p.glenoid_ap_margin * r
    a_hi = fe["a_ant"] + p.glenoid_ap_margin * r
    s_lo = fe["s_inf"] - p.glenoid_inf_margin * r
    s_hi = fe["s_sup"] + p.glenoid_sup_margin * r
    s_cor_floor = fe["s_sup"] - p.coracoid_below_sup_rim * r
    s_acr_floor = fe["s_sup"] - p.acromion_below_sup_rim * r

    def plane_rec(name, point, normal, note):
        return {
            "point_mm": [round(float(x), 1) for x in point],
            "normal": [round(float(x), 3) for x in normal],
            "retained_side": "fragment (+normal)",
            "definition": note,
        }

    # Seed records use distinct axes. The nested lateral offsets above stay local
    # hints for the stage-4 mask only; they are not the exported G/A/C planes.
    try:
        from ..scapula_fragments import estimate_scapula_planes

        distinct = estimate_scapula_planes(bones, fr.affine)
    except Exception:
        distinct = {}
    if "G" in distinct:
        rep["planes"]["G"] = plane_rec("G", distinct["G"]["point_mm"], distinct["G"]["normal"], "glenoid neck across the glenoid normal")
    else:
        rep["planes"]["G"] = plane_rec("G", fr.glenoid_center + l_G * fr.L, fr.L, f"glenoid medial = {p.neck_plane_medial_to_face:.2f} r medial to face")
    if "C" in distinct:
        rep["planes"]["C"] = plane_rec("C", distinct["C"]["point_mm"], distinct["C"]["normal"], "coracoid base across the coracoid axis")
    else:
        rep["planes"]["C"] = plane_rec("C", fr.glenoid_center + l_C * fr.L, fr.A, "coracoid fallback across the anterior axis")
    if "A" in distinct:
        rep["planes"]["A"] = plane_rec("A", distinct["A"]["point_mm"], distinct["A"]["normal"], "acromion base across the scapular spine axis")
    else:
        rep["planes"]["A"] = plane_rec("A", fr.glenoid_center + l_A * fr.L, fr.L, f"acromion medial (plate→spine) = {p.acromion_medial_to_face:.2f} r medial to face")
    rep["glenoid_block_mm"] = {"a": [round(a_lo, 1), round(a_hi, 1)], "s": [round(s_lo, 1), round(s_hi, 1)], "l_min": round(l_G, 1)}

    def to_mask(sel: np.ndarray) -> np.ndarray:
        mm = np.zeros(bones.shape, bool)
        mm[tuple(scap_idx[sel].T)] = True
        return mm

    # --- glenoid: articular block, locked first --------------------------------------------------
    glen_sel = (l >= l_G) & (a >= a_lo) & (a <= a_hi) & (s >= s_lo) & (s <= s_hi)
    gm = to_mask(glen_sel)
    lab, n = _components(gm)
    if n > 1:
        face = getattr(fr, "_face_mask")
        counts = np.bincount(lab[face], minlength=n + 1)[1:]
        keep = 1 + int(np.argmax(counts)) if counts.sum() else 1 + int(np.argmax(np.bincount(lab.ravel())[1:]))
        gm = lab == keep
    out[gm] = GLEN

    # roof / under-clavicle features (same columns as the frame)
    b = max(max(fr.zooms) + 0.5, 2.0)
    hum_las = fr.las_of_voxels(hum_idx)
    clav_las = fr.las_of_voxels(np.argwhere(bones == CLAV))
    top_h, _ = ColumnMap(hum_las, b, dilate=1).lookup(las)
    _, bot_c = ColumnMap(clav_las, b, dilate=1).lookup(las)
    roof_v = np.isfinite(top_h) & (s > top_h)
    under_v = np.isfinite(bot_c) & (s < bot_c) & ~roof_v
    roof_img = to_mask(roof_v)
    under_img = to_mask(under_v)
    a_img = np.zeros(bones.shape, np.float32)
    a_img[tuple(scap_idx.T)] = a
    free = (bones == SCAP) & ~gm

    # --- coracoid: ANTERIOR hook only; never posterior, never glenoid fossa ----------------------
    cor_sel = (l >= l_C) & (a > a_hi) & (s >= s_cor_floor)
    cm0 = to_mask(cor_sel) & free
    # drop any voxel that still sits on the articular face (safety)
    face = getattr(fr, "_face_mask", None)
    if face is not None:
        cm0 = cm0 & ~face
    lab, n = _components(cm0)
    cor_mask = np.zeros(bones.shape, bool)
    cor_pieces = []
    for k in range(1, n + 1):
        m = lab == k
        nv = int(m.sum())
        mm3 = nv * vox_mm3
        if mm3 < p.min_piece_mm3:
            continue
        score = float(roof_img[m].mean()) - float(under_img[m].mean())
        a_c = float(a_img[m].mean())
        # keep only under-clavicle / clearly anterior pieces
        if a_c < 0.2 * r and score >= 0:
            continue
        cor_mask |= m
        cor_pieces.append({"label": "coracoid", "why": "anterior_hook", "mm3": round(mm3, 0),
                           "a_centroid_mm": round(a_c, 1), "roof": round(float(roof_img[m].mean()), 2),
                           "under_clavicle": round(float(under_img[m].mean()), 2)})
    if cor_mask.any():
        # one body: keep the largest CC (tip+bend+root); drop islands
        lab, n = _components(cor_mask)
        sizes = np.bincount(lab.ravel())[1:]
        cor_mask = lab == (1 + int(np.argmax(sizes)))
        out[cor_mask] = COR
        free = free & ~cor_mask
    else:
        rep["flags"].append("coracoid_not_found")
    rep["pieces"].extend(cor_pieces)

    # --- acromion: roof over head + posterior plate/base to A; NOT the coracoid ------------------
    acr_sel = (
        ((l >= l_A) & (a < a_lo) & (s >= s_acr_floor))          # posterior plate / base / lateral spine
        | ((l >= l_A) & (s > s_hi) & (a <= a_hi))               # supra-glenoid mid/posterior roof
        | ((l >= l_A) & roof_v & (a <= 0.3 * r))                # roof-over-humerus remnant
    )
    acr_seed = to_mask(acr_sel) & free
    lab, n = _components(acr_seed)
    acr_mask = np.zeros(bones.shape, bool)
    for k in range(1, n + 1):
        m = lab == k
        mm3 = int(m.sum()) * vox_mm3
        if mm3 < p.min_piece_mm3:
            continue
        a_c = float(a_img[m].mean())
        score = float(roof_img[m].mean()) - float(under_img[m].mean())
        # reject anything that is clearly the anterior hook
        if a_c > 0.4 * r and score < 0:
            continue
        acr_mask |= m
        rep["pieces"].append({"label": "acromion", "why": "posterior_roof_or_plate", "mm3": round(mm3, 0),
                              "a_centroid_mm": round(a_c, 1), "roof": round(float(roof_img[m].mean()), 2),
                              "under_clavicle": round(float(under_img[m].mean()), 2)})
    if acr_mask.any():
        # absorb free scapula voxels that touch the seed and are still on the acromial side
        acr_elig = to_mask((l >= l_A) & (a <= a_hi) & (s >= s_acr_floor))
        grown = ndi.binary_dilation(acr_mask, S26, iterations=2) & free & acr_elig
        lab, n = _components(acr_mask | grown)
        # keep components that intersect the original seed
        keep = np.zeros(bones.shape, bool)
        for k in range(1, n + 1):
            m = lab == k
            if (m & acr_mask).any():
                keep |= m
        acr_mask = keep
        out[acr_mask] = ACR
        free = free & ~acr_mask
    else:
        rep["flags"].append("acromion_not_found")

    out[(bones == SCAP) & (out == 0)] = REST_SCAP

    for lab_id in (GLEN, ACR, COR):
        if not (out == lab_id).any():
            if f"{NAMES[lab_id]}_not_found" not in rep["flags"]:
                rep["flags"].append(f"{NAMES[lab_id]}_not_found")
    rep["volumes_mm3"] = {NAMES[k]: round(float((out == k).sum()) * vox_mm3, 0) for k in NAMES}
    return out, rep
