"""Automatic rule and geometry checks. Produces a readable report; does not edit the mask."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

from .cutoffs import CLASS_IDS, geometry_report, overlap_matrix
from .geometry_io import plane_token
from .schemas import (
    BONES5_LABELS,
    CONSENSUS_LABELS,
    FRAGMENT_PARENT,
    MASTER_LABELS,
    WHOLE_BONE_UNIONS,
    allowed_values,
    load_schema,
)

SCHEMA_ALIASES = {
    "consensus15": "consensus15",
    "shoulder_task05_consensus_15": "consensus15",
    "bones5": "bones5",
    "shoulder_bones5_v3_1": "bones5",
    "merged20": "merged20",
    "master20": "merged20",
    "shoulder_master_v1": "merged20",
    "shoulder_atlas_task05_merged": "merged20",
}

S26 = np.ones((3, 3, 3), bool)
MASTER_LABELS_BY_ID = {value: name for name, value in MASTER_LABELS.items()}


def _components(mask: np.ndarray) -> int:
    if not mask.any():
        return 0
    return int(ndi.label(mask, structure=S26)[1])


def _centroid(mask: np.ndarray) -> np.ndarray | None:
    pts = np.argwhere(mask)
    if pts.size == 0:
        return None
    return pts.mean(axis=0)


def detect_schema(values: set[int]) -> str:
    nonzero = {v for v in values if v}
    if nonzero and nonzero <= set(BONES5_LABELS.values()) and max(nonzero) <= 5:
        return "bones5"
    if nonzero and max(nonzero) <= 15:
        return "consensus15"
    if nonzero and max(nonzero) <= 20:
        return "merged20"
    return "unknown"


def schema_from_sidecar(label_path: Path) -> str | None:
    """A master mask with empty fragments looks like the legacy 15-label map.

    Provenance or a split report next to the mask names the schema that was written.
    """
    folder = Path(label_path).parent
    for name in ("provenance.json", "split_report.json"):
        path = folder / name
        if not path.is_file():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        schema = data.get("schema")
        schema_id = schema.get("id") if isinstance(schema, dict) else schema
        if schema_id in SCHEMA_ALIASES:
            return SCHEMA_ALIASES[schema_id]
    return None


def check_segmentation(
    label_path: Path,
    image_path: Path | None = None,
    schema_id: str | None = None,
) -> dict[str, Any]:
    label_img = nib.load(str(label_path))
    labels = np.rint(np.asarray(label_img.dataobj)).astype(np.int32)
    if labels.ndim > 3:
        labels = labels[..., 0]
    present = set(int(v) for v in np.unique(labels))
    if schema_id:
        schema_kind = SCHEMA_ALIASES.get(schema_id, schema_id)
    else:
        schema_kind = schema_from_sidecar(label_path) or detect_schema(present)
    findings: list[dict[str, Any]] = []

    def add(rule: str, severity: str, message: str, **extra):
        findings.append({"rule": rule, "severity": severity, "message": message, **extra})

    geom = geometry_report(label_img.affine, labels.shape[:3])
    if geom["warnings"]:
        for warning in geom["warnings"]:
            add("geometry_orientation", "WARN", warning)
    else:
        add("geometry_orientation", "PASS", f"orientation {geom['axcodes']}, spacing {geom['spacing_mm']}")

    qform, qcode = label_img.header.get_qform(coded=True)
    sform, scode = label_img.header.get_sform(coded=True)
    if qcode and scode and qform is not None and sform is not None:
        diff = float(np.abs(qform - sform).max())
        if diff > 1e-3:
            add("qform_sform", "FAIL", f"qform and sform differ by {diff:.4g}")
        else:
            add("qform_sform", "PASS", "qform and sform agree")

    if image_path is not None:
        image = nib.load(str(image_path))
        if image.shape[:3] != labels.shape[:3]:
            add("shape_match", "FAIL", f"mask shape {labels.shape[:3]} != image shape {image.shape[:3]}")
        elif not np.allclose(image.affine, label_img.affine, atol=1e-3):
            add("affine_match", "FAIL", "mask affine does not match the image affine")
        else:
            add("geometry_match", "PASS", "mask and image share shape and affine")
        add("plane", "PASS", f"acquisition plane token {plane_token(image)}")

    if schema_kind == "consensus15":
        allowed = set(CONSENSUS_LABELS.values())
        schema = load_schema("shoulder_task05_consensus_15")
    elif schema_kind == "bones5":
        allowed = set(BONES5_LABELS.values())
        schema = load_schema("shoulder_bones5_v3_1")
    elif schema_kind == "merged20":
        schema = load_schema("shoulder_master_v1")
        allowed = allowed_values(schema)
    else:
        allowed = present
        schema = {"schema_id": "unknown"}
        add("label_schema", "FAIL", f"label values {sorted(present)} do not match a known schema")

    unknown = sorted(present - allowed)
    if unknown:
        add("label_values", "FAIL", f"unexpected label values {unknown}", allowed=sorted(allowed))
    else:
        add("label_values", "PASS", f"labels are within schema {schema.get('schema_id', schema_kind)}")

    if not np.equal(labels, np.rint(labels)).all() or (labels < 0).any():
        add("label_dtype", "FAIL", "mask contains negative or non-integer labels")

    # Consensus bones: humerus and clavicle should be one dominant component after voting,
    # but this check only reports; scapula may be multi-component inside a shoulder FOV.
    if schema_kind in ("consensus15", "merged20"):
        humerus_ids = WHOLE_BONE_UNIONS["humerus"] if schema_kind == "merged20" else (1,)
        clavicle_ids = WHOLE_BONE_UNIONS["clavicle"] if schema_kind == "merged20" else (3,)
        scapula_ids = WHOLE_BONE_UNIONS["scapula"] if schema_kind == "merged20" else (2,)
        for name, ids, expect_single in (
            ("humerus", humerus_ids, True),
            ("clavicle", clavicle_ids, True),
            ("scapula", scapula_ids, False),
        ):
            mask = np.isin(labels, ids)
            ncc = _components(mask)
            if not mask.any():
                add(f"bone_{name}_present", "WARN", f"{name} is absent")
            elif expect_single and ncc > 1:
                add(f"bone_{name}_components", "WARN", f"{name} has {ncc} connected components")
            else:
                add(f"bone_{name}_components", "PASS", f"{name}: {int(mask.sum())} voxels, {ncc} component(s)")

        # Bone-bone contact is expected at joints only as adjacency, not as shared labels.
        # Multilabel maps cannot overlap by construction; report adjacency volume as info.
        hum = np.isin(labels, humerus_ids)
        scap = np.isin(labels, scapula_ids)
        clav = np.isin(labels, clavicle_ids)
        for a_name, a, b_name, b in (("humerus", hum, "scapula", scap), ("clavicle", clav, "scapula", scap), ("humerus", hum, "clavicle", clav)):
            contact = int((a & ndi.binary_dilation(b, S26)).sum())
            if contact:
                add("bone_adjacency", "PASS", f"{a_name} touches {b_name} at {contact} voxels (joint contact is expected)")

    if schema_kind == "merged20":
        for fragment, parents in FRAGMENT_PARENT.items():
            frag = labels == fragment
            if not frag.any():
                continue
            parent = np.isin(labels, parents)
            # Fragment voxels replace parent voxels, so the fragment itself is the parent tissue.
            # A fragment outside the union of its parent labels is a rule violation.
            outside = int((frag & ~parent).sum())
            if outside:
                add("fragment_outside_parent", "FAIL", f"label {fragment} has {outside} voxels outside its parent bone")
            else:
                add("fragment_inside_parent", "PASS", f"label {fragment} lies inside its parent bone union")
        missing = [MASTER_LABELS_BY_ID[frag] for frag in FRAGMENT_PARENT if not (labels == frag).any()]
        if missing:
            add(
                "cutoff_planes",
                "WARN",
                "unresolved or empty fragments stay empty and are not invented: " + ", ".join(missing),
            )
        else:
            add("cutoff_planes", "PASS", "fragments 16-20 are present; expert review of the cutoffs is still required")
        remapped = labels.copy()
        remapped[labels == 16] = 1
        remapped[labels == 19] = 4
        remapped[labels == 20] = 5
        _check_acromion_coracoid(remapped, findings)

    if schema_kind == "bones5":
        masks = {name: labels == class_id for name, class_id in CLASS_IDS.items()}
        overlaps = overlap_matrix(masks)
        if overlaps:
            add("class_overlap", "FAIL", f"overlapping classes: {overlaps}")
        else:
            add("class_overlap", "PASS", "five bone classes do not overlap")
        _check_acromion_coracoid(labels, findings)
        for name, class_id in CLASS_IDS.items():
            if not (labels == class_id).any():
                add("bones5_absent", "WARN", f"{name} is absent; confirm truncated / not_assessable / absent")
        add(
            "cutoff_planes",
            "WARN",
            "cutoff planes H/G/A/C/M are unresolved until an expert sets them; volumes stay partial",
        )

    if schema_kind == "consensus15":
        for name, value in CONSENSUS_LABELS.items():
            if name == "background":
                continue
            if not (labels == value).any():
                add("structure_absent", "WARN", f"{name} ({value}) is absent on this series")

    severity_rank = {"FAIL": 2, "WARN": 1, "PASS": 0}
    worst = "PASS"
    for item in findings:
        if severity_rank[item["severity"]] > severity_rank[worst]:
            worst = item["severity"]

    report = {
        "label_path": str(label_path),
        "image_path": str(image_path) if image_path else None,
        "schema": schema_kind,
        "labels_present": sorted(v for v in present if v),
        "geometry": geom,
        "study_qc": worst,
        "expert_verified": False,
        "note": "AI or imported mask. This report lists rule checks; it is not expert acceptance.",
        "findings": findings,
    }
    return report


def _check_acromion_coracoid(labels: np.ndarray, findings: list) -> None:
    """Heuristic swap check for the 5-bone schema (acromion=4, coracoid=5).

    Acromion should sit as a roof over the humeral-head class; coracoid should not.
    This is a screening flag, not an automatic repair.
    """
    acr = labels == 4
    cor = labels == 5
    hum = labels == 1
    if not (acr.any() and cor.any() and hum.any()):
        return
    # Use the axis with the largest humerus extent as a proxy vertical axis.
    pts = np.argwhere(hum)
    extent = pts.max(0) - pts.min(0)
    vert = int(np.argmax(extent))
    hum_c = _centroid(hum)
    acr_c = _centroid(acr)
    cor_c = _centroid(cor)
    if hum_c is None or acr_c is None or cor_c is None:
        return
    # In index space the sign is unknown; compare which fragment is closer to the humeral head
    # along the vertical axis and whether the acromion centroid is on the head side.
    acr_sep = abs(float(acr_c[vert] - hum_c[vert]))
    cor_sep = abs(float(cor_c[vert] - hum_c[vert]))
    # Also compare overlap of dilated humerus with each fragment.
    hum_d = ndi.binary_dilation(hum, S26)
    acr_touch = float((acr & hum_d).sum()) / max(int(acr.sum()), 1)
    cor_touch = float((cor & hum_d).sum()) / max(int(cor.sum()), 1)
    if cor_touch > acr_touch + 0.15 and cor_sep < acr_sep:
        findings.append(
            {
                "rule": "acromion_coracoid_swap",
                "severity": "WARN",
                "message": (
                    "coracoid is closer to / more overlapping the humeral-head class than acromion; "
                    "possible acromion/coracoid swap — expert review required"
                ),
                "acromion_touch": round(acr_touch, 3),
                "coracoid_touch": round(cor_touch, 3),
            }
        )
    else:
        findings.append(
            {
                "rule": "acromion_coracoid_swap",
                "severity": "PASS",
                "message": "acromion/coracoid positions are consistent with the screening heuristic",
            }
        )


def format_report(report: dict[str, Any]) -> str:
    lines = [
        f"QC: {report['study_qc']}",
        f"Schema: {report['schema']}",
        f"Labels present: {report['labels_present']}",
        "Outputs are not expert-verified.",
        "",
    ]
    for item in report["findings"]:
        lines.append(f"[{item['severity']}] {item['rule']}: {item['message']}")
    return "\n".join(lines) + "\n"


def write_report(report: dict[str, Any], json_path: Path, text_path: Path | None = None) -> None:
    json_path = Path(json_path)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if text_path is not None:
        Path(text_path).write_text(format_report(report), encoding="utf-8")
