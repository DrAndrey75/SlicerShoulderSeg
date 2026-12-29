"""NIfTI helpers: save label maps on a reference grid and resample by world coordinates."""
from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np


def to_grid(src: nib.Nifti1Image, ref: nib.Nifti1Image) -> np.ndarray:
    """Nearest-neighbour resample of a label map onto the reference grid (world coordinates).

    Copied from task05_build_consensus_v2.to_grid.
    """
    labels = np.rint(np.asarray(src.dataobj)).astype(np.int32)
    if labels.ndim > 3:
        labels = labels[..., 0]
    if labels.shape[:3] == ref.shape[:3] and np.allclose(src.affine, ref.affine, atol=1e-3):
        return labels
    matrix = np.linalg.inv(src.affine) @ ref.affine
    out = np.zeros(ref.shape[:3], np.int32)
    ii, jj = np.meshgrid(np.arange(ref.shape[0]), np.arange(ref.shape[1]), indexing="ij")
    for kz in range(ref.shape[2]):
        coords = np.stack([ii, jj, np.full_like(ii, kz)], -1).reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3]
        coords = np.floor(coords + 0.5 + 1e-3).astype(int)
        ok = np.all((coords >= 0) & (coords < np.array(labels.shape[:3])), axis=1)
        values = np.zeros(len(coords), np.int32)
        values[ok] = labels[coords[ok, 0], coords[ok, 1], coords[ok, 2]]
        out[:, :, kz] = values.reshape(ref.shape[0], ref.shape[1])
    return out


def save_label(ref: nib.Nifti1Image, data: np.ndarray, path: Path, descrip: str) -> None:
    header = ref.header.copy()
    header.set_data_dtype(np.uint8)
    header.set_slope_inter(1, 0)
    header["descrip"] = descrip.encode()[:79]
    img = nib.Nifti1Image(np.asarray(data).astype(np.uint8), ref.affine, header)
    img.set_qform(ref.affine, int(ref.header["qform_code"]) or 1)
    img.set_sform(ref.affine, int(ref.header["sform_code"]) or 1)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(img, str(path))
    check = nib.load(str(path))
    if check.shape[:3] != ref.shape[:3] or not np.allclose(check.affine, ref.affine, atol=1e-4):
        raise RuntimeError(f"geometry assert failed {path}")


def true_plane(img: nib.Nifti1Image):
    zooms = np.asarray(img.header.get_zooms()[:3], float)
    if zooms.max() / max(np.sort(zooms)[-2], 1e-6) < 1.3:
        return None, 0.0
    axis = int(np.argmax(zooms))
    direction = np.abs(img.affine[:3, axis]) / np.linalg.norm(img.affine[:3, axis])
    ordered = np.sort(direction)[::-1]
    name = ("sagittal", "coronal", "axial")[int(np.argmax(direction))]
    return name, float(ordered[0] - ordered[1])


def plane_token(img: nib.Nifti1Image) -> str:
    zooms = np.asarray(img.header.get_zooms()[:3], float)
    axis = int(np.argmax(zooms)) if zooms.max() / max(np.sort(zooms)[-2], 1e-6) >= 1.3 else 2
    direction = np.abs(img.affine[:3, axis]) / np.linalg.norm(img.affine[:3, axis])
    return ("Sag", "Cor", "Ax")[int(np.argmax(direction))]


def is_axial_for_musclemap(img: nib.Nifti1Image, case_name: str) -> bool:
    """MuscleMap runs only on axial series. Same rule as task05_build_consensus_v2."""
    import re

    zooms = np.asarray(img.header.get_zooms()[:3], float)
    axis = int(np.argmax(zooms))
    normal = np.abs(img.affine[:3, axis]) / np.linalg.norm(img.affine[:3, axis])
    tag = case_name.split("__", 1)[1] if "__" in case_name else case_name
    name_tok = next((tok for tok in tag.split("_") if tok in ("Ax", "Cor", "Sag", "Obl")), None)
    axial_geom = bool(zooms.max() / max(np.sort(zooms)[-2], 1e-6) >= 1.3 and normal[2] >= 0.7)
    if re.search(r"(?:^|_)(Cor|Sag|Obl)(?:_|$)", tag):
        return False
    return bool(axial_geom and name_tok in ("Ax", None))
