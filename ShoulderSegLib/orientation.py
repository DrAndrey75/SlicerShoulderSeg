"""Exact orientation transforms. MRAnnotator Dataset002 requires LAS input.

Reorientation is a permutation and flip of axes (no interpolation). The
prediction is mapped back onto the original grid by the inverse transform.
"""
from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np


def axcodes(img: nib.Nifti1Image) -> str:
    return "".join(nib.aff2axcodes(img.affine))


def reorient_array(data: np.ndarray, affine: np.ndarray, target: tuple[str, str, str]):
    current = nib.orientations.io_orientation(affine)
    wanted = nib.orientations.axcodes2ornt(target)
    transform = nib.orientations.ornt_transform(current, wanted)
    moved = nib.orientations.apply_orientation(data, transform)
    new_affine = affine @ nib.orientations.inv_ornt_aff(transform, data.shape[:3])
    return moved, new_affine, transform


def to_las_image(img: nib.Nifti1Image, dtype=np.float32) -> tuple[nib.Nifti1Image, str]:
    data = np.asarray(img.dataobj, dtype=dtype)
    if data.ndim > 3:
        data = data[..., 0]
    moved, affine, _ = reorient_array(data, img.affine, ("L", "A", "S"))
    header = img.header.copy()
    header.set_data_dtype(dtype)
    out = nib.Nifti1Image(moved, affine, header)
    out.set_qform(affine, 1)
    out.set_sform(affine, 1)
    return out, axcodes(img)


def from_las_to_reference(pred: nib.Nifti1Image, ref: nib.Nifti1Image) -> nib.Nifti1Image:
    """Permute a label predicted on a LAS copy back onto the reference grid."""
    data = np.rint(np.asarray(pred.dataobj)).astype(np.uint8)
    if data.ndim > 3:
        data = data[..., 0]
    transform = nib.orientations.ornt_transform(
        nib.orientations.io_orientation(pred.affine),
        nib.orientations.io_orientation(ref.affine),
    )
    moved = nib.orientations.apply_orientation(data, transform)
    affine = pred.affine @ nib.orientations.inv_ornt_aff(transform, pred.shape[:3])
    if moved.shape[:3] != ref.shape[:3] or not np.allclose(affine, ref.affine, atol=1e-3):
        raise RuntimeError("LAS back-permutation does not match the input grid")
    header = ref.header.copy()
    header.set_data_dtype(np.uint8)
    header.set_slope_inter(1, 0)
    out = nib.Nifti1Image(moved.astype(np.uint8), ref.affine, header)
    qcode = int(ref.header["qform_code"]) or 1
    scode = int(ref.header["sform_code"]) or 1
    out.set_qform(ref.affine, qcode)
    out.set_sform(ref.affine, scode)
    return out


def save_nifti(img: nib.Nifti1Image, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(img, str(path))
    return path


def las_roundtrip_labels(label_img: nib.Nifti1Image) -> nib.Nifti1Image:
    """Send labels to LAS and back. Used by tests; values must be identical."""
    las, _ = to_las_image(label_img, dtype=np.float32)
    # Treat the LAS volume as a prediction and map it home.
    las_u8 = nib.Nifti1Image(np.rint(np.asarray(las.dataobj)).astype(np.uint8), las.affine, las.header)
    return from_las_to_reference(las_u8, label_img)
