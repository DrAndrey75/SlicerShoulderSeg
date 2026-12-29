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
    from .datastore import refuse_write

    refuse_write(path)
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


def voxel_spacing(img: nib.Nifti1Image) -> np.ndarray:
    return np.linalg.norm(np.asarray(img.affine, float)[:3, :3], axis=0)


def slice_and_inplane_spacing(img: nib.Nifti1Image) -> tuple[float, float]:
    """Through-plane spacing and the geometric mean of the two in-plane spacings."""
    spacing = np.sort(voxel_spacing(img))
    inplane = float(np.sqrt(max(spacing[0], 1e-6) * max(spacing[1], 1e-6)))
    return float(spacing[2]), inplane


def index_to_ras(indices: np.ndarray, affine: np.ndarray) -> np.ndarray:
    indices = np.asarray(indices, float)
    affine = np.asarray(affine, float)
    return indices @ affine[:3, :3].T + affine[:3, 3]


def ras_to_index(points: np.ndarray, affine: np.ndarray) -> np.ndarray:
    points = np.asarray(points, float)
    affine = np.asarray(affine, float)
    return (points - affine[:3, 3]) @ np.linalg.inv(affine[:3, :3]).T


def points_inside_fov(points_ras: np.ndarray, shape, affine: np.ndarray, margin: float = 0.51) -> np.ndarray:
    """True where a RAS point falls inside the voxel grid, including a half-voxel margin."""
    index = ras_to_index(points_ras, affine)
    shape = np.asarray(shape[:3], float)
    return np.all((index >= -margin) & (index <= shape - 1.0 + margin), axis=1)


def apply_rigid(points: np.ndarray, rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    """Map moving-series RAS points into the reference RAS frame."""
    points = np.asarray(points, float)
    rotation = np.asarray(rotation, float)
    translation = np.asarray(translation, float)
    return points @ rotation.T + translation


def invert_rigid(rotation: np.ndarray, translation: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rotation = np.asarray(rotation, float)
    translation = np.asarray(translation, float)
    inverse = rotation.T
    return inverse, -inverse @ translation


def sample_volume(volume: np.ndarray, affine: np.ndarray, points_ras: np.ndarray, order: int = 0) -> np.ndarray:
    """Sample a volume at RAS points. order 0 is nearest neighbour, order 1 is linear."""
    from scipy.ndimage import map_coordinates

    index = ras_to_index(points_ras, affine)
    coords = np.vstack([index[:, 0], index[:, 1], index[:, 2]])
    sampled = map_coordinates(np.asarray(volume, float), coords, order=order, mode="constant", cval=0.0)
    return sampled


def resample_to_grid(
    volume: np.ndarray,
    src_affine: np.ndarray,
    dst_shape,
    dst_affine: np.ndarray,
    rotation: np.ndarray | None = None,
    translation: np.ndarray | None = None,
    order: int = 0,
) -> np.ndarray:
    """Resample a source volume onto a destination grid.

    rotation and translation map source RAS into destination RAS. The destination
    point is transformed back into the source frame before sampling. order 0 keeps
    labels; order 1 is used for probabilities.
    """
    dst_shape = tuple(int(v) for v in dst_shape[:3])
    rotation = np.eye(3) if rotation is None else np.asarray(rotation, float)
    translation = np.zeros(3) if translation is None else np.asarray(translation, float)
    inverse_r, inverse_t = invert_rigid(rotation, translation)
    out = np.zeros(dst_shape, float)
    ii, jj = np.meshgrid(np.arange(dst_shape[0]), np.arange(dst_shape[1]), indexing="ij")
    for kz in range(dst_shape[2]):
        index = np.stack([ii, jj, np.full_like(ii, kz)], -1).reshape(-1, 3)
        dst_ras = index_to_ras(index, dst_affine)
        src_ras = apply_rigid(dst_ras, inverse_r, inverse_t)
        sampled = sample_volume(volume, src_affine, src_ras, order=order)
        out[:, :, kz] = sampled.reshape(dst_shape[0], dst_shape[1])
    if order == 0:
        return np.rint(out)
    return out


def make_ras_grid(points_ras: np.ndarray, spacing_mm: float, margin_mm: float = 2.0) -> tuple[tuple[int, int, int], np.ndarray]:
    """Axis-aligned RAS grid covering the given points."""
    points = np.asarray(points_ras, float)
    lower = points.min(axis=0) - margin_mm
    upper = points.max(axis=0) + margin_mm
    shape = tuple(int(np.ceil((upper[i] - lower[i]) / spacing_mm)) + 1 for i in range(3))
    affine = np.eye(4)
    affine[0, 0] = spacing_mm
    affine[1, 1] = spacing_mm
    affine[2, 2] = spacing_mm
    affine[:3, 3] = lower
    return shape, affine


def fov_corner_points(shape, affine: np.ndarray) -> np.ndarray:
    shape = shape[:3]
    corners = []
    for i in (0, shape[0] - 1):
        for j in (0, shape[1] - 1):
            for k in (0, shape[2] - 1):
                corners.append((i, j, k))
    return index_to_ras(np.asarray(corners, float), affine)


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
