"""Synthetic shoulder-like phantoms. No patient data."""
from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np

from .schemas import CONSENSUS_LABELS


def _ellipsoid(shape, center, radii) -> np.ndarray:
    zz, yy, xx = np.ogrid[tuple(slice(0, s) for s in shape)]
    # arrays are indexed [i, j, k]; center and radii follow the same order
    acc = np.zeros(shape, dtype=float)
    coords = (zz, yy, xx)
    for axis in range(3):
        acc = acc + ((coords[axis] - center[axis]) / max(radii[axis], 1e-6)) ** 2
    return acc <= 1.0


def consensus_phantom(shape=(48, 40, 32), spacing=(0.8, 0.8, 3.0), orientation="RAS"):
    """Return (image, labels) with consensus ids 1-15 on a simple geometric shoulder."""
    labels = np.zeros(shape, np.uint8)
    # humerus: vertical ellipsoid
    labels[_ellipsoid(shape, (24, 20, 16), (7, 7, 12))] = CONSENSUS_LABELS["bone_humerus"]
    # scapula: flatter plate beside the humerus
    scap = _ellipsoid(shape, (24, 10, 16), (10, 4, 10))
    labels[scap & (labels == 0)] = CONSENSUS_LABELS["bone_scapula"]
    # clavicle: thin bar superior to the humerus
    clav = _ellipsoid(shape, (10, 22, 16), (3, 8, 3))
    labels[clav & (labels == 0)] = CONSENSUS_LABELS["bone_clavicle"]
    muscles = [
        ("muscle_supraspinatus", (16, 16, 16), (3, 3, 4)),
        ("muscle_infraspinatus", (30, 14, 16), (3, 3, 4)),
        ("muscle_subscapularis", (24, 26, 16), (3, 3, 4)),
        ("muscle_deltoid", (24, 32, 16), (6, 3, 6)),
        ("muscle_biceps_brachii", (34, 22, 10), (2, 2, 3)),
        ("muscle_brachialis", (34, 18, 20), (2, 2, 3)),
        ("muscle_coracobrachialis", (18, 24, 12), (2, 2, 3)),
        ("muscle_latissimus_dorsi", (36, 12, 22), (2, 2, 3)),
        ("muscle_pectoralis_major", (14, 30, 10), (2, 2, 3)),
        ("muscle_teres_major", (32, 12, 10), (2, 2, 3)),
        ("muscle_teres_minor", (30, 16, 22), (2, 2, 2)),
        ("muscle_triceps_brachii", (36, 20, 16), (2, 2, 4)),
    ]
    for name, center, radii in muscles:
        mask = _ellipsoid(shape, center, radii)
        labels[mask & (labels == 0)] = CONSENSUS_LABELS[name]

    image = np.zeros(shape, np.float32)
    image[labels > 0] = 200
    image[labels >= 4] = 80
    affine = np.diag([spacing[0], spacing[1], spacing[2], 1.0])
    if orientation == "LAS":
        affine[0, 0] *= -1
    elif orientation == "LPS":
        affine[0, 0] *= -1
        affine[1, 1] *= -1
    img = nib.Nifti1Image(image, affine)
    lab = nib.Nifti1Image(labels, affine)
    img.header.set_xyzt_units("mm")
    lab.header.set_xyzt_units("mm")
    return img, lab


def bones5_phantom(shape=(40, 36, 28), spacing=(1.0, 1.0, 2.5)):
    labels = np.zeros(shape, np.uint8)
    labels[_ellipsoid(shape, (20, 18, 16), (6, 6, 6))] = 1  # humeral head
    labels[_ellipsoid(shape, (20, 10, 14), (4, 3, 4)) & (labels == 0)] = 2  # glenoid
    labels[_ellipsoid(shape, (8, 20, 14), (2, 6, 2)) & (labels == 0)] = 3  # lateral clavicle
    labels[_ellipsoid(shape, (12, 18, 8), (4, 4, 2)) & (labels == 0)] = 4  # acromion roof
    labels[_ellipsoid(shape, (14, 24, 18), (2, 2, 3)) & (labels == 0)] = 5  # coracoid
    affine = np.diag([spacing[0], spacing[1], spacing[2], 1.0])
    return nib.Nifti1Image(labels, affine)


def save_phantom(directory: Path, orientation="RAS") -> tuple[Path, Path]:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    image, labels = consensus_phantom(orientation=orientation)
    image_path = directory / "phantom_image.nii.gz"
    label_path = directory / "phantom_labels.nii.gz"
    nib.save(image, str(image_path))
    nib.save(labels, str(label_path))
    return image_path, label_path
