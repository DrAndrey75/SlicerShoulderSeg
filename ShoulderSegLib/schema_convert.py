"""Convert between the legacy Task05 15-label map and the primary 20-label master schema.

Voting still uses whole bones 1-3. The stored consensus uses shoulder_master_v1:
  1-3 rest of each whole bone after fragments 16-20 are carved out.
  If a fragment is unresolved, it stays empty and the whole bone remains in the rest label.
"""
from __future__ import annotations

import numpy as np

from .schemas import FRAGMENT_PARENT, MASTER_LABELS, WHOLE_BONE_UNIONS

# Legacy Task05 ids 1-3 are the same integers as the master rest labels.
LEGACY_TO_MASTER_REST = {1: 1, 2: 2, 3: 3}


def master_to_task05(labels: np.ndarray) -> np.ndarray:
    """Union fragments back into whole bones. Muscles 4-15 are unchanged."""
    src = np.asarray(labels)
    out = src.copy()
    out[np.isin(src, WHOLE_BONE_UNIONS["humerus"])] = 1
    out[np.isin(src, WHOLE_BONE_UNIONS["scapula"])] = 2
    out[np.isin(src, WHOLE_BONE_UNIONS["clavicle"])] = 3
    return out


def task05_to_master_rest(labels: np.ndarray) -> np.ndarray:
    """Place whole bones on rest labels 1-3 and leave fragments empty.

    Values 1-3 keep their integers. Labels above 15 are rejected.
    """
    src = np.asarray(labels)
    if src.size and int(src.max()) > 15:
        raise ValueError("task05_to_master_rest expects legacy labels 0..15")
    return src.astype(np.uint8, copy=True)


def collapse_for_bone_edit(labels: np.ndarray) -> tuple[np.ndarray, dict[int, np.ndarray]]:
    """Merge fragments into rest labels so stage-3 bone edits see whole bones."""
    src = np.asarray(labels)
    saved = {frag: src == frag for frag in FRAGMENT_PARENT}
    out = master_to_task05(src)
    return out, saved


def restore_fragments(edited: np.ndarray, saved: dict[int, np.ndarray]) -> np.ndarray:
    """Put fragment labels back where the edited whole bone still contains those voxels."""
    out = np.asarray(edited).copy()
    parent_rest = {16: 1, 17: 2, 18: 3, 19: 2, 20: 2}
    for frag, mask in saved.items():
        rest = parent_rest[frag]
        keep = mask & (out == rest)
        out[keep] = frag
    return out


def master_label_map() -> dict[str, int]:
    return {name: value for name, value in MASTER_LABELS.items() if name != "background"}
