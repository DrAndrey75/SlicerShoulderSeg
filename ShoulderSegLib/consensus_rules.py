"""Task05 consensus voting, copied from task05_build_consensus_v2.py.

Voting rule per structure:
  n = capable sources that ran and produced any voxel at all.
  An all-empty output means the model failed on this series, not a vote of absence.
  Excluded or routed-out sources are not counted.
  n >= 2: voxel accepted if votes >= max(2, ceil(n/2)).
  n == 1: voxel kept and flagged single_source.
  Label conflicts: highest vote fraction wins; ties use anatomical priority (bones first).

Post-processing:
  largest component for humerus and clavicle;
  components >= 10% of the largest for the four cuff/deltoid muscles;
  islands < 1% of the structure removed for all labels;
  scapula is not reduced to one component.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import ndimage as ndi

from .labelmaps import SOURCE_LABELS

BONE_LCC = {"bone_humerus", "bone_clavicle"}
MUSCLE_MAIN = {"muscle_supraspinatus", "muscle_infraspinatus", "muscle_subscapularis", "muscle_deltoid"}
PRIORITY = [
    "bone_humerus",
    "bone_scapula",
    "bone_clavicle",
    "muscle_deltoid",
    "muscle_supraspinatus",
    "muscle_infraspinatus",
    "muscle_subscapularis",
    "muscle_teres_minor",
    "muscle_teres_major",
    "muscle_coracobrachialis",
    "muscle_biceps_brachii",
    "muscle_brachialis",
    "muscle_triceps_brachii",
    "muscle_latissimus_dorsi",
    "muscle_pectoralis_major",
]
SOURCES = ["mrannotator", "totalseg_bones", "totalseg_muscles", "armslab", "musclemap"]


def postprocess(mask: np.ndarray, name: str) -> np.ndarray:
    if not mask.any():
        return mask
    labelled, n = ndi.label(mask, structure=np.ones((3, 3, 3), bool))
    if n <= 1:
        return mask
    sizes = np.bincount(labelled.ravel())[1:]
    if name in BONE_LCC:
        keep = [int(np.argmax(sizes)) + 1]
    elif name in MUSCLE_MAIN:
        keep = [i + 1 for i, size in enumerate(sizes) if size >= 0.10 * sizes.max()]
    else:
        keep = [i + 1 for i, size in enumerate(sizes) if size >= 0.01 * mask.sum()]
    return np.isin(labelled, keep)


def vote_consensus(
    maps: dict[str, np.ndarray],
    labels: dict[str, int],
    *,
    drop_single_source: bool = False,
    unagreed: str = "flag",
) -> dict[str, Any]:
    """Vote already-mapped consensus-schema arrays that share one grid.

    ``maps`` values are uint8 arrays whose values are consensus label ids.
    Empty maps must already have been removed by the caller (they are not voters).
    """
    if not maps:
        raise ValueError("no voter maps")
    shape = next(iter(maps.values())).shape[:3]
    names = sorted(labels, key=lambda name: PRIORITY.index(name) if name in PRIORITY else 99)
    best_frac = np.zeros(shape, np.float32)
    winner = np.zeros(shape, np.uint8)
    single = np.zeros(shape, np.uint8)
    report: dict[str, Any] = {}
    unagreed_masks: dict[str, np.ndarray] = {}

    for structure in names:
        capable = [source for source in maps if structure in SOURCE_LABELS.get(source, {})]
        if not capable:
            continue
        masks = {source: maps[source] == labels[structure] for source in capable}
        votes = sum(mask.astype(np.uint8) for mask in masks.values())
        n = len(capable)
        present = [source for source in capable if masks[source].any()]
        if n >= 2:
            need = max(2, math.ceil(n / 2))
            accepted = votes >= need
            mode = f"votes>={need}/{n}"
        else:
            accepted = votes >= 1
            mode = "single_source"
        if n >= 2 and unagreed == "flag":
            unagreed_masks[structure] = postprocess((votes >= 1) & ~accepted, structure)
        before = int(accepted.sum())
        accepted = postprocess(accepted, structure)
        after = int(accepted.sum())
        frac = votes.astype(np.float32) / n
        better = accepted & (frac > best_frac)
        winner[better] = labels[structure]
        best_frac[better] = frac[better]
        if n == 1:
            single[accepted] = 1
        pairwise = []
        for i in range(len(capable)):
            for j in range(i + 1, len(capable)):
                left, right = masks[capable[i]], masks[capable[j]]
                denom = int(left.sum() + right.sum())
                dice = round(float(2 * (left & right).sum() / denom) if denom else 1.0, 4)
                pairwise.append({"sources": [capable[i], capable[j]], "dice": dice})
        report[structure] = {
            "capable_sources": capable,
            "sources_with_voxels": present,
            "rule": mode,
            "single_source": n == 1,
            "source_voxels": {source: int(masks[source].sum()) for source in capable},
            "accepted_before_postproc": before,
            "accepted_after_postproc": after,
            "pairwise": pairwise,
        }

    single[winner == 0] = 0
    added = {}
    for structure in names:
        if structure in unagreed_masks:
            extra = unagreed_masks[structure] & (winner == 0)
            winner[extra] = labels[structure]
            single[extra] = 2
            added[structure] = int(extra.sum())
    if drop_single_source:
        winner[single == 1] = 0
        single[single == 1] = 0

    return {
        "winner": winner,
        "single_source": single,
        "structures": report,
        "unagreed_voxels_added": added,
        "single_source_structures": [
            name for name, info in report.items() if info["single_source"] and info["accepted_after_postproc"]
        ],
    }


def prepare_voter_maps(
    raw_maps: dict[str, np.ndarray],
    labels: dict[str, int],
) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """Map native outputs and drop models whose mapped output is entirely empty."""
    from .labelmaps import map_to_schema

    maps = {}
    failed = {}
    for source, raw in raw_maps.items():
        if source not in SOURCE_LABELS:
            continue
        mapped = map_to_schema(raw, source, labels)
        if not mapped.any():
            failed[source] = "empty_output_not_counted_as_voter"
            continue
        maps[source] = mapped
    return maps, failed
