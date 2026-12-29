"""Per-model label maps onto the Task05 consensus schema.

SOURCE_LABELS is the single source of truth, copied from
task02_build_ensemble.py. Do not change values without an author decision:
the voting rules assume these maps.
"""
from __future__ import annotations

import numpy as np

# model key -> structure name -> source label values
SOURCE_LABELS: dict[str, dict[str, tuple[int, ...]]] = {
    "mrannotator": {
        "bone_humerus": (5, 8),
        "bone_clavicle": (6, 9),
        "bone_scapula": (7, 10),
    },
    "totalseg_bones": {
        "bone_humerus": (30, 31),
        "bone_scapula": (32, 33),
        "bone_clavicle": (34, 35),
    },
    "totalseg_muscles": {
        "muscle_deltoid": (9,),
        "muscle_supraspinatus": (10,),
        "muscle_infraspinatus": (11,),
        "muscle_subscapularis": (12,),
        "muscle_coracobrachialis": (13,),
        "muscle_trapezius": (14,),
        "muscle_pectoralis_minor": (15,),
        "muscle_serratus_anterior": (16,),
        "muscle_teres_major": (17,),
        "muscle_triceps_brachii": (18,),
    },
    "armslab": {
        "muscle_biceps_brachii": (1,),
        "muscle_brachialis": (2,),
        "muscle_coracobrachialis": (3,),
        "muscle_deltoid": (4,),
        "muscle_infraspinatus": (5,),
        "muscle_latissimus_dorsi": (6,),
        "muscle_pectoralis_major": (7,),
        "muscle_subscapularis": (8,),
        "muscle_supraspinatus": (9,),
        "muscle_teres_major": (10,),
        "muscle_teres_minor": (11,),
        "muscle_triceps_brachii": (12,),
    },
    "musclemap": {
        "muscle_trapezius": (1161, 1162),
        "muscle_supraspinatus": (2101, 2102),
        "muscle_subscapularis": (2111, 2112),
        "muscle_infraspinatus": (2121, 2122),
        "muscle_deltoid": (2141, 2142),
        "muscle_rhomboid": (4101, 4102),
        "muscle_latissimus_dorsi": (5141, 5142),
    },
}

VOTING_SOURCES = ("mrannotator", "totalseg_bones", "totalseg_muscles", "armslab", "musclemap")


def map_to_schema(raw: np.ndarray, source: str, labels: dict[str, int]) -> np.ndarray:
    """Map a model's native labels onto the consensus schema. Unknown structures are ignored."""
    if source not in SOURCE_LABELS:
        raise KeyError(f"unknown source {source}")
    mapped = np.zeros(raw.shape[:3], np.uint8)
    raw_i = np.rint(np.asarray(raw)).astype(np.int32)
    for structure, values in SOURCE_LABELS[source].items():
        if structure in labels:
            mapped[np.isin(raw_i, values)] = labels[structure]
    return mapped


def capable_structures(source: str, labels: dict[str, int]) -> list[str]:
    return sorted(name for name in SOURCE_LABELS.get(source, {}) if name in labels)
