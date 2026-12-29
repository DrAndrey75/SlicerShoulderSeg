"""Label schemas. Primary output is shoulder_master_v1 (labels 0..20).

Consensus voting still uses the legacy Task05 names for whole bones 1-3.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .paths import schema_dir

CONSENSUS_SCHEMA_ID = "shoulder_task05_consensus_15"
MERGED_SCHEMA_ID = "shoulder_atlas_task05_merged"
MASTER_SCHEMA_ID = "shoulder_master_v1"
BONES5_SCHEMA_ID = "shoulder_bones5_v3_1"
PRIMARY_SCHEMA_ID = MASTER_SCHEMA_ID

# Consensus voting uses the original Task05 names. The later merged file renamed
# labels 1-3 to *_rest when fragment labels 16-20 were added; both files ship.
CONSENSUS_LABELS = {
    "background": 0,
    "bone_humerus": 1,
    "bone_scapula": 2,
    "bone_clavicle": 3,
    "muscle_supraspinatus": 4,
    "muscle_infraspinatus": 5,
    "muscle_subscapularis": 6,
    "muscle_deltoid": 7,
    "muscle_biceps_brachii": 8,
    "muscle_brachialis": 9,
    "muscle_coracobrachialis": 10,
    "muscle_latissimus_dorsi": 11,
    "muscle_pectoralis_major": 12,
    "muscle_teres_major": 13,
    "muscle_teres_minor": 14,
    "muscle_triceps_brachii": 15,
}

# Aliases so a mask stored with the later merged names still maps to consensus ids.
NAME_ALIASES = {
    "humerus_rest": "bone_humerus",
    "scapula_rest": "bone_scapula",
    "clavicle_rest": "bone_clavicle",
    "bone_humerus": "bone_humerus",
    "bone_scapula": "bone_scapula",
    "bone_clavicle": "bone_clavicle",
}

RU_NAMES = {
    "bone_humerus": "Плечевая кость",
    "bone_scapula": "Лопатка",
    "bone_clavicle": "Ключица",
    "muscle_supraspinatus": "Надостная",
    "muscle_infraspinatus": "Подостная",
    "muscle_subscapularis": "Подлопаточная",
    "muscle_deltoid": "Дельтовидная",
    "muscle_biceps_brachii": "Двуглавая плеча",
    "muscle_brachialis": "Плечевая мышца",
    "muscle_coracobrachialis": "Клювовидно-плечевая",
    "muscle_latissimus_dorsi": "Широчайшая спины",
    "muscle_pectoralis_major": "Большая грудная",
    "muscle_teres_major": "Большая круглая",
    "muscle_teres_minor": "Малая круглая",
    "muscle_triceps_brachii": "Трёхглавая плеча",
    "humerus_rest": "Плечевая кость, остаток",
    "scapula_rest": "Лопатка, остаток",
    "clavicle_rest": "Ключица, остаток",
    "humeral_head_to_surgical_neck": "Проксимальный отдел плечевой кости до хирургической шейки",
    "glenoid": "Гленоид",
    "lateral_clavicle_20mm": "Латеральные 20 мм ключицы",
    "acromion": "Акромион",
    "coracoid": "Клювовидный отросток",
}

MASTER_LABELS = {
    "background": 0,
    "humerus_rest": 1,
    "scapula_rest": 2,
    "clavicle_rest": 3,
    "muscle_supraspinatus": 4,
    "muscle_infraspinatus": 5,
    "muscle_subscapularis": 6,
    "muscle_deltoid": 7,
    "muscle_biceps_brachii": 8,
    "muscle_brachialis": 9,
    "muscle_coracobrachialis": 10,
    "muscle_latissimus_dorsi": 11,
    "muscle_pectoralis_major": 12,
    "muscle_teres_major": 13,
    "muscle_teres_minor": 14,
    "muscle_triceps_brachii": 15,
    "humeral_head_to_surgical_neck": 16,
    "glenoid": 17,
    "lateral_clavicle_20mm": 18,
    "acromion": 19,
    "coracoid": 20,
}

BONES5_LABELS = {
    "background": 0,
    "humeral_head_to_surgical_neck": 1,
    "glenoid": 2,
    "lateral_clavicle": 3,
    "acromion": 4,
    "coracoid": 5,
}

# Parent whole-bone unions on the 20-label merged schema.
WHOLE_BONE_UNIONS = {
    "humerus": (1, 16),
    "scapula": (2, 17, 19, 20),
    "clavicle": (3, 18),
}

FRAGMENT_PARENT = {
    16: (1, 16),
    17: (2, 17, 19, 20),
    18: (3, 18),
    19: (2, 17, 19, 20),
    20: (2, 17, 19, 20),
}


def load_schema(schema_id: str | None = None, path: Path | None = None) -> dict[str, Any]:
    if path is not None:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    schema_id = schema_id or PRIMARY_SCHEMA_ID
    candidate = schema_dir() / f"{schema_id}.json"
    if not candidate.is_file():
        raise FileNotFoundError(f"schema not found: {candidate}")
    return json.loads(candidate.read_text(encoding="utf-8"))


def label_map(schema: dict[str, Any] | None = None) -> dict[str, int]:
    schema = schema or load_schema()
    labels = {}
    for name, value in schema["labels"].items():
        if name == "background":
            continue
        canonical = NAME_ALIASES.get(name, name)
        labels[canonical] = int(value)
    return labels


def allowed_values(schema: dict[str, Any] | None = None, include_background: bool = True) -> set[int]:
    schema = schema or load_schema()
    values = {int(v) for v in schema["labels"].values()}
    if not include_background:
        values.discard(0)
    return values


def consensus_label_map() -> dict[str, int]:
    return {k: v for k, v in CONSENSUS_LABELS.items() if k != "background"}
