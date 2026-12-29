"""Voting rules on synthetic arrays. No patient data."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ShoulderSegLib.consensus_rules import postprocess, prepare_voter_maps, vote_consensus
from ShoulderSegLib.labelmaps import SOURCE_LABELS, map_to_schema
from ShoulderSegLib.schemas import consensus_label_map

LABELS = consensus_label_map()


def _blob(shape, start, stop, value=1):
    arr = np.zeros(shape, np.uint8)
    arr[start[0] : stop[0], start[1] : stop[1], start[2] : stop[2]] = value
    return arr


def test_two_of_two_agree():
    shape = (12, 12, 12)
    hum = LABELS["bone_humerus"]
    a = _blob(shape, (2, 2, 2), (8, 8, 8), hum)
    b = a.copy()
    voted = vote_consensus({"mrannotator": a, "totalseg_bones": b}, LABELS)
    assert voted["winner"][4, 4, 4] == hum
    assert voted["structures"]["bone_humerus"]["rule"] == "votes>=2/2"
    assert voted["structures"]["bone_humerus"]["single_source"] is False


def test_one_vote_of_two_is_rejected():
    shape = (10, 10, 10)
    hum = LABELS["bone_humerus"]
    a = _blob(shape, (1, 1, 1), (6, 6, 6), hum)
    b = np.zeros(shape, np.uint8)
    # totalseg still counts as a voter because another structure is present
    b[8, 8, 8] = LABELS["bone_scapula"]
    voted = vote_consensus({"mrannotator": a, "totalseg_bones": b}, LABELS, unagreed="none")
    assert voted["winner"][3, 3, 3] == 0
    flagged = vote_consensus({"mrannotator": a, "totalseg_bones": b}, LABELS, unagreed="flag")
    assert flagged["winner"][3, 3, 3] == hum
    assert flagged["single_source"][3, 3, 3] == 2
    need = max(2, math.ceil(2 / 2))
    assert voted["structures"]["bone_humerus"]["rule"] == f"votes>={need}/2"


def test_majority_of_three():
    shape = (10, 10, 10)
    ssp = LABELS["muscle_supraspinatus"]
    agree = _blob(shape, (2, 2, 2), (7, 7, 7), ssp)
    lone = np.zeros(shape, np.uint8)
    lone[1, 1, 1] = LABELS["muscle_deltoid"]
    voted = vote_consensus(
        {"totalseg_muscles": agree, "armslab": agree.copy(), "musclemap": lone},
        LABELS,
    )
    assert voted["winner"][4, 4, 4] == ssp
    assert voted["structures"]["muscle_supraspinatus"]["rule"] == "votes>=2/3"


def test_single_capable_source_is_kept_and_flagged():
    shape = (8, 8, 8)
    bic = LABELS["muscle_biceps_brachii"]
    arms = _blob(shape, (1, 1, 1), (5, 5, 5), bic)
    voted = vote_consensus({"armslab": arms}, LABELS)
    assert voted["winner"][2, 2, 2] == bic
    assert voted["single_source"][2, 2, 2] == 1
    assert "muscle_biceps_brachii" in voted["single_source_structures"]


def test_empty_output_is_not_a_voter():
    shape = (8, 8, 8)
    raw = {
        "mrannotator": np.zeros(shape, np.uint8),
        "totalseg_bones": np.zeros(shape, np.int16),
    }
    raw["totalseg_bones"][2:5, 2:5, 2:5] = 30  # humerus in total_mr
    maps, failed = prepare_voter_maps(raw, LABELS)
    assert "mrannotator" in failed
    assert "mrannotator" not in maps
    voted = vote_consensus(maps, LABELS)
    assert voted["structures"]["bone_humerus"]["single_source"] is True
    assert voted["winner"][3, 3, 3] == LABELS["bone_humerus"]


def test_bone_wins_tie_against_muscle():
    shape = (8, 8, 8)
    bone = np.zeros(shape, np.uint8)
    muscle = np.zeros(shape, np.uint8)
    bone[2:6, 2:6, 2:6] = LABELS["bone_humerus"]
    muscle[2:6, 2:6, 2:6] = LABELS["muscle_deltoid"]
    # Two bone voters agree; two muscle voters agree. Same fraction, bone priority is earlier
    # but fractions are equal only if n matches. Give both n=2 and the same voxels.
    voted = vote_consensus(
        {
            "mrannotator": bone,
            "totalseg_bones": bone.copy(),
            "totalseg_muscles": muscle,
            "armslab": muscle.copy(),
        },
        LABELS,
    )
    assert voted["winner"][3, 3, 3] == LABELS["bone_humerus"]


def test_humerus_keeps_largest_component_only():
    mask = np.zeros((16, 16, 16), bool)
    mask[2:8, 2:8, 2:8] = True
    mask[12:14, 12:14, 12:14] = True
    kept = postprocess(mask, "bone_humerus")
    assert kept[4, 4, 4]
    assert not kept[13, 13, 13]


def test_scapula_is_not_reduced_to_one_component():
    mask = np.zeros((20, 20, 20), bool)
    mask[1:8, 1:8, 1:8] = True
    mask[12:18, 12:18, 12:18] = True
    kept = postprocess(mask, "bone_scapula")
    assert kept[3, 3, 3]
    assert kept[14, 14, 14]


def test_source_labels_match_task02():
    assert SOURCE_LABELS["mrannotator"]["bone_humerus"] == (5, 8)
    assert SOURCE_LABELS["totalseg_bones"]["bone_scapula"] == (32, 33)
    assert SOURCE_LABELS["totalseg_muscles"]["muscle_deltoid"] == (9,)
    assert SOURCE_LABELS["armslab"]["muscle_teres_minor"] == (11,)
    assert SOURCE_LABELS["musclemap"]["muscle_supraspinatus"] == (2101, 2102)
    raw = np.zeros((4, 4, 4), np.int16)
    raw[1, 1, 1] = 5
    raw[2, 2, 2] = 8
    mapped = map_to_schema(raw, "mrannotator", LABELS)
    assert mapped[1, 1, 1] == 1
    assert mapped[2, 2, 2] == 1
