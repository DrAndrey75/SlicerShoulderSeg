"""Master schema converters, protocol split, and datastore refusal. Synthetic data only."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ShoulderSegLib.bone_split import split_to_master
from ShoulderSegLib.datastore import datastore_conflict
from ShoulderSegLib.heal import heal_labels
from ShoulderSegLib.phantom import consensus_phantom
from ShoulderSegLib.rules_check import check_segmentation
from ShoulderSegLib.schema_convert import master_to_task05, task05_to_master_rest


def test_converters_round_trip():
    _image, labels = consensus_phantom()
    legacy = np.asarray(labels.dataobj)
    master = task05_to_master_rest(legacy)
    assert np.array_equal(master, legacy)
    carved = master.copy()
    carved[legacy == 1] = 16
    carved[legacy == 3] = 18
    restored = master_to_task05(carved)
    assert np.array_equal(restored, legacy)


def test_unresolved_cutoffs_leave_fragments_empty():
    image, labels = consensus_phantom()
    master, report = split_to_master(np.asarray(labels.dataobj), labels.affine, planes={})
    assert report["local_seeds_applied"] is False
    for name in ("H", "G", "A", "C"):
        assert report["fragments"][name]["reason"] != "carved"
        assert report["fragments"][name]["voxels"] == 0
    assert not np.isin(master, (16, 17, 19, 20)).any()
    assert (master == 1).any() and (master == 2).any() and (master == 3).any()
    assert set(np.unique(master)).issubset(set(range(21)))


def test_resolved_h_plane_carves_fragment_16():
    _image, labels = consensus_phantom()
    data = np.asarray(labels.dataobj)
    hum = data == 1
    # Phantom affine is diagonal. Keep the superior half of the humerus.
    zs = np.argwhere(hum)[:, 2]
    z_mid = float(np.median(zs))
    point = [0.0, 0.0, z_mid * 3.0]
    planes = {"H": {"status": "draft", "variant": "H_surgical_neck", "point_mm": point, "normal": [0, 0, 1]}}
    master, report = split_to_master(data, labels.affine, planes)
    assert report["fragments"]["H"]["reason"] == "carved"
    assert (master == 16).any()
    assert (master == 1).any()
    assert np.array_equal(np.isin(master, (1, 16)), hum)


def test_wrong_acromion_variant_is_not_applied():
    _image, labels = consensus_phantom()
    planes = {
        "A": {
            "status": "draft",
            "variant": "A_other",
            "point_mm": [0, 0, 0],
            "normal": [1, 0, 0],
        }
    }
    master, report = split_to_master(np.asarray(labels.dataobj), labels.affine, planes)
    assert not (master == 19).any()
    assert "A_spine_transition" in report["fragments"]["A"]["reason"]


def _clavicle_phantom():
    shape = (40, 90, 24)
    labels = np.zeros(shape, np.uint8)
    labels[18:22, 8:78, 10:14] = 3
    labels[16:28, 2:10, 6:18] = 2
    labels[20:28, 20:30, 8:16] = 1
    affine = np.diag([1.0, 1.0, 1.0, 1.0])
    return labels, affine


def test_supplied_m_plane_falls_back_when_it_takes_the_whole_clavicle():
    labels, affine = _clavicle_phantom()
    # A plane far medial to the clavicle keeps every clavicle voxel.
    planes = {"M": {"status": "draft", "variant": "M_20mm", "point_mm": [0.0, 0.0, 0.0], "normal": [0.0, 1.0, 0.0]}}
    master, report = split_to_master(labels, affine, planes)
    assert report["fragments"]["M"]["shared_cut_rejected"] is True
    assert "shared_cut_rejected" in report["flags"]
    assert report["fragments"]["M"]["reason"] == "carved"
    assert (master == 18).any()
    assert (master == 3).any()
    assert int((master == 18).sum()) < 0.6 * int((labels == 3).sum())


def test_humeral_head_can_fill_a_cropped_humerus():
    labels, affine = _clavicle_phantom()
    # The visible humerus lies entirely on the kept side of this plane.
    planes = {"H": {"status": "draft", "variant": "H_surgical_neck", "point_mm": [0.0, 0.0, 0.0], "normal": [0.0, 0.0, 1.0]}}
    master, report = split_to_master(labels, affine, planes)
    assert report["fragments"]["H"]["reason"] == "carved"
    assert (master == 16).any()
    assert not (master == 1).any()


def test_empty_shared_h_cut_is_rejected():
    labels, affine = _clavicle_phantom()
    planes = {"H": {"status": "draft", "variant": "H_surgical_neck", "point_mm": [0.0, 0.0, 100.0], "normal": [0.0, 0.0, 1.0]}}
    master, report = split_to_master(labels, affine, planes)
    assert report["fragments"]["H"]["reason"] == "shared_cut_rejected"
    assert not (master == 16).any()
    assert (master == 1).any()


def test_short_clavicle_keeps_the_lateral_piece():
    shape = (24, 56, 20)
    labels = np.zeros(shape, np.uint8)
    # Measured clavicle length is 28 mm. The lateral end is the low-index end beside the scapula.
    labels[10:14, 8:40, 8:12] = 3
    labels[8:18, 2:10, 4:16] = 2
    affine = np.diag([1.0, 1.0, 1.0, 1.0])
    master, report = split_to_master(labels, affine, planes={})
    assert report["fragments"]["M"]["reason"] == "carved", report["fragments"]["M"]
    assert report["fragments"]["M"]["clavicle_length_mm"] == 28.0
    assert (master == 18).any()
    assert (master == 3).any()
    assert np.array_equal(np.isin(master, (3, 18)), labels == 3)
    assert np.argwhere(master == 18)[:, 1].mean() < np.argwhere(master == 3)[:, 1].mean()
    # The lateral 20 mm is more than 60% of this 28 mm clavicle and must stay lateral.
    assert int((master == 18).sum()) > 0.6 * int((labels == 3).sum())
    # The medial remainder must not be labelled 18.
    assert np.argwhere(master == 18)[:, 1].max() < np.argwhere(master == 3)[:, 1].min()


def test_clavicle_shorter_than_25mm_is_flagged():
    shape = (24, 48, 20)
    labels = np.zeros(shape, np.uint8)
    labels[10:14, 8:36, 8:12] = 3
    labels[8:18, 2:10, 4:16] = 2
    affine = np.diag([1.0, 1.0, 1.0, 1.0])
    master, report = split_to_master(labels, affine, planes={})
    assert report["fragments"]["M"]["clavicle_length_mm"] < 25.0
    assert report["fragments"]["M"]["short_clavicle_m20"] is True
    assert "short_clavicle_m20" in report["flags"]
    assert np.argwhere(master == 18)[:, 1].mean() < np.argwhere(master == 3)[:, 1].mean()


def test_raw_acromion_half_space_is_kept_after_overlap():
    shape = (40, 40, 40)
    labels = np.zeros(shape, np.uint8)
    labels[10:30, 10:30, 10:30] = 2
    affine = np.diag([1.0, 1.0, 1.0, 1.0])
    # The raw acromion half-space is 80% of the scapula. After the glenoid overlap
    # is removed, the remaining acromion is the correct fragment and must stay.
    planes = {
        "A": {"status": "draft", "variant": "A_spine_transition", "point_mm": [0.0, 0.0, 14.0], "normal": [0.0, 0.0, 1.0]},
        "G": {"status": "draft", "variant": "G_neck_transition", "point_mm": [16.0, 0.0, 0.0], "normal": [-1.0, 0.0, 0.0]},
    }
    master, report = split_to_master(labels, affine, planes)
    assert report["fragments"]["A"]["reason"] == "carved", report["fragments"]["A"]
    assert (master == 19).any()
    assert (master == 17).any()
    assert (master == 2).any()


def test_m20_carves_lateral_clavicle_when_axis_resolves():
    shape = (40, 90, 24)
    labels = np.zeros(shape, np.uint8)
    # Long clavicle along axis 1, scapula near the low-index end.
    labels[18:22, 8:78, 10:14] = 3
    labels[16:28, 2:10, 6:18] = 2
    labels[20:28, 20:30, 8:16] = 1
    affine = np.diag([1.0, 1.0, 1.0, 1.0])
    master, report = split_to_master(labels, affine, planes={})
    assert report["fragments"]["M"]["reason"] == "carved", report["fragments"]["M"]
    assert (master == 18).any()
    assert (master == 3).any()
    assert np.array_equal(np.isin(master, (3, 18)), labels == 3)
    # Lateral fragment is the end nearer the scapula, so low axis-1 indices.
    assert np.argwhere(master == 18)[:, 1].mean() < np.argwhere(master == 3)[:, 1].mean()


def test_master_rule_report_warns_on_empty_fragments(tmp_path):
    image, labels = consensus_phantom()
    master, _report = split_to_master(np.asarray(labels.dataobj), labels.affine, planes={})
    label_path = tmp_path / "consensus.nii.gz"
    nib.save(nib.Nifti1Image(master, labels.affine), str(label_path))
    (tmp_path / "provenance.json").write_text(json.dumps({"schema": {"id": "shoulder_master_v1"}}), encoding="utf-8")
    image_path = tmp_path / "image.nii.gz"
    nib.save(image, str(image_path))
    report = check_segmentation(label_path, image_path)
    assert report["schema"] == "merged20"
    assert any(item["rule"] == "cutoff_planes" and item["severity"] == "WARN" for item in report["findings"])
    assert not any(item["severity"] == "FAIL" for item in report["findings"])


def test_heal_restores_master_fragments():
    _image, labels = consensus_phantom()
    data = np.asarray(labels.dataobj).copy()
    data[data == 1] = 16
    healed, report = heal_labels(data, (0.8, 0.8, 3.0))
    assert healed.shape == data.shape
    assert "joint_bridge_ok" in report
    assert (healed == 16).any()
    assert set(np.unique(healed)).issubset(set(range(21)))


def test_datastore_output_is_refused(tmp_path):
    store = tmp_path / "monai_datastore"
    (store / "labels" / "final").mkdir(parents=True)
    assert datastore_conflict(store / "labels" / "final")
    image, _labels = consensus_phantom()
    case_in = tmp_path / "input"
    case_in.mkdir()
    nib.save(image, str(case_in / "phantom_Ax.nii.gz"))
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "orchestrator" / "shoulder_consensus.py"),
            "--input",
            str(case_in),
            "--output",
            str(store),
            "--dry-run",
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 2
    assert "datastore" in (proc.stdout + proc.stderr)
    assert not (store / "phantom_Ax").exists()
