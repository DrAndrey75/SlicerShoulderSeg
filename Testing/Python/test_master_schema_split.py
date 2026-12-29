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


def _scapula_process_phantom():
    shape = (80, 88, 80)
    labels = np.zeros(shape, np.uint8)
    zz, yy, xx = np.ogrid[: shape[0], : shape[1], : shape[2]]

    def ellipsoid(center, radii):
        return ((zz - center[0]) / radii[0]) ** 2 + ((yy - center[1]) / radii[1]) ** 2 + ((xx - center[2]) / radii[2]) ** 2 <= 1.0

    # Index order is superior, anterior, lateral. The humeral head sits lateral to the glenoid.
    labels[ellipsoid((36, 40, 50), (11, 11, 11))] = 1
    labels[12:30, 37:44, 47:54] = 1
    labels[28:45, 34:47, 36:41] = 2
    labels[10:40, 26:48, 8:36] = 2
    labels[42:47, 20:30, 10:44] = 2
    labels[48:57, 28:46, 42:64] = 2
    labels[44:53, 50:68, 38:48] = 2
    labels[54:61, 52:74, 40:68] = 3
    return labels, np.eye(4)


def test_scapula_fragments_are_glenoid_acromion_and_coracoid():
    labels, affine = _scapula_process_phantom()
    from ShoulderSegLib.scapula_fragments import estimate_scapula_planes

    planes = estimate_scapula_planes(labels, affine)
    assert set(planes) == {"G", "A", "C"}
    normals = [np.asarray(planes[name]["normal"], float) for name in ("G", "A", "C")]
    # The three cuts are not parallel copies of one lateral axis.
    assert abs(float(np.dot(normals[0], normals[1]))) < 0.98
    assert abs(float(np.dot(normals[1], normals[2]))) < 0.98
    master, report = split_to_master(labels, affine, planes)
    glenoid = master == 17
    acromion = master == 19
    coracoid = master == 20
    assert glenoid.any() and acromion.any() and coracoid.any()
    assert not (glenoid & acromion).any()
    assert not (glenoid & coracoid).any()
    assert not (acromion & coracoid).any()
    head = np.argwhere(labels == 1).mean(axis=0)
    glenoid_c = np.argwhere(glenoid).mean(axis=0)
    acromion_c = np.argwhere(acromion).mean(axis=0)
    coracoid_c = np.argwhere(coracoid).mean(axis=0)
    # Glenoid stays beside the head. Acromion is the lateral plate above the head.
    # Coracoid is the anterior process.
    assert glenoid_c[2] < head[2]
    assert acromion_c[0] > head[0]
    assert acromion_c[2] > glenoid_c[2]
    assert coracoid_c[1] > glenoid_c[1]
    assert coracoid_c[1] > acromion_c[1]
    for name in ("G", "A", "C"):
        assert report["fragments"][name]["point_mm"]
        assert report["fragments"][name]["normal"]
        assert report["fragments"][name]["reason"] == "carved"


def test_humeral_head_keeps_only_the_seed_component():
    labels, affine = _scapula_process_phantom()
    # A detached humerus island sits on the kept side of the head plane.
    # Index order is superior, anterior, lateral. The plane keeps lateral >= 20 mm.
    labels[62:70, 8:16, 64:72] = 1
    planes = {"H": {"status": "draft", "variant": "H_surgical_neck", "point_mm": [20.0, 0.0, 0.0], "normal": [1.0, 0.0, 0.0]}}
    master, report = split_to_master(labels, affine, planes)
    head = master == 16
    island = np.zeros(labels.shape, bool)
    island[62:70, 8:16, 64:72] = True
    assert head.any()
    assert not np.any(head & island)
    assert np.all(master[island] == 1)
    assert report["fragments"]["H"]["component"] == "humeral_head_seed"
    # The kept head component is the one nearest the humeral head, not the island.
    assert np.argwhere(head)[:, 2].mean() < 62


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
