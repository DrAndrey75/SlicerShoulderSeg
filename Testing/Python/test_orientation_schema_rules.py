"""LAS round-trip, schema mapping, exchange checks, and rule reports on phantoms."""
from __future__ import annotations

import sys
from pathlib import Path

import nibabel as nib
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ShoulderSegLib.cutoffs import plane_from_dict
from ShoulderSegLib.discover import discover
from ShoulderSegLib.exchange import validate_pair
from ShoulderSegLib.geometry_io import is_axial_for_musclemap
from ShoulderSegLib.heal import heal_labels
from ShoulderSegLib.labelmaps import map_to_schema
from ShoulderSegLib.muscle_corrector import correct_muscles
from ShoulderSegLib.orientation import axcodes, from_las_to_reference, las_roundtrip_labels, to_las_image
from ShoulderSegLib.phantom import bones5_phantom, consensus_phantom, save_phantom
from ShoulderSegLib.rules_check import check_segmentation, format_report
from ShoulderSegLib.schemas import CONSENSUS_LABELS, allowed_values, label_map, load_schema


def test_las_roundtrip_preserves_labels(tmp_path):
    for orientation in ("RAS", "LAS", "LPS"):
        _image, labels = consensus_phantom(orientation=orientation)
        restored = las_roundtrip_labels(labels)
        assert restored.shape == labels.shape
        assert np.array_equal(np.asarray(restored.dataobj), np.asarray(labels.dataobj))
        assert np.allclose(restored.affine, labels.affine, atol=1e-4)


def test_las_prediction_maps_back_to_original_grid():
    image, labels = consensus_phantom(orientation="LPS")
    las_img, original = to_las_image(image)
    assert original == "LPS"
    assert axcodes(las_img) == "LAS"
    # A prediction that copies the LAS labels must return to the LPS grid.
    las_labels, _ = to_las_image(labels, dtype=np.float32)
    pred = nib.Nifti1Image(np.rint(np.asarray(las_labels.dataobj)).astype(np.uint8), las_labels.affine)
    back = from_las_to_reference(pred, labels)
    assert back.shape == labels.shape
    assert np.array_equal(np.asarray(back.dataobj), np.asarray(labels.dataobj))
    assert np.allclose(back.affine, labels.affine, atol=1e-4)


def test_schema_files_and_aliases():
    consensus = load_schema("shoulder_task05_consensus_15")
    assert consensus["labels"]["bone_humerus"] == 1
    assert consensus["labels"]["muscle_triceps_brachii"] == 15
    assert len([k for k in consensus["labels"] if k != "background"]) == 15
    merged = load_schema("shoulder_atlas_task05_merged")
    mapped = label_map(merged)
    assert mapped["bone_humerus"] == 1
    master = load_schema("shoulder_master_v1")
    assert master["labels"] == merged["labels"]
    assert master["colors"] == merged["colors"]
    assert master["labels"]["lateral_clavicle_20mm"] == 18
    assert master["labels"]["coracoid"] == 20
    assert load_schema()["schema_id"] == "shoulder_master_v1"
    bones = load_schema("shoulder_bones5_v3_1")
    assert set(bones["labels"]) >= {"acromion", "coracoid", "glenoid"}
    assert allowed_values(consensus) == set(range(16))
    assert allowed_values(master) == set(range(21))


def test_native_maps_cover_consensus_muscles():
    raw = np.zeros((3, 3, 3), np.int16)
    raw[0, 0, 0] = 9
    raw[1, 1, 1] = 2101
    labels = {k: v for k, v in CONSENSUS_LABELS.items() if k != "background"}
    assert map_to_schema(raw, "armslab", labels)[0, 0, 0] == labels["muscle_supraspinatus"]
    assert map_to_schema(raw, "musclemap", labels)[1, 1, 1] == labels["muscle_supraspinatus"]


def test_rule_report_on_consensus_phantom(tmp_path):
    image_path, label_path = save_phantom(tmp_path, orientation="RAS")
    report = check_segmentation(label_path, image_path)
    text = format_report(report)
    assert report["schema"] == "consensus15"
    assert "expert" in report["note"].lower() or report["expert_verified"] is False
    assert "QC:" in text
    assert not any(item["severity"] == "FAIL" for item in report["findings"])


def test_rule_report_flags_unknown_label(tmp_path):
    image, labels = consensus_phantom()
    data = np.asarray(labels.dataobj).copy()
    data[0, 0, 0] = 42
    bad = tmp_path / "bad.nii.gz"
    nib.save(nib.Nifti1Image(data, labels.affine), str(bad))
    image_path = tmp_path / "image.nii.gz"
    nib.save(image, str(image_path))
    report = check_segmentation(bad, image_path)
    assert report["study_qc"] == "FAIL"
    assert any(item["rule"] == "label_values" for item in report["findings"])


def test_bones5_unresolved_cutoff_is_reported(tmp_path):
    labels = bones5_phantom()
    path = tmp_path / "bones5.nii.gz"
    nib.save(labels, str(path))
    report = check_segmentation(path)
    assert report["schema"] == "bones5"
    assert any(item["rule"] == "cutoff_planes" and item["severity"] == "WARN" for item in report["findings"])
    try:
        plane_from_dict("A", {"status": "unresolved", "point_mm": None, "normal": None})
    except ValueError as exc:
        assert "unresolved" in str(exc)
    else:
        raise AssertionError("unresolved plane must not be invented")


def test_exchange_rejects_bad_label_and_shape(tmp_path):
    image_path, label_path = save_phantom(tmp_path)
    ok = validate_pair(image_path, label_path)
    assert ok["ok"]
    assert ok["schema_id"] == "shoulder_master_v1"
    image = nib.load(str(image_path))
    labels = nib.load(str(label_path))
    data = np.asarray(labels.dataobj).copy()
    data[1, 1, 1] = 16
    fragment = tmp_path / "fragment.nii.gz"
    nib.save(nib.Nifti1Image(data, labels.affine), str(fragment))
    assert validate_pair(image_path, fragment)["ok"]
    legacy = validate_pair(image_path, fragment, schema_id="shoulder_task05_consensus_15")
    assert not legacy["ok"]
    data[1, 1, 1] = 21
    bad = tmp_path / "bad_label.nii.gz"
    nib.save(nib.Nifti1Image(data, labels.affine), str(bad))
    rejected = validate_pair(image_path, bad)
    assert not rejected["ok"]
    small = nib.Nifti1Image(np.zeros((4, 4, 4), np.uint8), image.affine)
    small_path = tmp_path / "small.nii.gz"
    nib.save(small, str(small_path))
    shape_check = validate_pair(image_path, small_path)
    assert not shape_check["ok"]


def test_discover_skips_masks(tmp_path):
    image, labels = consensus_phantom()
    nib.save(image, str(tmp_path / "series_Ax.nii.gz"))
    mask_dir = tmp_path / "labels" / "final"
    mask_dir.mkdir(parents=True)
    nib.save(labels, str(mask_dir / "series_Ax.nii.gz"))
    nib.save(labels, str(tmp_path / "series_Ax_consensus.nii.gz"))
    found = discover(tmp_path)
    names = [item["case"] for item in found]
    assert names == ["series_Ax"]


def test_musclemap_axial_gate():
    image, _ = consensus_phantom(orientation="RAS")
    # Phantom spacing is largest on the third axis and the affine is axial RAS.
    assert is_axial_for_musclemap(image, "case__Ax_T1")
    assert not is_axial_for_musclemap(image, "case__Cor_T1")


def test_heal_and_corrector_on_phantom():
    _image, labels = consensus_phantom()
    data = np.asarray(labels.dataobj)
    healed, heal_report = heal_labels(data, (0.8, 0.8, 3.0))
    assert healed.shape == data.shape
    assert "joint_bridge_ok" in heal_report
    corrected, muscle_report = correct_muscles(healed, (0.8, 0.8, 3.0))
    assert corrected.shape == data.shape
    assert muscle_report["expert_verified"] is False
    # Bones stay bones or background changes only through the documented heal rule.
    assert set(np.unique(corrected)).issubset(set(range(16)))
