"""Cross-series harmonisation on synthetic phantoms. No patient data."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ShoulderSegLib.cross_series import harmonise_study, rotation_angle_deg
from ShoulderSegLib.discover import attach_study_groups, group_by_study_side, load_manifest
from ShoulderSegLib.geometry_io import resample_to_grid
from ShoulderSegLib.phantom import consensus_phantom
from ShoulderSegLib.schema_convert import task05_to_master_rest


def _rotation_z(degrees: float) -> np.ndarray:
    theta = np.radians(degrees)
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _master_from_phantom():
    image, labels = consensus_phantom(shape=(64, 56, 48), spacing=(0.5, 0.5, 0.5))
    master = task05_to_master_rest(np.asarray(labels.dataobj))
    # An asymmetric scapular process makes a rotation distinguishable from a translation.
    master[40:52, 8:14, 30:40] = 2
    master[46:58, 6:10, 34:44] = 2
    image_data = np.asarray(image.dataobj).copy()
    image_data[master > 0] = np.maximum(image_data[master > 0], 180)
    image = nib.Nifti1Image(image_data.astype(np.float32), image.affine)
    return image, master


def _moved(image, labels, rotation, translation):
    """Build a moving series whose registration transform maps it back to the reference."""
    inverse = rotation.T
    inverse_t = -inverse @ translation
    moved = resample_to_grid(labels, image.affine, image.shape[:3], image.affine, inverse, inverse_t, order=0).astype(np.uint8)
    moved_image = resample_to_grid(np.asarray(image.dataobj), image.affine, image.shape[:3], image.affine, inverse, inverse_t, order=1)
    return nib.Nifti1Image(moved_image.astype(np.float32), image.affine), nib.Nifti1Image(moved, image.affine)


def _item(case, image, labels, path):
    nib.save(labels, str(path))
    return {"case": case, "image": image, "labels": labels, "label_path": path}


def test_recovers_known_shift_and_rotation(tmp_path):
    image, master = _master_from_phantom()
    rotation = _rotation_z(5.0)
    translation = np.array([4.0, -3.0, 1.5])
    moved_image, moved_labels = _moved(image, master, rotation, translation)
    ref_path = tmp_path / "ref.nii.gz"
    mov_path = tmp_path / "mov.nii.gz"
    series = [
        _item("visit_T1_Cor", image, nib.Nifti1Image(master, image.affine), ref_path),
        _item("visit_PD_Sag", moved_image, moved_labels, mov_path),
    ]
    report = harmonise_study(series, tmp_path / "study")
    record = report["series"]["visit_PD_Sag"]["bone_transform"]
    recovered_t = np.asarray(record["translation"], float)
    recovered_r = np.asarray(record["rotation"], float)
    assert np.linalg.norm(recovered_t - translation) <= 0.5
    assert rotation_angle_deg(recovered_r @ rotation.T) <= 1.0
    assert (tmp_path / "study" / "visit_PD_Sag" / "harmonised.nii.gz").is_file()
    assert (tmp_path / "study" / "report.md").is_file()
    text = (tmp_path / "study" / "report.md").read_text(encoding="utf-8")
    assert "Physician review" in text


def test_differing_fov_does_not_crash(tmp_path):
    image, master = _master_from_phantom()
    cropped = master.copy()
    cropped[:6, :, :] = 0
    cropped_image = np.asarray(image.dataobj).copy()
    cropped_image[:6, :, :] = 0
    report = harmonise_study(
        [
            _item("ref_Cor", image, nib.Nifti1Image(master, image.affine), tmp_path / "fov_ref.nii.gz"),
            _item(
                "crop_Sag",
                nib.Nifti1Image(cropped_image.astype(np.float32), image.affine),
                nib.Nifti1Image(cropped, image.affine),
                tmp_path / "fov_crop.nii.gz",
            ),
        ],
        tmp_path / "fov",
    )
    assert report["pairs"]
    assert (tmp_path / "fov" / "crop_Sag" / "harmonised.nii.gz").is_file()


def test_empty_mask_and_single_series(tmp_path):
    image, master = _master_from_phantom()
    empty = nib.Nifti1Image(np.zeros(master.shape, np.uint8), image.affine)
    report = harmonise_study(
        [
            _item("only_Cor", image, nib.Nifti1Image(master, image.affine), tmp_path / "only.nii.gz"),
        ],
        tmp_path / "single",
    )
    assert report["mode"] == "single_series_passthrough"
    saved = np.asarray(nib.load(str(tmp_path / "single" / "only_Cor" / "harmonised.nii.gz")).dataobj)
    assert np.array_equal(saved, master)

    report = harmonise_study(
        [
            _item("ref_Cor", image, nib.Nifti1Image(master, image.affine), tmp_path / "ref2.nii.gz"),
            _item("empty_Ax", image, empty, tmp_path / "empty.nii.gz"),
        ],
        tmp_path / "with_empty",
    )
    assert "empty_mask" in report["series"]["empty_Ax"]["flags"]
    empty_out = np.asarray(nib.load(str(tmp_path / "with_empty" / "empty_Ax" / "harmonised.nii.gz")).dataobj)
    assert int(empty_out.sum()) == 0


def test_rare_muscle_is_retained(tmp_path):
    image, master = _master_from_phantom()
    assert (master == 8).any()
    other = master.copy()
    other[other == 8] = 0
    report = harmonise_study(
        [
            _item("ref_Cor", image, nib.Nifti1Image(master, image.affine), tmp_path / "a.nii.gz"),
            _item("other_Sag", image, nib.Nifti1Image(other, image.affine), tmp_path / "b.nii.gz"),
            _item("third_Ax", image, nib.Nifti1Image(other, image.affine), tmp_path / "c.nii.gz"),
        ],
        tmp_path / "muscles",
    )
    kept = np.asarray(nib.load(str(tmp_path / "muscles" / "ref_Cor" / "harmonised.nii.gz")).dataobj)
    original = np.asarray(nib.load(str(tmp_path / "muscles" / "ref_Cor" / "consensus_per_series.nii.gz")).dataobj)
    assert (original == 8).any()
    assert (kept == 8).any()
    flags = report["series"]["ref_Cor"]["flags"]
    if not np.array_equal(kept == 8, original == 8) or "muscle_retained_unagreed" in flags:
        assert (kept == 8).any()


def test_clavicle_only_shift_does_not_move_the_series(tmp_path):
    image, master = _master_from_phantom()
    moved = master.copy()
    clavicle = np.isin(master, (3, 18))
    moved[clavicle] = 0
    shifted = np.zeros_like(master)
    shifted[8:, :, :] = np.where(clavicle[:-8, :, :], master[:-8, :, :], 0)
    free = moved == 0
    moved[free & (shifted > 0)] = shifted[free & (shifted > 0)]
    report = harmonise_study(
        [
            _item("ref_T1_Cor", image, nib.Nifti1Image(master, image.affine), tmp_path / "clav_ref.nii.gz"),
            _item("mov_PD_Cor", image, nib.Nifti1Image(moved, image.affine), tmp_path / "clav_mov.nii.gz"),
        ],
        tmp_path / "clavicle",
    )
    record = report["series"]["mov_PD_Cor"]
    transform = record["bone_transform"]
    assert transform.get("source") != "clavicle"
    assert transform.get("source") in {"joint", "scapula", "humerus", "identity"}
    translation = np.asarray(transform["translation"], float)
    assert float(np.linalg.norm(translation)) < 1.5
    before = record["before"]["dice_bones_vs_reference"]
    after = record["after"]["dice_bones_vs_reference"]
    assert after + 1e-3 >= before
    assert after > 0.70
    clavicle_record = (record.get("bone_registration") or {}).get("clavicle") or {}
    if clavicle_record.get("applied"):
        assert clavicle_record.get("model") != "identity"


def _clavicle_series(shift_y: int = 0):
    shape = (40, 110, 24)
    labels = np.zeros(shape, np.uint8)
    labels[18:22, 8:78, 10:14] = 3
    labels[16:28, 2:10, 6:18] = 2
    labels[20:28, 20:30, 8:16] = 1
    if shift_y:
        clavicle = labels == 3
        labels[clavicle] = 0
        labels[:, shift_y:, :][clavicle[:, :-shift_y, :]] = 3
    affine = np.diag([1.0, 1.0, 1.0, 1.0])
    image = np.zeros(shape, np.float32)
    image[labels > 0] = 180
    return nib.Nifti1Image(image, affine), nib.Nifti1Image(labels, affine), labels


def test_shifted_clavicle_keeps_a_lateral_20mm_fragment(tmp_path):
    ref_image, ref_labels, ref_arr = _clavicle_series(0)
    mov_image, mov_labels, mov_arr = _clavicle_series(20)
    report = harmonise_study(
        [
            _item("ref_T1_Cor", ref_image, ref_labels, tmp_path / "shift_ref.nii.gz"),
            _item("mov_PD_Ax", mov_image, mov_labels, tmp_path / "shift_mov.nii.gz"),
        ],
        tmp_path / "shift",
    )
    for case, original in (("ref_T1_Cor", ref_arr), ("mov_PD_Ax", mov_arr)):
        harmonised = np.asarray(nib.load(str(tmp_path / "shift" / case / "harmonised.nii.gz")).dataobj)
        clavicle = np.isin(original, (3, 18))
        lateral = harmonised == 18
        rest = harmonised == 3
        assert lateral.any(), case
        assert rest.any(), case
        assert int(lateral.sum()) < int(clavicle.sum())
        assert int(lateral.sum()) <= 0.6 * int(clavicle.sum())
        assert np.array_equal(lateral | rest, clavicle)
        # The lateral fragment stays at the end nearer the scapula of that series.
        assert np.argwhere(lateral)[:, 1].mean() < np.argwhere(rest)[:, 1].mean()
        assert report["series"][case]["split"]["fragments"]["M"]["reason"] == "carved"


def _paint_fragments(master):
    painted = master.copy()
    humerus = np.argwhere(master == 1)
    painted[master == 1] = 1
    painted[tuple(humerus[humerus[:, 2] >= np.median(humerus[:, 2])].T)] = 16
    scapula = master == 2
    coords = np.argwhere(scapula)
    painted[scapula] = 2
    painted[tuple(coords[coords[:, 1] <= np.quantile(coords[:, 1], 0.25)].T)] = 17
    painted[tuple(coords[coords[:, 0] >= np.quantile(coords[:, 0], 0.75)].T)] = 19
    painted[tuple(coords[coords[:, 2] >= np.quantile(coords[:, 2], 0.75)].T)] = 20
    # Later writes can overlap. Keep one label per voxel and require every fragment.
    painted[scapula & (master == 2) & (painted == 2)] = 2
    return painted


def test_per_series_fragments_stay_non_empty(tmp_path):
    image, master = _master_from_phantom()
    painted = _paint_fragments(master)
    for label in (16, 17, 19, 20):
        assert (painted == label).any(), label
    other = painted.copy()
    report = harmonise_study(
        [
            _item("ref_T1_Cor", image, nib.Nifti1Image(painted, image.affine), tmp_path / "frag_ref.nii.gz"),
            _item("mov_PD_Sag", image, nib.Nifti1Image(other, image.affine), tmp_path / "frag_mov.nii.gz"),
        ],
        tmp_path / "fragments",
    )
    for case in ("ref_T1_Cor", "mov_PD_Sag"):
        harmonised = np.asarray(nib.load(str(tmp_path / "fragments" / case / "harmonised.nii.gz")).dataobj)
        for label in (16, 17, 19, 20):
            assert (harmonised == label).any(), (case, label, report["series"][case]["split"])


def test_cross_series_report_records_scapula_planes(tmp_path):
    from test_master_schema_split import _scapula_process_phantom

    labels, affine = _scapula_process_phantom()
    image = np.zeros(labels.shape, np.float32)
    image[labels > 0] = 180
    image_nii = nib.Nifti1Image(image, affine)
    label_nii = nib.Nifti1Image(labels, affine)
    report = harmonise_study(
        [
            _item("ref_T1_Cor", image_nii, label_nii, tmp_path / "scap_ref.nii.gz"),
            _item("mov_PD_Sag", image_nii, nib.Nifti1Image(labels.copy(), affine), tmp_path / "scap_mov.nii.gz"),
        ],
        tmp_path / "scapula",
    )
    for name in ("G", "A", "C"):
        plane = report["shared_planes"][name]
        assert plane["point_mm"] and plane["normal"]
    for case in ("ref_T1_Cor", "mov_PD_Sag"):
        harmonised = np.asarray(nib.load(str(tmp_path / "scapula" / case / "harmonised.nii.gz")).dataobj)
        split = report["series"][case]["split"]
        for label, name in ((17, "G"), (19, "A"), (20, "C")):
            assert (harmonised == label).any(), (case, label, split)
            assert split["fragments"][name]["point_mm"]
            assert split["fragments"][name]["normal"]
        acromion = np.argwhere(harmonised == 19).mean(axis=0)
        coracoid = np.argwhere(harmonised == 20).mean(axis=0)
        glenoid = np.argwhere(harmonised == 17).mean(axis=0)
        assert acromion[0] > glenoid[0]
        assert coracoid[1] > glenoid[1]
        assert not np.any((harmonised == 17) & (harmonised == 19))


def test_tilted_source_frame_is_skipped(monkeypatch):
    from ShoulderSegLib import cross_series

    upright = {
        "case": "upright_Cor",
        "whole_ref": np.zeros((4, 4, 4), np.uint8),
        "ref_affine": np.eye(4),
        "clavicle_ref": np.zeros((4, 4, 4), bool),
        "scapula_ref": np.zeros((4, 4, 4), bool),
        "bone_voxels": 10,
    }
    tilted = dict(upright)
    tilted["case"] = "tilted_Cor"
    tilted["bone_voxels"] = 30
    upright_b = dict(upright)
    upright_b["case"] = "upright_b_Cor"
    upright_b["bone_voxels"] = 12

    def fake_axis(item):
        if item["case"] == "tilted_Cor":
            return np.array([-0.307, 0.351, -0.885])
        return np.array([-0.84, 0.54, -0.03])

    def fake_hints(labels, affine):
        return {"seed_planes": {"H": {"point_mm": [0.0, 0.0, 0.0], "normal": [0.0, 0.0, 1.0]}}, "frame": {}}

    def fake_planes(labels, affine):
        return {
            "G": {"point_mm": [1.0, 0.0, 0.0], "normal": [1.0, 0.0, 0.0]},
            "A": {"point_mm": [0.0, 1.0, 0.0], "normal": [0.0, 1.0, 0.0]},
            "C": {"point_mm": [0.0, 0.0, 1.0], "normal": [0.0, 0.0, 1.0]},
        }

    monkeypatch.setattr(cross_series, "_series_lateral_axis", fake_axis)
    monkeypatch.setattr(cross_series, "local_geometry_hints", fake_hints)
    monkeypatch.setattr("ShoulderSegLib.scapula_fragments.estimate_scapula_planes", fake_planes)
    planes, flags = cross_series.shared_planes({"Cor": [tilted, upright, upright_b]})
    assert "source_frame_tilted" in flags
    assert planes["G"]["source_case"] != "tilted_Cor"
    assert planes["A"]["source_case"] != "tilted_Cor"
    assert planes["C"]["source_case"] != "tilted_Cor"
    assert planes["G"]["source_case"] in {"upright_Cor", "upright_b_Cor"}


def _tilt_frame_60(frame):
    """Rotate a built frame 60 degrees and park the glenoid centre on the acromion."""
    import copy

    # The phantom lateral axis is nearly +Z, so rotate about X to move L by 60 degrees.
    theta = np.radians(60.0)
    cosine, sine = np.cos(theta), np.sin(theta)
    rotation = np.array([[1.0, 0.0, 0.0], [0.0, cosine, -sine], [0.0, sine, cosine]])
    tilted = copy.copy(frame)
    tilted.L = rotation @ np.asarray(frame.L, float)
    tilted.A = rotation @ np.asarray(frame.A, float)
    tilted.S = rotation @ np.asarray(frame.S, float)
    tilted.shaft_axis = rotation @ np.asarray(frame.shaft_axis, float)
    # Index order of the phantom is superior, anterior, lateral. RAS follows that affine.
    tilted.glenoid_center = np.array([52.0, 36.0, 52.0])
    tilted.affine = np.asarray(frame.affine, float)
    return tilted


def test_tilted_target_frame_uses_mapped_source_frame(tmp_path, monkeypatch):
    from ShoulderSegLib.bone_split import split_to_master
    from ShoulderSegLib.scapula_fragments import estimate_scapula_planes
    from ShoulderSegLib.stage4 import shoulder_frame
    from test_master_schema_split import _scapula_process_phantom

    labels, affine = _scapula_process_phantom()
    tilted_labels = labels.copy()
    # A corner marker lets the frame builder recognise this series. It stays off the joint.
    tilted_labels[1, 1, 1] = 1
    real_build = shoulder_frame.build_frame

    def tilted_build(bones, frame_affine, zooms):
        built = real_build(bones, frame_affine, zooms)
        if np.asarray(bones)[1, 1, 1] == 1:
            return _tilt_frame_60(built)
        return built

    monkeypatch.setattr(shoulder_frame, "build_frame", tilted_build)
    monkeypatch.setattr("ShoulderSegLib.scapula_fragments.build_frame", tilted_build)

    # The rotated frame alone must not be trusted to place the scapular fragments.
    bad = tilted_build(tilted_labels, affine, (1.0, 1.0, 1.0))
    from ShoulderSegLib.scapula_fragments import axis_angle_deg

    upright = real_build(labels, affine, (1.0, 1.0, 1.0))
    assert axis_angle_deg(bad.L, upright.L) > 50.0
    bad_planes = estimate_scapula_planes(tilted_labels, affine, frame=bad)
    bad_master, _bad_report = split_to_master(tilted_labels, affine, bad_planes, frame=bad)
    bad_ok = all((bad_master == label).any() for label in (17, 19, 20))
    if bad_ok:
        head = np.argwhere(labels == 1).mean(axis=0)
        glenoid_c = np.argwhere(bad_master == 17).mean(axis=0)
        acromion_c = np.argwhere(bad_master == 19).mean(axis=0)
        bad_ok = glenoid_c[2] < head[2] and acromion_c[0] > head[0] and acromion_c[2] > glenoid_c[2]
    assert not bad_ok

    image = np.zeros(labels.shape, np.float32)
    image[labels > 0] = 180
    tilted_image = image.copy()
    tilted_image[1, 1, 1] = 180
    image_nii = nib.Nifti1Image(image, affine)
    report = harmonise_study(
        [
            _item("ref_T1_Cor", image_nii, nib.Nifti1Image(labels, affine), tmp_path / "tilt_ref.nii.gz"),
            _item("upright_PD_Cor", image_nii, nib.Nifti1Image(labels.copy(), affine), tmp_path / "tilt_up.nii.gz"),
            _item("mov_T2_Cor", nib.Nifti1Image(tilted_image, affine), nib.Nifti1Image(tilted_labels, affine), tmp_path / "tilt_mov.nii.gz"),
        ],
        tmp_path / "tilted",
    )
    assert "source_frame_tilted" in report["series"]["mov_T2_Cor"]["flags"]
    assert report["series"]["mov_T2_Cor"]["mapped_frame"] is True
    assert report["shared_frame_source"] in {"ref_T1_Cor", "upright_PD_Cor"}
    harmonised = np.asarray(nib.load(str(tmp_path / "tilted" / "mov_T2_Cor" / "harmonised.nii.gz")).dataobj)
    for label in (17, 19, 20):
        assert (harmonised == label).any(), (label, report["series"]["mov_T2_Cor"]["split"])
    head = np.argwhere(labels == 1).mean(axis=0)
    glenoid_c = np.argwhere(harmonised == 17).mean(axis=0)
    acromion_c = np.argwhere(harmonised == 19).mean(axis=0)
    coracoid_c = np.argwhere(harmonised == 20).mean(axis=0)
    assert glenoid_c[2] < head[2]
    assert acromion_c[0] > head[0]
    assert acromion_c[2] > glenoid_c[2]
    assert coracoid_c[1] > glenoid_c[1]
    assert coracoid_c[1] > acromion_c[1]
    assert report["series"]["mov_T2_Cor"]["split"]["fragments"]["A"]["reason"] == "carved"


def test_manifest_groups_left_and_right(tmp_path):
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("case,study,side\nseries_a,visit1,L\nseries_b,visit1,R\n", encoding="utf-8")
    cases = [
        {"case": "series_a", "kind": "nifti", "path": "series_a.nii.gz"},
        {"case": "series_b", "kind": "nifti", "path": "series_b.nii.gz"},
    ]
    grouped = group_by_study_side(attach_study_groups(cases, load_manifest(manifest)))
    assert set(grouped) == {("visit1", "left"), ("visit1", "right")}
