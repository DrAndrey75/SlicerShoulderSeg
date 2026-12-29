"""Datastore guard, config flag, default voting mode, and NIfTI-only discovery."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import nibabel as nib

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ShoulderSegLib.datastore import datastore_conflict
from ShoulderSegLib.discover import discover
from ShoulderSegLib.phantom import consensus_phantom
from ShoulderSegLib.settings import get_settings


def _cli(args, env=None):
    merged = os.environ.copy()
    if env:
        merged.update(env)
    return subprocess.run(
        [sys.executable, str(ROOT / "orchestrator" / "shoulder_consensus.py"), *args],
        capture_output=True,
        text=True,
        env=merged,
    )


def _task05_layout(root: Path) -> Path:
    task = root / "datasets" / "Task05_Shoulder_Clean"
    images = task / "images"
    (images / "labels" / "original").mkdir(parents=True)
    (images / "labels" / "final").mkdir(parents=True)
    (images / "datastore_v2.json").write_text("{}", encoding="utf-8")
    return task


def test_guard_refuses_task05_layout_and_symlink(tmp_path):
    task = _task05_layout(tmp_path)
    datasets = tmp_path / "datasets"
    assert datastore_conflict(task)
    assert datastore_conflict(datasets)
    assert datastore_conflict(task / "images")
    assert datastore_conflict(task / "images" / "labels" / "final")
    link = tmp_path / "datasets_link"
    link.symlink_to(datasets)
    assert datastore_conflict(link)
    assert datastore_conflict(link / "Task05_Shoulder_Clean")

    image, _labels = consensus_phantom()
    case_in = tmp_path / "input"
    case_in.mkdir()
    nib.save(image, str(case_in / "phantom_Ax.nii.gz"))
    for output in (task, datasets, link):
        proc = _cli(["--input", str(case_in), "--output", str(output), "--dry-run"])
        assert proc.returncode == 2, proc.stdout + proc.stderr
        assert "datastore" in (proc.stdout + proc.stderr)


def test_guard_refuses_imagestr_and_protected_root(tmp_path):
    images_tr = tmp_path / "nnunet" / "imagesTr"
    (images_tr / "labels").mkdir(parents=True)
    assert datastore_conflict(images_tr)
    assert datastore_conflict(tmp_path / "nnunet")

    protected = tmp_path / "datasets"
    protected.mkdir()
    output = protected / "shoulderseg_out"
    assert datastore_conflict(output, [protected])
    image, _labels = consensus_phantom()
    case_in = tmp_path / "input"
    case_in.mkdir()
    nib.save(image, str(case_in / "phantom_Ax.nii.gz"))
    proc = _cli(
        [
            "--input",
            str(case_in),
            "--output",
            str(output),
            "--protected-root",
            str(protected),
            "--dry-run",
        ]
    )
    assert proc.returncode == 2
    assert "protected root" in (proc.stdout + proc.stderr)

    safe = tmp_path / "safe_out"
    assert datastore_conflict(safe) is None


def test_config_flag_and_home_is_not_created(tmp_path, monkeypatch):
    home = tmp_path / "home_should_stay_absent"
    cfg = tmp_path / "custom.json"
    cfg.write_text(json.dumps({"gpu": 4}), encoding="utf-8")
    monkeypatch.setenv("SHOULDERSEG_HOME", str(home))
    monkeypatch.delenv("SHOULDERSEG_CONFIG", raising=False)
    settings = get_settings()
    assert settings["gpu"] == 0
    assert not home.exists()

    image, _labels = consensus_phantom()
    case_in = tmp_path / "input"
    case_in.mkdir()
    nib.save(image, str(case_in / "phantom_Ax.nii.gz"))
    out = tmp_path / "out"
    proc = _cli(
        ["--input", str(case_in), "--output", str(out), "--config", str(cfg), "--dry-run"],
        env={"SHOULDERSEG_HOME": str(home), "SHOULDERSEG_CONFIG": ""},
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "GPU: 4" in proc.stdout
    assert "Voting: unagreed=flag" in proc.stdout
    assert not home.exists()


def test_nifti_only_discovery_skips_gdcm(tmp_path):
    image, _labels = consensus_phantom()
    case_in = tmp_path / "input"
    case_in.mkdir()
    nib.save(image, str(case_in / "PDFS_Ax.nii.gz"))
    found = discover(case_in)
    assert [item["case"] for item in found] == ["PDFS_Ax"]
    assert found[0]["kind"] == "nifti"

    out = tmp_path / "out"
    proc = _cli(["--input", str(case_in), "--output", str(out), "--dry-run"])
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "No Series were found" not in (proc.stdout + proc.stderr)
    assert "PDFS_Ax" in proc.stdout


def test_help_shows_flag_default():
    proc = subprocess.run(
        [sys.executable, str(ROOT / "orchestrator" / "shoulder_consensus.py"), "--help"],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0
    assert "flag" in proc.stdout
    assert "--config" in proc.stdout
