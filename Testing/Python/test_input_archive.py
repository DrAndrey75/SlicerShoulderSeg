"""CLI accepts a zip archive and a single NIfTI file. Synthetic data only."""
from __future__ import annotations

import subprocess
import sys
import zipfile
from pathlib import Path

import nibabel as nib

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ShoulderSegLib.phantom import consensus_phantom


def _cli(args):
    return subprocess.run(
        [sys.executable, str(ROOT / "orchestrator" / "shoulder_consensus.py"), *args],
        capture_output=True,
        text=True,
    )


def test_dry_run_zip_and_single_nifti(tmp_path):
    image, _labels = consensus_phantom()
    nifti = tmp_path / "phantom_Ax.nii.gz"
    nib.save(image, str(nifti))
    archive = tmp_path / "series.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        handle.write(nifti, arcname="phantom_Ax.nii.gz")

    out = tmp_path / "out_zip"
    zipped = _cli(["--input", str(archive), "--output", str(out), "--dry-run"])
    assert zipped.returncode == 0, zipped.stdout + zipped.stderr
    assert "phantom_Ax" in zipped.stdout

    single = _cli(["--input", str(nifti), "--output", str(tmp_path / "out_nii"), "--dry-run"])
    assert single.returncode == 0, single.stdout + single.stderr
    assert "phantom_Ax" in single.stdout


def test_cross_series_requires_separate_output(tmp_path):
    folder = tmp_path / "input"
    folder.mkdir()
    proc = _cli(
        [
            "--input",
            str(folder),
            "--output",
            str(tmp_path / "output"),
            "--cross-series",
            "--dry-run",
        ]
    )
    assert proc.returncode == 2
    assert "--cross-output" in proc.stdout
