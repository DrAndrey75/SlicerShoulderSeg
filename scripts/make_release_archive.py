#!/usr/bin/env python3
"""Build a no-build release archive of the scripted extension."""
from __future__ import annotations

import argparse
import tarfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INCLUDE = [
    "CMakeLists.txt",
    "LICENSE",
    "LICENSE.txt",
    "NOTICE",
    "README.md",
    "CHANGELOG.md",
    "CONTRIBUTING.md",
    "CITATION.cff",
    "install_shoulderseg.py",
    ".zenodo.json",
    "TESTING_ON_SERVER.md",
    "SlicerShoulderSeg.png",
    "Screenshots",
    "Consensus",
    "ShoulderProtocol",
    "ShoulderRefine",
    "MONAILabelExchange",
    "ModelInstaller",
    "ShoulderSegLib",
    "Resources",
    "orchestrator",
    "monailabel",
    "docs",
    "extensions-index",
    "environment",
    "scripts",
    "Testing",
]
SKIP_PARTS = {"__pycache__", ".pytest_cache", ".git"}
SKIP_SUFFIXES = {".pyc", ".nii", ".gz", ".nrrd", ".dcm"}


def _keep(path: Path) -> bool:
    if any(part in SKIP_PARTS for part in path.parts):
        return False
    if path.suffix in {".pyc"}:
        return False
    if path.name.endswith(".nii.gz"):
        return False
    return True


def iter_files():
    for name in INCLUDE:
        path = ROOT / name
        if path.is_file() and _keep(path):
            yield path
        elif path.is_dir():
            for child in sorted(path.rglob("*")):
                if child.is_file() and _keep(child):
                    yield child


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--version", default="0.3.0")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"SlicerShoulderSeg-{args.version}"
    tar_path = args.out_dir / f"{prefix}.tar.gz"
    zip_path = args.out_dir / f"{prefix}.zip"
    files = list(iter_files())
    with tarfile.open(tar_path, "w:gz") as tar:
        for path in files:
            tar.add(path, arcname=f"{prefix}/{path.relative_to(ROOT)}")
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in files:
            zf.write(path, arcname=f"{prefix}/{path.relative_to(ROOT)}")
    print(tar_path)
    print(zip_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
