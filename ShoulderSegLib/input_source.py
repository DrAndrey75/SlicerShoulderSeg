"""Accept a series folder, one NIfTI file, or a zip archive as consensus input."""
from __future__ import annotations

import zipfile
from pathlib import Path

from .discover import discover, safe_name


def classify_input(path: Path) -> str:
    path = Path(path)
    if path.is_dir():
        return "dir"
    name = path.name.lower()
    if path.is_file() and (name.endswith(".nii") or name.endswith(".nii.gz")):
        return "nifti"
    if path.is_file() and name.endswith(".zip"):
        return "zip"
    return "unsupported"


def safe_extract_zip(archive: Path, dest: Path) -> Path:
    """Extract a zip, refusing absolute paths and parent-directory escapes."""
    archive = Path(archive)
    dest = Path(dest)
    from .datastore import refuse_write

    refuse_write(dest)
    dest.mkdir(parents=True, exist_ok=True)
    root = dest.resolve()
    with zipfile.ZipFile(archive) as handle:
        for info in handle.infolist():
            target = (dest / info.filename).resolve()
            if target != root and root not in target.parents:
                raise RuntimeError(f"refusing zip member outside the destination: {info.filename}")
        handle.extractall(dest)
    return dest


def prepare_input(path: Path, staging: Path | None = None) -> tuple[Path, list[dict]]:
    """Return the folder that was scanned and the discovered series."""
    path = Path(path).expanduser().resolve()
    kind = classify_input(path)
    if kind == "dir":
        return path, discover(path)
    if kind == "nifti":
        case = path.name[:-7] if path.name.endswith(".nii.gz") else path.name[:-4]
        return path.parent, [{"case": safe_name(case), "kind": "nifti", "path": str(path)}]
    if kind == "zip":
        if staging is None:
            raise RuntimeError("a zip input needs a staging folder")
        extracted = safe_extract_zip(path, Path(staging))
        return extracted, discover(extracted)
    raise RuntimeError(f"input must be a folder, a NIfTI file, or a zip archive: {path}")
