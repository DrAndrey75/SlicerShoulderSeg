"""Find NIfTI files and DICOM series. Mask folders and label maps are ignored.

DICOM case names never include PatientName.
"""
from __future__ import annotations

import re
from pathlib import Path

LOCALIZER_RE = re.compile(r"(?:^|__|_)loc(?:_|$)|localizer|scout|survey", re.IGNORECASE)
SKIP_DIR_NAMES = {
    "labels",
    "label",
    "masks",
    "mask",
    "original",
    "final",
    "consensus",
    "models",
    "work",
    "candidates",
    "outputs",
}
MASK_NAME_RE = re.compile(
    r"(consensus|label|labels|mask|seg|segmentation|single_source|dseg)",
    re.IGNORECASE,
)


def safe_name(text: str) -> str:
    text = re.sub(r"[^A-Za-z0-9._-]+", "_", text.strip()).strip("._")
    return text or "series"


def _skip_path(path: Path, root: Path) -> bool:
    try:
        parts = path.relative_to(root).parts
    except ValueError:
        parts = path.parts
    return any(part.lower() in SKIP_DIR_NAMES for part in parts[:-1])


def discover(root: Path) -> list[dict]:
    root = Path(root)
    cases = []
    seen = set()
    nifti = sorted(
        p
        for p in root.rglob("*")
        if p.is_file() and (p.name.endswith(".nii.gz") or p.name.endswith(".nii")) and not p.name.startswith(".")
    )
    for path in nifti:
        if _skip_path(path, root) or MASK_NAME_RE.search(path.name):
            continue
        case = path.name[:-7] if path.name.endswith(".nii.gz") else path.name[:-4]
        cases.append({"case": safe_name(case), "kind": "nifti", "path": str(path)})

    try:
        import SimpleITK as sitk
    except ImportError:
        sitk = None

    if sitk is not None:
        dirs = sorted({p.parent for p in root.rglob("*") if p.is_file()})
        for directory in dirs:
            if _skip_path(directory / "x", root):
                continue
            try:
                series_ids = sitk.ImageSeriesReader.GetGDCMSeriesIDs(str(directory)) or []
            except Exception:
                series_ids = []
            for series_id in series_ids:
                files = list(sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(directory), series_id))
                if len(files) < 3:
                    continue
                desc = ""
                try:
                    reader = sitk.ImageFileReader()
                    reader.SetFileName(files[0])
                    reader.ReadImageInformation()
                    for tag in ("0008|103e", "0018|1030"):
                        if reader.HasMetaDataKey(tag) and reader.GetMetaData(tag).strip():
                            desc = reader.GetMetaData(tag).strip()
                            break
                except Exception:
                    desc = ""
                # Never put PatientName into the case id.
                base = safe_name(f"{directory.name}__{desc or series_id[-8:]}")
                case = base
                n = 2
                while case in seen:
                    case = f"{base}_{n}"
                    n += 1
                seen.add(case)
                cases.append(
                    {
                        "case": case,
                        "kind": "dicom",
                        "path": str(directory),
                        "series_id": series_id,
                        "n_files": len(files),
                    }
                )

    names = {}
    for case in cases:
        if case["case"] in names and case["kind"] == "nifti":
            names[case["case"]] += 1
            case["case"] = f"{case['case']}_{names[case['case']]}"
        else:
            names.setdefault(case["case"], 1)
    return cases
