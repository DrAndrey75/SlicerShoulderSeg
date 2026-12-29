"""Find NIfTI files and DICOM series. Mask folders and label maps are ignored.

DICOM case names never include PatientName.
Study grouping uses a manifest for NIfTI and StudyInstanceUID plus laterality for DICOM.
"""
from __future__ import annotations

import csv
import json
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


def _looks_like_dicom(path: Path) -> bool:
    name = path.name.lower()
    if name.endswith((".nii", ".nii.gz", ".json", ".txt", ".csv", ".md", ".png", ".jpg", ".npy", ".npz")):
        return False
    if name.endswith((".dcm", ".dicom", ".ima")):
        return True
    try:
        with path.open("rb") as handle:
            preamble = handle.read(132)
    except OSError:
        return False
    return len(preamble) >= 132 and preamble[128:132] == b"DICM"


def _directory_has_dicom(directory: Path) -> bool:
    try:
        children = list(directory.iterdir())
    except OSError:
        return False
    return any(child.is_file() and _looks_like_dicom(child) for child in children)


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
            # NIfTI-only folders must not be passed to GDCM. It prints "No Series were found".
            if not _directory_has_dicom(directory):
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
                meta = _dicom_study_meta(files[0])
                cases.append(
                    {
                        "case": case,
                        "kind": "dicom",
                        "path": str(directory),
                        "series_id": series_id,
                        "n_files": len(files),
                        **meta,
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


def normalize_side(value: str | None) -> str:
    text = (value or "").strip().lower()
    if text in {"l", "left"}:
        return "left"
    if text in {"r", "right"}:
        return "right"
    return "unknown"


def _dicom_study_meta(path: str) -> dict:
    meta = {"study_id": "", "side": "unknown", "frame_of_reference_uid": ""}
    try:
        import SimpleITK as sitk

        reader = sitk.ImageFileReader()
        reader.SetFileName(path)
        reader.ReadImageInformation()
        if reader.HasMetaDataKey("0020|000d"):
            meta["study_id"] = reader.GetMetaData("0020|000d").strip()
        side = ""
        for tag in ("0020|0060", "0020|0062"):
            if reader.HasMetaDataKey(tag) and reader.GetMetaData(tag).strip():
                side = reader.GetMetaData(tag).strip()
                break
        meta["side"] = normalize_side(side)
        if reader.HasMetaDataKey("0020|0052"):
            meta["frame_of_reference_uid"] = reader.GetMetaData("0020|0052").strip()
    except Exception:
        return meta
    return meta


def load_manifest(path: Path) -> dict[str, dict]:
    """Load a NIfTI study manifest. Keys are case names or file names."""
    path = Path(path)
    rows = []
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and "series" in data:
            data = data["series"]
        if isinstance(data, dict):
            rows = [{"case": key, **(value if isinstance(value, dict) else {"study": value})} for key, value in data.items()]
        elif isinstance(data, list):
            rows = data
        else:
            raise ValueError("manifest JSON must be a list or an object")
    else:
        with path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
    manifest = {}
    for row in rows:
        key = str(row.get("case") or row.get("path") or row.get("file") or "").strip()
        if not key:
            continue
        manifest[key] = {
            "study_id": str(row.get("study") or row.get("study_id") or "").strip(),
            "side": normalize_side(str(row.get("side") or row.get("laterality") or "")),
        }
        manifest[Path(key).name] = manifest[key]
    return manifest


def find_manifest(root: Path, explicit: Path | None = None) -> Path | None:
    if explicit is not None:
        return Path(explicit)
    for name in ("manifest.json", "manifest.csv"):
        candidate = Path(root) / name
        if candidate.is_file():
            return candidate
    return None


def attach_study_groups(cases: list[dict], manifest: dict[str, dict] | None = None) -> list[dict]:
    """Attach study_id and side. NIfTI series without a manifest stay ungrouped."""
    manifest = manifest or {}
    attached = []
    for case in cases:
        item = dict(case)
        key_hit = manifest.get(item["case"]) or manifest.get(Path(item.get("path", "")).name)
        if item.get("kind") == "nifti":
            if key_hit and key_hit.get("study_id"):
                item["study_id"] = key_hit["study_id"]
                item["side"] = key_hit.get("side") or "unknown"
            else:
                item["study_id"] = item["case"]
                item["side"] = "unknown"
                item["ungrouped"] = True
        else:
            item["study_id"] = item.get("study_id") or item["case"]
            item["side"] = normalize_side(item.get("side"))
        attached.append(item)
    return attached


def group_by_study_side(cases: list[dict]) -> dict[tuple[str, str], list[dict]]:
    groups: dict[tuple[str, str], list[dict]] = {}
    for case in cases:
        key = (str(case.get("study_id") or case["case"]), normalize_side(case.get("side")))
        groups.setdefault(key, []).append(case)
    return groups


def frame_of_reference_conflict(cases: list[dict]) -> list[str]:
    frames = sorted({case.get("frame_of_reference_uid") or "" for case in cases if case.get("kind") == "dicom"})
    frames = [frame for frame in frames if frame]
    if len(frames) > 1:
        return frames
    return []
