#!/usr/bin/env python3
"""Batch consensus pre-labelling of shoulder MRI.

Voting uses whole bones on the legacy Task05 15-label map. The written
consensus.nii.gz uses the primary schema shoulder_master_v1 (labels 0..20).
Fragments 16-20 are carved only when a cutoff is resolved. Unresolved
fragments stay empty.

AI pre-label only. Every mask requires expert review. expert_verified is always false.

Example:
  python orchestrator/shoulder_consensus.py --input SERIES_DIR --output OUT_DIR --resume
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path

import nibabel as nib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ShoulderSegLib.bone_split import load_planes, split_to_master  # noqa: E402
from ShoulderSegLib.cross_series import harmonise_study  # noqa: E402
from ShoulderSegLib.consensus_rules import prepare_voter_maps, vote_consensus  # noqa: E402
from ShoulderSegLib.datastore import datastore_conflict, protected_roots_from_settings, refuse_write  # noqa: E402
from ShoulderSegLib.discover import (  # noqa: E402
    LOCALIZER_RE,
    attach_study_groups,
    discover,
    find_manifest,
    frame_of_reference_conflict,
    group_by_study_side,
    load_manifest,
)
from ShoulderSegLib.geometry_io import is_axial_for_musclemap, plane_token, save_label, to_grid  # noqa: E402
from ShoulderSegLib.input_source import classify_input, prepare_input  # noqa: E402
from ShoulderSegLib.heal import heal_labels  # noqa: E402
from ShoulderSegLib.labelmaps import SOURCE_LABELS  # noqa: E402
from ShoulderSegLib.models import DEFAULT_MODELS, MODELS  # noqa: E402
from ShoulderSegLib.orientation import from_las_to_reference, to_las_image  # noqa: E402
from ShoulderSegLib.schemas import MASTER_LABELS, consensus_label_map  # noqa: E402
from ShoulderSegLib.settings import get_settings  # noqa: E402
from ShoulderSegLib.version import TOOL_VERSION  # noqa: E402

STOP = False
CHILD: subprocess.Popen | None = None


class Cancelled(RuntimeError):
    pass


def _on_signal(signum, _frame):
    global STOP
    STOP = True
    if CHILD is not None and CHILD.poll() is None:
        try:
            os.killpg(CHILD.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass


def emit(msg: str) -> None:
    print(msg, flush=True)


class CaseLog:
    def __init__(self, path: Path | None):
        self.path = path
        if path:
            refuse_write(path)
            path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, msg: str) -> None:
        line = f"[{dt.datetime.now().strftime('%H:%M:%S')}] {msg}"
        emit(line)
        if self.path:
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")


def _kill_group(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        return
    for _ in range(20):
        if proc.poll() is not None:
            break
        time.sleep(0.5)
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def run(cmd, logfile: Path, env=None, timeout_s: float | None = None) -> None:
    global CHILD
    if STOP:
        raise Cancelled("stopped by user")
    refuse_write(logfile)
    logfile.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    with logfile.open("a", encoding="utf-8") as handle:
        handle.write("$ " + " ".join(map(str, cmd)) + "\n")
        handle.flush()
        CHILD = subprocess.Popen(
            list(map(str, cmd)),
            stdout=handle,
            stderr=subprocess.STDOUT,
            env=env,
            text=True,
            start_new_session=True,
        )
        try:
            while CHILD.poll() is None:
                if STOP:
                    _kill_group(CHILD)
                    raise Cancelled("stopped by user")
                if timeout_s and time.time() - started > timeout_s:
                    _kill_group(CHILD)
                    raise RuntimeError(f"timeout {timeout_s:.0f}s; see {logfile}")
                time.sleep(1)
            rc = CHILD.returncode
        finally:
            if CHILD is not None:
                _kill_group(CHILD)
            CHILD = None
    if STOP:
        raise Cancelled("stopped by user")
    if rc:
        raise RuntimeError(f"exit code {rc}; see {logfile}")


def which_in(settings, name: str) -> str | None:
    python = settings.get("python_executable") or ""
    if python:
        candidate = Path(python).expanduser().parent / name
        if candidate.exists():
            return str(candidate)
    return shutil.which(name)


def dicom_to_nifti(case: dict, dest: Path) -> Path:
    import SimpleITK as sitk

    files = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(case["path"], case["series_id"])
    reader = sitk.ImageSeriesReader()
    reader.SetFileNames(files)
    image = reader.Execute()
    refuse_write(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(image, str(dest), useCompression=True)
    return dest


def is_complete(case_dir: Path) -> bool:
    prov = case_dir / "provenance.json"
    if not (prov.exists() and (case_dir / "consensus.nii.gz").exists()):
        return False
    try:
        return json.loads(prov.read_text(encoding="utf-8")).get("status") == "ok"
    except Exception:
        return False


def model_command(model: str, settings: dict, case: str, model_input: Path, work: Path, device: str, axial: bool):
    """Return (command, env, expected_output) or raise if the model cannot run."""
    tmp = work / "tmp" / model
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    env = os.environ.copy()
    python = settings.get("python_executable") or sys.executable
    weights = Path(settings.get("weights_dir") or ".")

    if model == "mrannotator":
        nnunet = which_in(settings, "nnUNetv2_predict")
        if not nnunet:
            raise RuntimeError("nnUNetv2_predict not found in the configured Python environment")
        d_in, d_out = tmp / "in", tmp / "out"
        d_in.mkdir()
        d_out.mkdir()
        las_img, original = to_las_image(nib.load(str(model_input)))
        nib.save(las_img, str(d_in / f"{case}_0000.nii.gz"))
        results = settings.get("nnunet_results") or str(weights / "mrannotator")
        env["nnUNet_results"] = results
        env.setdefault("nnUNet_raw", str(weights / "nnUNet_raw"))
        env.setdefault("nnUNet_preprocessed", str(weights / "nnUNet_preprocessed"))
        cmd = [
            nnunet, "-i", str(d_in), "-o", str(d_out), "-d", "002", "-c", "3d_fullres", "-f", "0",
            "-tr", "nnUNetTrainerNoMirroring", "-npp", "0", "-nps", "0", "-device", device, "--disable_tta",
        ]
        return cmd, env, d_out / f"{case}.nii.gz", {"las_from": original, "las_dir": d_out}

    if model in ("totalseg_bones", "totalseg_muscles"):
        exe = which_in(settings, "TotalSegmentator")
        if not exe:
            raise RuntimeError("TotalSegmentator not found in the configured Python environment")
        task = "total_mr" if model == "totalseg_bones" else "thigh_shoulder_muscles_mr"
        out = tmp / "out.nii.gz"
        cmd = [exe, "-i", str(model_input), "-o", str(out), "-ta", task, "--ml", "--device", "gpu" if device == "cuda" else "cpu", "--quiet"]
        return cmd, env, out, {}

    if model == "armslab":
        nnunet = which_in(settings, "nnUNetv2_predict")
        if not nnunet:
            raise RuntimeError("nnUNetv2_predict not found")
        d_in, d_out = tmp / "in", tmp / "out"
        d_in.mkdir()
        d_out.mkdir()
        target = d_in / f"{case}_0000.nii.gz"
        try:
            target.symlink_to(Path(model_input).resolve())
        except OSError:
            shutil.copy2(model_input, target)
        arms = Path(settings.get("armslab_root") or (weights / "armslab"))
        env["nnUNet_results"] = str(arms if (arms / "Dataset795_Holz_Saul_Vidt_2012_body").exists() or any(arms.glob("Dataset*")) else arms)
        # Prefer an explicit results tree; nnU-Net also accepts the parent that contains Dataset* folders.
        if (arms / "nnUNet_results").is_dir():
            env["nnUNet_results"] = str(arms / "nnUNet_results")
        dataset = os.environ.get("SHOULDERSEG_ARMSLAB_DATASET", "795")
        cmd = [
            nnunet, "-d", dataset, "-i", str(d_in), "-o", str(d_out),
            "-f", "0", "1", "2", "3", "4", "-tr", "nnUNetTrainer", "-p", "nnUNetPlans", "-c", "3d_fullres",
            "-npp", "0", "-nps", "0", "--disable_tta", "-device", device,
        ]
        return cmd, env, d_out / f"{case}.nii.gz", {}

    if model == "musclemap":
        if not axial:
            return None, env, None, {"excluded": "excluded_non_axial"}
        exe = which_in(settings, "mm_segment")
        mm_python = settings.get("musclemap_python") or ""
        if not exe and mm_python:
            candidate = Path(mm_python).expanduser().parent / "mm_segment"
            if candidate.exists():
                exe = str(candidate)
        if not exe:
            raise RuntimeError("mm_segment not found; set musclemap_python or install MuscleMap")
        cmd = [exe, "-i", str(model_input), "-o", str(tmp), "-g", "Y" if device == "cuda" else "N", "-x", "musclemap_v14"]
        return cmd, env, tmp, {"glob": "*musclemap_v14*.nii.gz"}

    if model == "segmentanybone":
        sab_py = settings.get("segmentanybone_python") or python
        wrapper = settings.get("segmentanybone_wrapper") or ""
        if not wrapper or not Path(wrapper).is_file():
            raise RuntimeError("SegmentAnyBone wrapper is not configured")
        out = tmp / "out.nii.gz"
        return [sab_py, wrapper, str(model_input), str(out)], env, out, {}

    raise ValueError(model)


def run_model(model, model_input, ref_path, case, work, settings, device, log, axial):
    raw = work / "raw" / f"{model}.nii.gz"
    if raw.exists():
        log(f"  {model}: reusing existing raw output")
        return raw, "reused"
    raw.parent.mkdir(parents=True, exist_ok=True)
    cmd, env, expected, extra = model_command(model, settings, case, model_input, work, device, axial)
    if extra.get("excluded"):
        log(f"  {model}: excluded ({extra['excluded']})")
        return None, extra["excluded"]
    if model == "mrannotator":
        log(f"  mrannotator: orientation {extra['las_from']} -> LAS (no interpolation)")
    run(cmd, work / "logs" / f"{model}.log", env)
    produced = Path(expected)
    if extra.get("glob"):
        found = sorted(Path(expected).glob(extra["glob"]))
        if len(found) != 1:
            raise RuntimeError("MuscleMap finished without a single label map")
        produced = found[0]
    if not produced.exists():
        raise RuntimeError(f"{model} produced no output")
    if model == "mrannotator":
        restored = from_las_to_reference(nib.load(str(produced)), nib.load(str(ref_path)))
        nib.save(restored, str(raw))
        log("  mrannotator: prediction mapped back onto the original grid")
    else:
        shutil.copy2(produced, raw)
    shutil.rmtree(work / "tmp" / model, ignore_errors=True)
    return raw, "ok"


def process_case(case_info, out_root, models, args, labels, settings) -> dict:
    case = case_info["case"]
    case_dir = out_root / case
    work = case_dir / "work"
    refuse_write(case_dir)
    refuse_write(work)
    case_dir.mkdir(parents=True, exist_ok=True)
    log = CaseLog(case_dir / "log.txt")
    started = time.time()
    prov = {
        "case": case,
        "status": "running",
        "expert_verified": False,
        "kind": "ai_prelabel",
        "started": dt.datetime.now().isoformat(timespec="seconds"),
        "input": {k: v for k, v in case_info.items() if k != "series_id"},
        "models_requested": models,
        "schema": {"id": "shoulder_master_v1", "labels": {k: v for k, v in MASTER_LABELS.items() if k != "background"}},
        "voting_schema": {"id": "shoulder_task05_consensus_15", "labels": labels},
        "models": {},
        "timings_s": {},
        "tool": TOOL_VERSION,
    }
    log(f"=== {case} ({case_info['kind']}) ===")
    try:
        if case_info["kind"] == "dicom":
            src = case_dir / "source.nii.gz"
            if not src.exists():
                log(f"  DICOM -> NIfTI ({case_info.get('n_files')} files)")
                dicom_to_nifti(case_info, src)
        else:
            src = Path(case_info["path"])
        ref = nib.load(str(src))
        if ref.ndim > 3 and ref.shape[3] > 1:
            raise RuntimeError(f"4D series {ref.shape} is not supported")
        prov["source_image"] = str(src)
        prov["geometry"] = {
            "shape": list(map(int, ref.shape[:3])),
            "spacing": [round(float(x), 4) for x in ref.header.get_zooms()[:3]],
            "orientation": "".join(nib.aff2axcodes(ref.affine)),
            "plane": plane_token(ref),
        }
        if LOCALIZER_RE.search(case):
            raise RuntimeError("localizer/scout skipped")
        work.mkdir(parents=True, exist_ok=True)
        model_input = work / f"{case}.nii.gz"
        if not model_input.exists():
            header = ref.header.copy()
            header.set_data_dtype(np.float32)
            data = np.asarray(ref.dataobj, dtype=np.float32)
            if data.ndim > 3:
                data = data[..., 0]
            nib.save(nib.Nifti1Image(data, ref.affine, header), str(model_input))
        axial = is_axial_for_musclemap(ref, case)
        prov["geometry"]["musclemap_axial_route"] = axial
        device = "cpu" if args.gpu < 0 else "cuda"
        raws = {}
        if args.vote_only:
            for model in models:
                raw = work / "raw" / f"{model}.nii.gz"
                if raw.exists():
                    raws[model] = raw
                    prov["models"][model] = {"status": "vote_only"}
                    log(f"  {model}: vote-only, using {raw.name}")
                elif model == "musclemap" and not axial:
                    prov["models"][model] = {"status": "excluded_non_axial"}
                    log("  musclemap: excluded (excluded_non_axial)")
                else:
                    prov["models"][model] = {"status": "missing_raw"}
                    log(f"  {model}: vote-only, raw output missing")
        else:
            for model in models:
                t0 = time.time()
                log(f"  -> {MODELS[model]['title']}")
                try:
                    path, status = run_model(model, model_input, src, case, work, settings, device, log, axial)
                    prov["models"][model] = {"status": status}
                    if path:
                        raws[model] = path
                except Cancelled:
                    raise
                except Exception as exc:
                    prov["models"][model] = {"status": "error", "error": str(exc)[:500]}
                    log(f"  !! {model}: ERROR — {exc}")
                prov["timings_s"][model] = round(time.time() - t0, 1)

        ref_lab = nib.load(str(src))
        mapped_dir = case_dir / "models"
        native = {}
        for model, path in raws.items():
            grid = to_grid(nib.load(str(path)), ref_lab)
            if model == "segmentanybone":
                binary = (grid > 0).astype(np.uint8)
                save_label(ref_lab, binary, mapped_dir / "segmentanybone_bone_mask.nii.gz", "SegmentAnyBone binary bone (not a voter)")
                prov["models"][model]["voxels"] = {"bone_any": int(binary.sum())}
                continue
            native[model] = grid
        maps, failed = prepare_voter_maps(native, labels)
        for model, mapped in maps.items():
            save_label(ref_lab, mapped, mapped_dir / f"{model}.nii.gz", f"{model} mapped to task05 schema")
            prov["models"].setdefault(model, {})["structures_capable"] = sorted(n for n in SOURCE_LABELS[model] if n in labels)
        for model, reason in failed.items():
            prov["models"].setdefault(model, {})["status"] = reason
        if not maps:
            raise RuntimeError("no voting model produced a result")
        voted = vote_consensus(maps, labels, drop_single_source=args.drop_single_source, unagreed=args.unagreed)
        save_label(
            ref_lab,
            voted["winner"],
            case_dir / "consensus_task05_15.nii.gz",
            "legacy task05 consensus ai_prelabel (NOT expert-verified)",
        )
        save_label(ref_lab, voted["single_source"], case_dir / "consensus_single_source.nii.gz", "task05 consensus single-source voxels")
        spacing = tuple(float(x) for x in ref_lab.header.get_zooms()[:3])
        healed, heal_report = heal_labels(voted["winner"], spacing)
        planes = load_planes(args.planes.expanduser() if args.planes else None)
        master, split_report = split_to_master(healed, ref_lab.affine, planes)
        save_label(ref_lab, master, case_dir / "consensus.nii.gz", "shoulder_master_v1 ai_prelabel (NOT expert-verified)")
        (case_dir / "split_report.json").write_text(json.dumps(split_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        prov["consensus"] = {
            "rule": "task05_build_consensus_v2",
            "unagreed": args.unagreed,
            "unagreed_mode": args.unagreed,
            "voting_note": (
                "unagreed=flag keeps single-vote voxels and marks them 2; this matches consensus v2"
                if args.unagreed == "flag"
                else "unagreed=none drops voxels with one vote among two or more capable sources"
            ),
            "drop_single_source": args.drop_single_source,
            "single_source_map_codes": {
                "1": "structure modelled by only one capable source",
                "2": "one vote among >=2 capable sources (unagreed, --unagreed flag)",
            },
            "unagreed_voxels_added": voted.get("unagreed_voxels_added"),
            "sources_voted": sorted(maps),
            "sources_failed": failed,
            "single_source_structures": voted["single_source_structures"],
            "structures": voted["structures"],
        }
        prov["parent_heal"] = heal_report
        prov["split"] = {
            "unresolved": split_report.get("unresolved"),
            "local_seeds_applied": False,
            "acromion_standard": "A_spine_transition",
            "fragments": {
                name: {"status": item.get("status"), "reason": item.get("reason"), "voxels": item.get("voxels")}
                for name, item in split_report.get("fragments", {}).items()
            },
        }
        data = master
        master_names = {name: value for name, value in MASTER_LABELS.items() if name != "background"}
        prov["label_voxels"] = {name: int((data == value).sum()) for name, value in master_names.items()}
        prov["nonzero_voxels"] = int(np.count_nonzero(data))
        prov["labels_present"] = [name for name, count in prov["label_voxels"].items() if count > 0]
        if "segmentanybone" in raws:
            sab = nib.load(str(mapped_dir / "segmentanybone_bone_mask.nii.gz")).get_fdata() > 0
            bones = np.isin(data, [1, 2, 3, 16, 17, 18, 19, 20])
            denom = bones.sum() + sab.sum()
            prov["segmentanybone_check"] = {
                "dice_vs_consensus_bones": round(float(2 * (bones & sab).sum() / denom), 4) if denom else None
            }
        prov["status"] = "ok"
        unresolved = split_report.get("unresolved") or []
        log(
            f"  consensus: {prov['nonzero_voxels']} voxels, {len(prov['labels_present'])}/20 labels"
            + (f"; unresolved cutoffs: {', '.join(unresolved)}" if unresolved else "")
        )
    except Cancelled:
        prov["status"] = "cancelled"
        log("  stopped by user; resume will recompute this series")
    except Exception as exc:
        prov["status"] = "error"
        prov["error"] = str(exc)[:1000]
        log(f"  !! series failed: {exc}")
        with (case_dir / "log.txt").open("a", encoding="utf-8") as handle:
            handle.write(traceback.format_exc())
    finally:
        prov["timings_s"]["case_total"] = round(time.time() - started, 1)
        prov["finished"] = dt.datetime.now().isoformat(timespec="seconds")
        prov["expert_verified"] = False
        (case_dir / "provenance.json").write_text(json.dumps(prov, indent=1, ensure_ascii=False), encoding="utf-8")
        log(f"  result: {prov['status']}")
    return prov


def write_summary(out_root: Path, labels: dict) -> Path | None:
    rows = []
    for prov_path in sorted(out_root.glob("*/provenance.json")):
        try:
            prov = json.loads(prov_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        row = {
            "case": prov.get("case"),
            "status": prov.get("status"),
            "plane": (prov.get("geometry") or {}).get("plane"),
            "n_labels": len(prov.get("labels_present") or []),
            "nonzero_voxels": prov.get("nonzero_voxels"),
            "error": (prov.get("error") or "")[:200],
        }
        rows.append(row)
    if not rows:
        return None
    path = out_root / "summary.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return path


def parse_models(text: str) -> list[str]:
    aliases = {
        "total_mr": "totalseg_bones",
        "857": "totalseg_muscles",
        "arms": "armslab",
        "sab": "segmentanybone",
        "mm": "musclemap",
    }
    out = []
    for token in [t.strip().lower() for t in text.split(",") if t.strip()]:
        token = aliases.get(token, token)
        if token == "all":
            return list(MODELS)
        if token not in MODELS or token == "nninteractive":
            raise SystemExit(f"unknown model: {token}")
        if token not in out:
            out.append(token)
    order = list(MODELS)
    return [m for m in order if m in out and m != "nninteractive"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Series folder, one .nii/.nii.gz file, or a .zip archive")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--models", default=",".join(DEFAULT_MODELS))
    parser.add_argument("--gpu", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--cases", default="")
    parser.add_argument(
        "--unagreed",
        choices=["none", "flag"],
        default="flag",
        help="flag (default, consensus v2): keep one-vote voxels and mark them. none: drop those voxels.",
    )
    parser.add_argument("--drop-single-source", action="store_true")
    parser.add_argument("--vote-only", action="store_true", help="skip model inference; vote existing work/raw outputs")
    parser.add_argument("--planes", type=Path, default=None, help="JSON or YAML cut planes; unresolved planes are not invented")
    parser.add_argument("--config", type=Path, default=None, help="JSON settings file; overrides SHOULDERSEG_CONFIG")
    parser.add_argument(
        "--protected-root",
        action="append",
        default=[],
        help="Refuse output inside this folder, for example a MONAI Label datasets directory. Repeatable.",
    )
    parser.add_argument("--cross-series", action="store_true", help="After per-series consensus, harmonise each study and side")
    parser.add_argument("--cross-output", type=Path, default=None, help="Separate folder for cross-series outputs")
    parser.add_argument("--manifest", type=Path, default=None, help="CSV or JSON study/side manifest for NIfTI series")
    parser.add_argument(
        "--confirm-frame-of-reference",
        action="store_true",
        help="Allow cross-series harmonisation when DICOM FrameOfReferenceUID values differ inside one study",
    )
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)

    if args.config is not None:
        os.environ["SHOULDERSEG_CONFIG"] = str(args.config.expanduser())
    settings = get_settings()
    if args.gpu is None:
        args.gpu = int(settings.get("gpu") or 0)
    if args.gpu >= 0:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    models = parse_models(args.models)
    inp = args.input.expanduser().resolve()
    out = args.output.expanduser().resolve()
    kind = classify_input(inp)
    if kind == "unsupported" or not inp.exists():
        emit(f"ERROR: input must be an existing folder, NIfTI file, or zip archive: {inp}")
        return 2
    input_root = inp if kind == "dir" else None
    if input_root is not None and (out == input_root or input_root in out.parents):
        emit("ERROR: output folder must not sit inside the input folder")
        return 2
    if kind != "dir" and out == inp:
        emit("ERROR: output folder must not be the input file")
        return 2
    blocked = datastore_conflict(out, protected_roots_from_settings(settings, args.protected_root))
    if blocked:
        emit(f"ERROR: refusing to write a MONAI Label datastore: {blocked}")
        return 2
    cross_out = None
    if args.cross_series:
        if args.cross_output is None:
            emit("ERROR: --cross-series requires --cross-output")
            return 2
        cross_out = args.cross_output.expanduser().resolve()
        if input_root is not None and (cross_out == input_root or input_root in cross_out.parents):
            emit("ERROR: cross-series output folder must not sit inside the input folder")
            return 2
        if cross_out == out:
            emit("ERROR: --cross-output must be a separate folder from --output")
            return 2
        blocked_cross = datastore_conflict(cross_out, protected_roots_from_settings(settings, args.protected_root))
        if blocked_cross:
            emit(f"ERROR: refusing to write a MONAI Label datastore: {blocked_cross}")
            return 2
    if args.planes is not None and not args.planes.expanduser().is_file():
        emit(f"ERROR: planes file not found: {args.planes}")
        return 2
    labels = consensus_label_map()
    emit(f"{TOOL_VERSION}\nInput: {inp}\nOutput: {out}\nModels: {', '.join(models)}\nGPU: {args.gpu}")
    if args.unagreed == "flag":
        emit("Voting: unagreed=flag. Single-source and one-vote voxels are kept and flagged. This matches consensus v2.")
    else:
        emit("Voting: unagreed=none. Voxels with one vote among two or more capable sources are dropped.")
    emit(f"Single-source voxels are {'dropped' if args.drop_single_source else 'kept and flagged'}.")
    emit("AI pre-label only. Expert review is required.")
    staging = None
    if kind == "zip":
        import tempfile

        roots = protected_roots_from_settings(settings, args.protected_root)
        if args.dry_run:
            temp_root = Path(tempfile.gettempdir())
            # A new staging folder is a sibling of other temp contents. Check that
            # the temp root itself is not a dataset, without treating every
            # unrelated descendant under the system temp directory as a conflict.
            blocked_temp = datastore_conflict(temp_root, roots, search_descendants=False)
            if blocked_temp:
                emit(f"ERROR: refusing to write a MONAI Label datastore: {blocked_temp}")
                return 2
            staging = Path(tempfile.mkdtemp(prefix="shoulderseg_zip_"))
            blocked_staging = datastore_conflict(staging, roots)
            if blocked_staging:
                shutil.rmtree(staging, ignore_errors=True)
                emit(f"ERROR: refusing to write a MONAI Label datastore: {blocked_staging}")
                return 2
        else:
            staging = out / "_unpacked_input"
            blocked_staging = datastore_conflict(staging, roots)
            if blocked_staging:
                emit(f"ERROR: refusing to write a MONAI Label datastore: {blocked_staging}")
                return 2
    try:
        scan_root, cases = prepare_input(inp, staging)
    except Exception as exc:
        emit(f"ERROR: {exc}")
        return 2
    manifest_root = scan_root if scan_root.is_dir() else scan_root.parent
    manifest_path = find_manifest(manifest_root, args.manifest.expanduser() if args.manifest else None)
    manifest = load_manifest(manifest_path) if manifest_path else {}
    cases = attach_study_groups(cases, manifest)
    if args.cases:
        wanted = {s.strip() for s in args.cases.split(",") if s.strip()}
        cases = [c for c in cases if c["case"] in wanted]
    emit(f"Series found: {len(cases)}")
    if args.dry_run:
        for i, case in enumerate(cases, 1):
            done = is_complete(out / case["case"])
            flag = " [localizer — skipped]" if LOCALIZER_RE.search(case["case"]) else ""
            emit(f"  {i:>3}. {case['case']} [{case['kind']}]{flag}{' — done, skipped on --resume' if done and args.resume else ''}")
        emit("DRY-RUN: nothing was computed")
        return 0

    refuse_write(out, protected_roots_from_settings(settings, args.protected_root))
    out.mkdir(parents=True, exist_ok=True)
    stats = {"ok": 0, "error": 0, "skipped": 0, "cancelled": 0}
    total = len(cases)
    for i, case in enumerate(cases, 1):
        if STOP:
            break
        emit(f"PROGRESS {i - 1}/{total} {case['case']}")
        if args.resume and is_complete(out / case["case"]):
            emit(f"[skip] {case['case']}: already done")
            stats["skipped"] += 1
            emit(f"CASE_DONE {i}/{total} {case['case']} skipped")
            continue
        prov = process_case(case, out, models, args, labels, settings)
        stats[prov["status"] if prov["status"] in stats else "error"] += 1
        write_summary(out, labels)
        emit(f"CASE_DONE {i}/{total} {case['case']} {prov['status']}")
    summary = write_summary(out, labels)
    emit(f"PROGRESS {sum(stats.values())}/{total} end")
    emit(
        f"DONE: ok {stats['ok']}, errors {stats['error']}, skipped {stats['skipped']}, "
        f"cancelled {stats['cancelled']}. Summary: {summary}"
    )
    if STOP:
        emit("STOPPED")
        return 130
    if args.cross_series and cross_out is not None:
        rc = run_cross_series(cases, out, cross_out, args)
        if rc:
            return rc
    return 0 if stats["error"] == 0 else 1


def run_cross_series(cases, per_series_out: Path, cross_out: Path, args) -> int:
    """Harmonise finished per-series results. Does not change those results."""
    groups = group_by_study_side(cases)
    refuse_write(cross_out)
    cross_out.mkdir(parents=True, exist_ok=True)
    emit(f"Cross-series output: {cross_out}")
    for (study, side), members in groups.items():
        frames = frame_of_reference_conflict(members)
        if frames and not args.confirm_frame_of_reference:
            emit(
                "ERROR: DICOM FrameOfReferenceUID values differ inside study "
                f"{study} side {side}. Pass --confirm-frame-of-reference to continue."
            )
            return 2
        prepared = []
        for case in members:
            case_dir = per_series_out / case["case"]
            label_path = case_dir / "consensus.nii.gz"
            if not label_path.is_file():
                emit(f"  cross-series skip {case['case']}: per-series consensus missing")
                continue
            prov_path = case_dir / "provenance.json"
            source = case_dir / "source.nii.gz"
            if prov_path.is_file():
                prov = json.loads(prov_path.read_text(encoding="utf-8"))
                source = Path(prov.get("source_image") or source)
            if not source.is_file():
                source = Path(case["path"])
            prepared.append(
                {
                    "case": case["case"],
                    "image": nib.load(str(source)),
                    "labels": nib.load(str(label_path)),
                    "label_path": label_path,
                    "study_id": study,
                    "side": side,
                }
            )
        if not prepared:
            continue
        study_dir = cross_out / f"{study}_{side}"
        refuse_write(study_dir)
        report = harmonise_study(prepared, study_dir)
        if frames:
            report.setdefault("flags", []).append("frame_of_reference_mismatch_confirmed")
            (study_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        emit(f"  cross-series {study} {side}: {report.get('mode')} flags={','.join(report.get('flags') or []) or 'none'}")
    emit("Cross-series outputs are AI pre-labels. Physician review is required.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
