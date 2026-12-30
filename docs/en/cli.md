# Command-line reference

The Slicer modules call the same program:

```bash
python orchestrator/shoulder_consensus.py --input SERIES_DIR --output OUT_DIR
```

Set `SHOULDERSEG_PYTHON` when the model tools live in another interpreter. The CLI itself needs numpy, nibabel, scipy, and SimpleITK.

## Flags

| Flag | Meaning |
|---|---|
| `--input` | Folder of NIfTI or DICOM series, one `.nii` or `.nii.gz` file, or a `.zip` archive. Required. |
| `--output` | Output folder. Required. Must be outside the input folder and outside a MONAI Label datastore. |
| `--models` | Comma-separated voter list. Default: `mrannotator,totalseg_bones,totalseg_muscles,armslab,musclemap`. |
| `--gpu` | GPU index. Default: the `gpu` setting, otherwise `0`. `-1` means CPU. |
| `--resume` | Skip a series whose `provenance.json` status is `ok`. |
| `--dry-run` | List series and write nothing of substance. |
| `--cases` | Comma-separated case names to run. Empty means every discovered series. |
| `--unagreed` | `flag` (default) keeps one-vote voxels and marks them. `none` drops those voxels. |
| `--drop-single-source` | Drop structures supported by only one source. |
| `--vote-only` | Skip inference and vote existing `work/raw` outputs. |
| `--planes` | JSON or YAML cutoff planes. Unresolved planes are not invented. |
| `--config` | JSON settings file for this run. Overrides `SHOULDERSEG_CONFIG`. |
| `--protected-root` | Refuse output inside this folder. Repeatable. Also set by `SHOULDERSEG_PROTECTED_ROOT`. |
| `--cross-series` | After per-series consensus, harmonise each study and side. |
| `--cross-output` | Separate folder for cross-series outputs. Required with `--cross-series`. |
| `--manifest` | CSV or JSON file with `case`, `study`, and `side` for NIfTI series. |
| `--confirm-frame-of-reference` | Continue when DICOM Frame of Reference UIDs differ inside one study. |

## Exit status

| Code | Meaning |
|---|---|
| 0 | The run finished, or `--dry-run` listed the series. |
| 2 | The output folder was refused by the datastore or protected-root guard. |

## Discovery

The CLI finds NIfTI series and skips mask folders and mask-like names. A folder that contains only NIfTI files is not passed through GDCM. DICOM conversion runs only when a folder contains DICOM files (`.dcm`, `.dicom`, `.ima`, or a DICM preamble). Localizer-like names are skipped.

## Outputs per series

| File | Contents |
|---|---|
| `consensus.nii.gz` | Primary schema `shoulder_master_v1`, labels 0..20 |
| `consensus_task05_15.nii.gz` | Legacy whole-bone vote, labels 0..15 |
| `split_report.json` | Which fragments were carved, which cutoffs stayed unresolved, and the side fields |
| `provenance.json` | Run record. `expert_verified` is false |
| single-source map | Marks voxels kept from one vote when `--unagreed flag` is used |

## Planes file

A fragment is carved only when its plane has `point_mm`, `normal`, and status `draft` or `approved`.

- H uses variant `H_surgical_neck` and writes label 16.
- G uses variant `G_neck_transition` and writes label 17. The cut follows the glenoid normal.
- A accepts only `A_spine_transition` and writes label 19. The cut follows the scapular spine axis, and the fragment is the plate over the humeral head.
- C accepts only `C_two_point_axis` and writes label 20. The cut follows the coracoid axis, and the fragment is the anterior superior process.
- Label 18 is `M_20mm` when the acromial end and the clavicle axis resolve, or when a resolved M plane is supplied. The fragment is always the lateral piece, measured from the end nearest the scapula. A clavicle shorter than 25 mm is flagged `short_clavicle_m20`. A supplied M plane that assigns 0% or more than 60% of the clavicle to label 18 is rejected, and the per-series 20 mm carve is used instead.

Example entry. Replace the coordinates with values measured on that series.

```json
{
  "H": {
    "status": "draft",
    "variant": "H_surgical_neck",
    "point_mm": [0, 0, 0],
    "normal": [0, 0, 1]
  }
}
```

## Examples

List series:

```bash
python orchestrator/shoulder_consensus.py --input /data/shoulder_mri --output /data/shoulder_runs --dry-run
```

Run with resume:

```bash
python orchestrator/shoulder_consensus.py --input /data/shoulder_mri --output /data/shoulder_runs --resume
```

Vote existing raw outputs:

```bash
python orchestrator/shoulder_consensus.py --input /data/shoulder_mri --output /data/shoulder_runs --vote-only --unagreed flag
```

Protect a MONAI Label datasets folder:

```bash
python orchestrator/shoulder_consensus.py \
  --input /data/shoulder_mri \
  --output /data/shoulder_runs \
  --protected-root /data/monai_datasets \
  --config /data/shoulderseg.config.json
```

## Guard

The CLI returns status 2 and writes no consensus when the output folder:

- is the input folder, or sits inside it
- is, sits inside, or contains a MONAI Label datastore or dataset root
- is inside a folder that contains `datastore*.json`, `images/`, `labels/`, a `datastore` marker, or a `.lock` marker directory
- is inside a folder named `datasets` that contains such a dataset
- is an ancestor of such a root
- matches `labels/original` or `labels/final`
- sits inside a configured protected root, including `SHOULDERSEG_PROTECTED_ROOT` and the `protected_root` setting

The guard resolves symlinks and runs before any output directory or temp file is created. The same check applies to `--cross-output`, logs, and harmonised outputs.
