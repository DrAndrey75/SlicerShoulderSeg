# Test on the Ubuntu server

This note is for a machine that already has 3D Slicer 5.12, an RTX 4060 Ti, and the model weights in a conda environment. The release archive does not need a CMake build.

Outputs are AI pre-labels. An expert must review them.

## Unpack the archive

```bash
mkdir -p "$HOME/slicer_shoulder_seg"
tar -xzf SlicerShoulderSeg-0.2.1.tar.gz -C "$HOME/slicer_shoulder_seg"
# or: unzip SlicerShoulderSeg-0.2.1.zip -d "$HOME/slicer_shoulder_seg"
cd "$HOME/slicer_shoulder_seg/SlicerShoulderSeg-0.2.1"
```

## Add the modules in Slicer

1. Start Slicer 5.12.
2. Edit → Application Settings → Modules → Additional module paths.
3. Add these five folders from the unpacked archive: `Consensus`, `ShoulderProtocol`, `ShoulderRefine`, `MONAILabelExchange`, `ModelInstaller`.
4. Restart Slicer. The modules are in **Segmentation.Shoulder MRI**.

Keep `ShoulderSegLib`, `Resources`, and `orchestrator` next to those folders. That is the unpacked layout.

The Extension Wizard installs packages from the Extensions Index. It does not install this archive. Use Additional module paths.

## Point the CLI at the existing weights

Use the conda environment that already holds the weights. Do not download weights again unless a path is missing.

```bash
export SHOULDERSEG_PYTHON=/path/to/conda/env/bin/python
export SHOULDERSEG_WEIGHTS=/path/to/weights
export SHOULDERSEG_NNUNET_RESULTS=/path/to/nnUNet_results
export SHOULDERSEG_ARMSLAB_ROOT=/path/to/armslab
export SHOULDERSEG_GPU=0
```

The same paths can go in a JSON config:

```bash
export SHOULDERSEG_CONFIG=/path/to/shoulderseg.config.json
```

Or pass the file on the command line:

```bash
--config /path/to/shoulderseg.config.json
```

Set `SHOULDERSEG_HOME` if the run should not use `~/.slicer_shoulder_seg`. To refuse writes under a MONAI Label datasets folder, set `SHOULDERSEG_PROTECTED_ROOT` or pass `--protected-root`.

See `environment/shoulderseg.env.example` and `environment/config.example.json`.

## Run consensus on a folder of NIfTI files

Use an output folder that is not inside the input folder and is not a MONAI Label datastore. The CLI refuses both.

```bash
"$SHOULDERSEG_PYTHON" orchestrator/shoulder_consensus.py \
  --input /path/to/nifti_folder \
  --output /path/to/shoulderseg_out \
  --resume
```

The default voting mode is `--unagreed flag`, the same mode as the validated consensus v2 run. `--dry-run` lists series and writes nothing of substance. `--resume` skips a series whose `provenance.json` status is `ok`.

Each finished series contains:

- `consensus.nii.gz` — primary schema `shoulder_master_v1`, labels 0..20
- `consensus_task05_15.nii.gz` — legacy whole-bone vote, labels 0..15
- `split_report.json` — which fragments were carved and which cutoffs stayed unresolved
- `provenance.json` — `expert_verified` is false

Without a planes file, fragments 16, 17, 19, and 20 stay empty and the whole bones remain on labels 1–3. Label 18 is filled only when the acromial end and the clavicle axis can be identified. The CLI never invents a cutoff.

To carve H, G, A, and C, pass a planes file. Each plane needs `point_mm`, `normal`, and status `draft` or `approved`. The acromion variant must be `A_spine_transition`.

```bash
"$SHOULDERSEG_PYTHON" orchestrator/shoulder_consensus.py \
  --input /path/to/nifti_folder \
  --output /path/to/shoulderseg_out \
  --planes /path/to/planes.json \
  --resume
```

Example plane entry:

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

Replace the coordinates with values measured on that series. Do not copy the example numbers onto a real scan.

## What this run must not do

- Do not set `--output` to a MONAI Label datastore, to a folder that contains one, or to `labels/original` or `labels/final`. The guard resolves symlinks and also refuses a configured protected root.
- Do not write results back into the input folder.
- Do not treat the mask as expert-verified.
