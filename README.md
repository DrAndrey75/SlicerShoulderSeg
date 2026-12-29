# SlicerShoulderSeg

3D Slicer extension for shoulder MRI pre-labelling, protocol v3.1 rule checks, stage-3 refinement, and MONAI Label mask exchange. A companion server in `monailabel/` runs the same consensus pipeline for computers with a small GPU.

**Every mask produced by this software is an AI pre-label. An expert must review and correct it. The output is not a diagnosis and is not an approved segmentation.**

Licence of this repository: Apache-2.0. Model weights keep their own licences and are not included. Several models are non-commercial. See [NOTICE](NOTICE) and [docs/en/licences.md](docs/en/licences.md).

Russian user guide: [docs/ru/README.md](docs/ru/README.md).

## What it does

| Module | Role |
|---|---|
| Shoulder Consensus | Batch consensus of a folder of NIfTI or DICOM series |
| Shoulder Protocol | Browse protocol v3.1 and write a rule-check report |
| Shoulder Refine | Stage-3 bone healing, muscle corrector, nnInteractive connection check |
| MONAI Label Exchange | Push and pull masks after shape, affine, and label checks |
| Shoulder Model Installer | Record licence acceptance, download or explain weights, store settings |

Consensus voters:

1. MRAnnotator Dataset002 — bones. The input is reoriented to LAS with an axis permutation, and the prediction is mapped back onto the original grid.
2. TotalSegmentator `total_mr` — bone vote.
3. TotalSegmentator `thigh_shoulder_muscles_mr` (task 857) — cuff and girdle muscles.
4. ARM Lab nnU-Net — 12 arm muscles.
5. MuscleMap v1.4 — axial series only.

SegmentAnyBone is an optional binary bone check. It does not vote.

Voting follows `task05_build_consensus_v2`:

- `n` is the number of capable sources that ran and produced any voxel. An empty output is a failed model, not a vote of absence.
- If `n >= 2`, a voxel is accepted when votes `>= max(2, ceil(n/2))`.
- If `n == 1`, the voxel is kept and flagged `single_source`.
- Conflicts keep the highest vote fraction. Ties use anatomical priority, bones first.
- Humerus and clavicle keep the largest component. The four cuff and deltoid muscles keep components of at least 10% of the largest. Islands below 1% are removed. The scapula is not reduced to one component.

The consensus schema has 15 labels: humerus, scapula, clavicle, and 12 muscles. A later 20-label file is also shipped; see `monailabel/README.md`.

## Requirements

- 3D Slicer 5.12
- For local consensus: a GPU with about 12 GB of memory, and a Python environment with the model tools
- For a PC with about 6 GB of GPU memory: remote mode and the companion server on a larger GPU
- Python packages for the orchestrator: numpy, nibabel, scipy, SimpleITK

Models currently run in an external environment. The installer can also install packages into a Python you choose, including Slicer's Python when you set that explicitly. Heavy packages (PyTorch, nnU-Net, TotalSegmentator) belong in the external environment.

## Install the extension

1. Build or copy this repository.
2. In Slicer: Edit → Application Settings → Modules → Additional module paths. Add each module folder: `Consensus`, `ShoulderProtocol`, `ShoulderRefine`, `MONAILabelExchange`, `ModelInstaller`. Also keep `ShoulderSegLib`, `Resources`, and `orchestrator` next to those folders, which is the source-tree layout.
3. Restart Slicer. The modules are in category **Segmentation.Shoulder MRI**.

A CMake build against a Slicer build tree is the usual Extensions Index path:

```bash
mkdir build && cd build
cmake -DSlicer_DIR=/path/to/Slicer-build ..
cmake --build . --config Release
```

The homepage and screenshot URLs in `CMakeLists.txt` are placeholders until the public repository exists.

## Quick start

1. Open **Shoulder Model Installer**. Set the external Python, the weights folder, and the server URLs. Save settings.
2. For each model, read the licence, tick acceptance, and follow the download steps. Weights are not bundled.
3. Open **Shoulder Consensus**. Choose an input folder of series and an output folder outside the input folder. Leave Resume on. Press **Check** to list series without inference, then **Start**. **Stop** interrupts the current model and keeps finished series.
4. Load a finished case from the result list. Review every label.
5. Optional: **Shoulder Refine** writes a new mask; it does not overwrite the input. **Shoulder Protocol** writes a rule report next to the mask.
6. **MONAI Label Exchange** validates a mask and stays in dry-run until you confirm a write.

Command line, same pipeline:

```bash
export SHOULDERSEG_PYTHON=/path/to/env/bin/python
python orchestrator/shoulder_consensus.py --input /path/to/series --output /path/to/runs --resume
```

Settings precedence: explicit overrides, then environment variables `SHOULDERSEG_*`, then Slicer settings, then `~/.slicer_shoulder_seg/config.json`, then defaults. See [docs/en/settings.md](docs/en/settings.md).

## Protocol rules

Protocol v3.1 is in `Resources/Protocol`. The Word files and published figures are not in this repository. Citations and links are in `Resources/Protocol/REFERENCES.md`. Diagrams drawn for this repository are in `Resources/Protocol/diagrams.md`.

Cutoff planes H, G, A, C, and M are applied only when coordinates exist. An unresolved plane is not invented. The standard for the acromion is `A_spine_transition`.

## Tests

```bash
python -m pytest Testing/Python -q
```

Tests use synthetic phantoms only. Do not add patient images, DICOM files, or masks from real studies.

## Still needed before an Extensions Index submission

See [docs/en/extensions-index.md](docs/en/extensions-index.md).

## Citation

Cite the model papers listed in [NOTICE](NOTICE). Cite 3D Slicer and MONAI Label when you use them.
