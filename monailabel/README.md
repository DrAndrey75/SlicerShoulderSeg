# MONAI Label companion

This folder serves the Task05 consensus schema (15 labels: 3 bones and 12 muscles). It does not vendor MONAI Label and it does not include model weights or checkpoints.

Outputs are AI pre-labels. An expert must review them before they are treated as training labels.

## Remote consensus server

Use this on a workstation with a GPU when the Slicer computer has about 6 GB of GPU memory.

```bash
export SHOULDERSEG_PYTHON=/path/to/conda/env/bin/python
export SHOULDERSEG_WEIGHTS=/path/to/weights
export SHOULDERSEG_REMOTE_EXECUTE=1
export SHOULDERSEG_REMOTE_HOST=127.0.0.1
export SHOULDERSEG_REMOTE_PORT=8010
# Optional shared secret. The Slicer setting is the remote token.
export SHOULDERSEG_REMOTE_TOKEN=
python monailabel/server.py
```

In Slicer, open Shoulder Model Installer, set the remote consensus URL to `http://<server>:8010`, then in Shoulder Consensus tick remote mode.

Without `SHOULDERSEG_REMOTE_EXECUTE=1` the server answers `/shoulderseg/info` and refuses inference. Bind to localhost unless the network is trusted. The token is optional and is read from the environment, never from this repository.

The server writes a temporary NIfTI, runs `orchestrator/shoulder_consensus.py`, and returns `consensus.nii.gz`. DICOM upload is not implemented; convert the series first or run consensus locally.

## Attach the schema to MONAI Label

1. Install MONAI Label in its own environment, following the upstream documentation: https://github.com/Project-MONAI/MONAILabel
2. Copy `configs/label_schemas/*.json` into the MONAI Label workspace `configs/label_schemas/`.
3. Set `MONAILABEL_LABEL_SCHEMA=shoulder_task05_consensus_15`.
4. `lib/label_schema.py` and `lib/configs/task05_consensus.py` are the project-specific pieces. Copy them into a radiology app only if that app's layout matches (`lib/` on `PYTHONPATH`).
5. Start the official server, for example:

```bash
monailabel start_server --app <path-to-radiology-app> --studies <datastore> --conf models shoulder_task05_consensus
```

The exact `--app` path depends on the installed MONAI Label version. This repository does not ship that app.

6. In Slicer, use MONAI Label Exchange to push or pull a mask. The module checks shape, affine, and label values 0..15. Writing is off until you confirm.

A trained Task05 checkpoint is not included. Until one is installed, use the consensus orchestrator for pre-labels and MONAI Label for review and storage.

## Label schemas

| File | Use |
|---|---|
| `shoulder_task05_consensus_15.json` | Consensus voting, labels 0..15 |
| `shoulder_atlas_task05_merged.json` | Later 20-label file; labels 1–3 were renamed `*_rest` when fragments 16–20 were added |
| `shoulder_bones5_v3_1.json` | Protocol v3.1 bone regions, labels 0..5 |

Consensus voting uses the 15-label names `bone_humerus`, `bone_scapula`, and `bone_clavicle`.
