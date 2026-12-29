# MONAI Label companion

The full English guide is [docs/en/monai-label.md](../docs/en/monai-label.md).

This folder serves the primary schema `shoulder_master_v1` (labels 0..20). The legacy Task05 schema (labels 0..15) is still shipped. This folder does not vendor MONAI Label and it does not include model weights or checkpoints.

Outputs are AI pre-labels. An expert must review them before they are treated as training labels.

The companion server writes only to a temporary folder. It does not write into a MONAI Label datastore.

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

The server writes a temporary NIfTI, runs `orchestrator/shoulder_consensus.py`, and returns `consensus.nii.gz` in the 20-label schema. DICOM upload is not implemented; convert the series first or run consensus locally.

## Attach the schema to MONAI Label

1. Install MONAI Label in its own environment, following the upstream documentation: https://github.com/Project-MONAI/MONAILabel
2. Copy `configs/label_schemas/*.json` into the MONAI Label workspace `configs/label_schemas/`.
3. Set `MONAILABEL_LABEL_SCHEMA=shoulder_master_v1`.
4. `lib/label_schema.py` and `lib/configs/task05_consensus.py` are the project-specific pieces. Copy them into a radiology app only if that app's layout matches (`lib/` on `PYTHONPATH`).
5. Start the official server, for example:

```bash
monailabel start_server --app <path-to-radiology-app> --studies <datastore> --conf models shoulder_master_v1
```

The exact `--app` path depends on the installed MONAI Label version. This repository does not ship that app.

6. In Slicer, use MONAI Label Exchange to push or pull a mask. The default check is shape, affine, and label values 0..20. The legacy 15-label schema can be selected. Writing is off until you confirm.

A trained checkpoint is not included. Until one is installed, use the consensus orchestrator for pre-labels and MONAI Label for review and storage.

## Label schemas

| File | Use |
|---|---|
| `shoulder_master_v1.json` | Primary schema, labels 0..20. Same label set as `shoulder_atlas_task05_merged.json`. |
| `shoulder_atlas_task05_merged.json` | Identical labels and colours to the master schema. |
| `shoulder_task05_consensus_15.json` | Legacy voting schema, labels 0..15. Whole bones are `bone_humerus`, `bone_scapula`, `bone_clavicle`. |
| `shoulder_bones5_v3_1.json` | Protocol v3.1 bone regions, labels 0..5 |

On the master schema, whole bones are unions: humerus `{1,16}`, scapula `{2,17,19,20}`, clavicle `{3,18}`.
