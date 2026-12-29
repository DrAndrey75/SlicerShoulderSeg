# User guide

SlicerShoulderSeg prepares shoulder MRI pre-labels in 3D Slicer 5.12. Every mask is an AI pre-label. An expert must review and correct it.

## Install

From source, add these folders to Edit → Application Settings → Modules → Additional module paths, then restart Slicer:

- `Consensus`
- `ShoulderProtocol`
- `ShoulderRefine`
- `MONAILabelExchange`
- `ModelInstaller`

Keep `ShoulderSegLib`, `Resources`, and `orchestrator` beside those folders. The modules appear in **Segmentation**.

After the extension is listed in the Extensions Catalog, install **SlicerShoulderSeg** from View → Extensions Manager and restart Slicer.

## Before the first run

1. Open **Shoulder Model Installer**.
2. Set the external Python that contains the model tools, the weights folder, and any server URLs.
3. Save settings.
4. For each model you will use, read the licence, accept it, and follow the download steps.

Weights are not included. See [licences.md](licences.md).

Local consensus needs about 12 GB of GPU memory. On a computer with about 6 GB, use remote mode and the companion server described in [monai-label.md](monai-label.md).

## Consensus

1. Open **Shoulder Consensus**.
2. Choose an input folder of NIfTI or DICOM series.
3. Choose an output folder that is outside the input folder and outside any MONAI Label datastore. The run refuses those locations.
4. Leave the default voters selected unless you have a reason to change them. MuscleMap runs only on axial series. SegmentAnyBone is optional and does not vote.
5. Leave Resume on. Leave Unagreed on **flag**, the consensus v2 default.
6. Press **Check** to list series without inference.
7. Press **Start**. **Stop** interrupts the current model and keeps finished series.
8. Load a finished case from the result list and review every label in the slice views.

The written mask is `consensus.nii.gz` in schema `shoulder_master_v1`, labels 0..20. The legacy 15-label vote is saved beside it as `consensus_task05_15.nii.gz`.

Without a planes file, fragments 16, 17, 19, and 20 stay empty unless label 18 can be measured from the clavicle. Unresolved fragments are reported. They are not invented.

## Protocol checks

1. Open **Shoulder Protocol**.
2. Browse the protocol documents. The protocol source text is the published protocol. The English overview is [protocol.md](protocol.md).
3. Select a segmentation, and optionally the matching image.
4. Press **Run rule checks**.

The report lists rule findings. It does not approve the mask.

## Refine

1. Open **Shoulder Refine**.
2. Choose the input mask and an output path that is not the input file.
3. Run bone healing or the muscle corrector.

The module writes a new mask. The result still needs expert review. nnInteractive is contacted only at the URL in settings. LLM refinement stays off unless you enable it and provide your own API key.

## MONAI Label exchange

1. Open **MONAI Label Exchange**.
2. Set the image and the mask.
3. Run the check. The default schema is labels 0..20. Shape, affine, and label values must match.
4. Push or pull only after you confirm. Dry-run is the default.

The exchange module does not train a model. A trained MONAI Label checkpoint is not included.

## Review checklist

- Confirm the side and the series orientation.
- Check each whole bone and each muscle.
- Check fragments 16–20 only when the report says the cutoff was resolved.
- Correct the mask in Slicer before any measurement or training use.
- Do not copy results into a MONAI Label datastore until the expert review is done and the exchange check passes.

## What not to do

- Do not point the output folder at the input folder or at a MONAI Label datastore.
- Do not treat a pre-label as a diagnosis.
- Do not download a model before accepting its licence.
- Do not use non-commercial weights for commercial work unless the rights holder grants that use.
