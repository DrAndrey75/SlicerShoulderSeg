# Cross-series harmonisation

Cross-series harmonisation is optional. It runs after the per-series consensus and does not change those files.

## Grouping

DICOM series are grouped by Study Instance UID and side. NIfTI series are grouped only when a manifest supplies `study` and `side`. Without a manifest, each NIfTI series stays in its own group.

If DICOM Frame of Reference UIDs differ inside one study and side, the CLI stops with status 2 unless `--confirm-frame-of-reference` is set.

## What the stage does

- It registers bones with trimmed translation ICP and rigid ICP. Rotation is limited to 12 degrees. A correction is kept only when the median surface distance improves by more than 0.3 mm. A rigid correction must beat translation by 0.25 mm.
- A per-bone transform is applied only to that bone. The series and muscle transform comes from the joint all-bone rigid ICP, otherwise from the scapula, otherwise from the humerus. A clavicle transform is never applied to the whole series.
- After a transform is applied, the series or bone is reverted to identity and flagged `registration_rejected_worse` if bone Dice versus the reference decreases or the median surface distance increases.
- A clavicle rotation above 6 degrees uses the scapula transform, or translation only.
- Muscles use the same series transform: joint all-bone rigid ICP, otherwise scapula, otherwise humerus. The joint rotation is limited to 15 degrees.
- Shared cutting planes are draft geometry from the best series of each plane, in the order coronal, sagittal, axial. They are not approved protocol cutoffs. Each series keeps its own bone outline.
- Muscles are voted on a 1 mm RAS grid, or 1.5 mm when the grid would exceed 35 million voxels.
- A muscle that the per-series consensus contained is not deleted. The report then flags `muscle_retained_unagreed`.

No deformable registration is used.

## Outputs

Each series folder contains:

- `consensus_per_series.nii.gz`
- `harmonised.nii.gz`
- `disagreement.nii.gz`
- `consensus_input_copy.nii.gz`

The study folder contains `report.json` and `report.md`. Every mask is an AI pre-label. Physician review is required.
