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
- Shared cutting planes are draft geometry from the best series of each plane, in the order coronal, sagittal, axial. They are not approved protocol cutoffs. A source whose lateral axis differs from the study median by more than 15 degrees is skipped and flagged `source_frame_tilted`, and the next source is used. A plane is estimated on the source series, mapped into the reference frame with that bone's source transform, then mapped into each target series with the inverse of that bone's target transform.
- Glenoid, acromion, and coracoid use distinct axes. G is the glenoid neck plane across the glenoid normal. A is `A_spine_transition` across the scapular spine axis, and the kept bone is the superior plate over the humeral head. C is `C_two_point_axis` across the coracoid axis, and the kept bone is the anterior superior process. Overlapping voxels go to the nearest fragment seed.
- A target series whose own lateral axis differs from the study median by more than 15 degrees is flagged `source_frame_tilted`. Its fragment limits, anatomical checks, and fallback use the shared source frame mapped into that series with the registration transform. The humeral head keeps only the connected component that contains or is nearest the humeral head seed.
- Each series entry in the cross-series report records the plane origin `point_mm` and `normal` used for H, G, A, C, and M.
- Label 18 is carved on each series from its own clavicle: 20 mm from the lateral end, the end nearest the scapula, along that clavicle's axis. The lateral piece stays label 18 even when it is more than 60% of a short clavicle. A clavicle shorter than 25 mm is flagged `short_clavicle_m20`. The medial end is never labelled 18. The shared M plane is used only for an orientation and consistency check.
- After the G/A/C overlap is resolved, a shared cut that assigns 0% of the parent bone is rejected. A supplied clavicle plane that assigns 0% or more than 60% of a long clavicle is also rejected. There is no upper fraction limit for the humeral head, glenoid, acromion, or coracoid. A rejected or empty H cut falls back to that series' own per-series fragment and is flagged `per_series_fragment_restored`. An empty G, A, or C cut falls back to that series' own scapula plane, or to the mapped shared frame when the series frame is tilted. A rejected M cut falls back to the per-series 20 mm carve. The report flags `shared_cut_rejected`.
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
