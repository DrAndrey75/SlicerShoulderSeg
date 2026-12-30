# Protocol v3.1 overview

Protocol v3.1 is research labelling guidance for shoulder MRI bone regions. It is not a diagnosis. An expert reviews every result.

The protocol text in `Resources/Protocol` is published in this repository under Apache-2.0. The co-authors consented to that publication. Figures from papers, W-Radiology, and Radiopaedia are not included. Citations are in `Resources/Protocol/REFERENCES.md`. Diagrams drawn for this repository are in `Resources/Protocol/diagrams.md`.

The protocol source files remain in the language of the published protocol. This page is the English overview used by the extension.

## Two label maps

Protocol checks and the five-region bone map use labels 1..5:

| Protocol label | Region | Master label |
|---|---|---|
| 1 | humeral head to surgical neck | 16 |
| 2 | glenoid | 17 |
| 3 | lateral clavicle | 18 when the master rule is `M_20mm` |
| 4 | acromion | 19 |
| 5 | coracoid | 20 |

The consensus output uses `shoulder_master_v1`, labels 0..20. Labels 1–3 are the bone remainder after fragments 16–20 are carved. Muscles stay on labels 4–15.

## Glenoid labrum (documentation version 3.1.1)

The [anatomy atlas, section 6](../../Resources/Protocol/anatomy_atlas.md#6-суставная-губа-гленоида-shoulder_master_v4-метки-38-и-39) and the [short prompt](../../Resources/Protocol/labrum_prompt_short_ru.md) describe glenoid labrum labelling. In [shoulder_master_v4](../../Resources/Protocol/shoulder_master_v4.json), 38 is glenoid_labrum and 39 is tear_glenoid_labrum; new v4 training data use 40 as the nnU-Net ignore label. Re-check every result across all available sequences (T1, PD/PD-FS, T2/T2-FS, STIR) and planes (axial, coronal, sagittal). Record disagreements for physician review.

## What the tissue rules require

Include cortex, trabecula, marrow, and oedema or cysts inside an intact outer shell. Follow the dark outer cortical edge and the subchondral plate wherever they can be traced.

Exclude cartilage, labrum, capsule, muscle, tendon, ligament, bursa, fluid, and extra-osseous oedema. Do not join bones across a joint space, including the acromioclavicular joint. Do not fill the bicipital groove.

T1 and fat-suppressed PD use different intensity rules. Brightness alone is not a boundary. The boundary is the outer cortex.

If a landmark is hidden by artefact or cut off by the field of view, that slice is not confirmed background. Literature planes are mostly CT landmarks. They are not finished MRI masks.

## Cutoff planes

A voxel stays in the fragment when `(x - p) · n >= 0`. An unresolved plane is not invented and is not applied.

| Plane | Fragment | Standard used by this extension |
|---|---|---|
| H | proximal humerus to the surgical neck | `H_surgical_neck` |
| G | glenoid | `G_neck_transition` |
| A | acromion | `A_spine_transition` only |
| C | coracoid | working rule `C_two_point_axis` |
| M | lateral clavicle | protocol primary M remains `M_morph` and is not invented |

On the master schema, label 18 is `lateral_clavicle_20mm` (`M_20mm`): the lateral 20 mm from the acromial end along the clavicle axis, and only when that end and the axis can be identified. The lateral end is the end nearest the scapula. Label 18 is never the medial piece, including when the clavicle is short and the lateral 20 mm is more than 60% of the bone. A clavicle shorter than 25 mm is flagged `short_clavicle_m20`. A resolved M plane in a planes file is used instead, unless that plane assigns 0% or more than 60% of the clavicle to label 18. In that case the plane is rejected and the per-series 20 mm carve is used. Medial to that limit the clavicle stays on label 3. Cross-series harmonisation uses the per-series 20 mm carve for label 18.

Trial variants named by the protocol, including `C_3pt` and `M_10mm`, are not the working standards of this release.

## What the software does

The local no-API stage-4 path records geometry hints. Radius seeds from that path are not written as fragments.

Shoulder Protocol runs automatic checks and writes a report. The report lists findings. It does not approve a mask.

Consensus applies H, G, A, and C only when a planes file gives coordinates with status `draft` or `approved`. An unresolved fragment stays empty. The parent bone stays on the rest label. G uses the glenoid normal, A uses the scapular spine axis, and C uses the coracoid axis. The acromion is the superior plate over the humeral head. The coracoid is the anterior superior process. Overlapping glenoid, acromion, and coracoid voxels go to the nearest fragment seed. They are not deleted from every fragment.

## Files

| File | Role |
|---|---|
| `Resources/Protocol/SKILL.md` | Protocol skill text |
| `Resources/Protocol/ontology_and_rules.yaml` | Label and rule ontology |
| `Resources/Protocol/anatomy_atlas.md` | Anatomy notes |
| `Resources/Protocol/validation_protocol.md` | Validation notes |
| `Resources/Protocol/scripts/geometry_and_cutoffs.py` | Geometry helper shipped with the protocol |
| `ShoulderSegLib/bone_split.py` | Master-schema carve used by consensus |
