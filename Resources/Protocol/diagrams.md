# Protocol diagrams

These diagrams were drawn for this repository. They are not copied from a paper or a radiology atlas. They are memory aids. The MRI slice, not the diagram, decides the boundary.

## Five bone regions and cutoff planes

```mermaid
flowchart TB
  subgraph scapula [Scapula]
    G[glenoid = 2]
    A[acromion = 4]
    C[coracoid = 5]
  end
  H[humeral head to surgical neck = 1]
  M[lateral clavicle = 3]
  Hplane[H: below both tubercles, surgical neck is the lower landmark]
  Gplane[G: glenoid plus a short neck, scapular body excluded]
  Aplane[A: A_spine_transition only]
  Cplane[C: working rule C_two_point_axis; trial C_3pt]
  Mplane[M: one medial limit for the study; M_morph, trial M_10mm]
  H --- Hplane
  G --- Gplane
  A --- Aplane
  C --- Cplane
  M --- Mplane
```

A voxel stays in the segment when `(x - p) · n >= 0`. An unresolved plane is not invented and is not applied. Until a person approves the plane, the object stays at most `partial` with `cutoff_unresolved`.

## Order of work

```mermaid
flowchart TD
  planes[Set planes H, G, A, C, M in millimetres]
  queue[One active object: glenoid, acromion, coracoid, humeral head, lateral clavicle]
  edit[Prompt, check montage, correct one error at a time]
  cut[Apply approved planes in code]
  qc[Check overlap, joint bridges, and the rule report]
  review[Expert review. The mask is not a diagnosis]
  planes --> queue --> edit --> cut --> qc --> review
```

`coarse_then_split` (whole bones first, then planes) is allowed only when the study protocol says so.

## Consensus pre-label, then expert review

```mermaid
flowchart LR
  series[NIfTI or DICOM series]
  models[Five voters]
  vote[Task05 vote]
  heal[Optional stage-3 heal and muscle corrector]
  expert[Expert review]
  series --> models --> vote --> heal --> expert
```

MuscleMap votes only on axial series. MRAnnotator is reoriented to LAS and mapped back to the original grid. An empty model output is a failure, not a vote that the structure is absent.

## What is not a cutoff

Friedman line, Y-view, acromial axis and angles, critical shoulder angle, Gilliland sagittal plane through the deepest glenoid point, Meier measurement lines, and the Eghbali CT cylinder are measurements. They do not cut the mask.
