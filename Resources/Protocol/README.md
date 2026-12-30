# Protocol v3.1 in this extension

This folder is the text of the shoulder bone protocol used by the project. The co-authors agreed to publish this text under Apache-2.0. It is research labelling guidance. An expert reviews every result.

Included:

- `SKILL.md`, `system_prompt.md`, `ontology_and_rules.yaml`
- `anatomy_atlas.md` (v3.1.1), [labrum_prompt_short_ru.md](labrum_prompt_short_ru.md), [shoulder_master_v4.json](shoulder_master_v4.json), `validation_protocol.md`, `clinical_context_soft_tissue.md`
- `morphometry_automation_guide_ru.md` with figure embeds removed
- `scripts/geometry_and_cutoffs.py`
- `diagrams.md` and `REFERENCES.md`

Not included:

- Word files
- `figures/`
- images under `visual_examples/`
- published figures, W-Radiology pages, and Radiopaedia cases

The Shoulder Protocol module in 3D Slicer opens these files and runs automatic checks. The checks report rule violations. They do not approve a mask.

Paths that used to be server placeholders are settings. See `docs/en/settings.md`.

## Glenoid labrum (documentation version 3.1.1, 2026-12-30)

- [Detailed instructions: anatomy atlas, section 6](anatomy_atlas.md#6-суставная-губа-гленоида-shoulder_master_v4-метки-38-и-39)
- [Short prompt instruction (Russian)](labrum_prompt_short_ru.md)
- [Label schema shoulder_master_v4](shoulder_master_v4.json): 38 glenoid_labrum, 39 tear_glenoid_labrum; nnU-Net ignore label for new v4 training data = 40. This schema is provided with the protocol and does not change the extension's default consensus output.

**ОБЯЗАТЕЛЬНО перепроверять по последовательностям (T1, PD/PDFS, T2/T2FS, STIR) и по проекциям (Ax, Cor, Sag).** Check every labrum mask across all available sequences and planes; record disagreements as comments for physician review.
