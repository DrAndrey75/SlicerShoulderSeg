# Changelog

All notable changes to SlicerShoulderSeg are recorded here. The format follows Keep a Changelog. Versions follow the extension version in `ShoulderSegLib/version.py`.

## 0.3.0 — 2026-12-30

### Added

- Optional study-level cross-series harmonisation after per-series consensus.
- One-step installer `install_shoulderseg.py`.
- Subject Hierarchy actions for consensus and protocol checks.
- Annotator guide button in Shoulder Protocol.
- Optional LLM-assisted refinement with whitelist edits. Off by default.
- Citation metadata for the Zenodo concept DOI `10.5281/zenodo.25764469`.
- LLM provider presets for OpenAI, xAI (Grok), OpenRouter, Anthropic, Google Gemini, a custom OpenAI-compatible server, and optional local Ollama.
- Documentation version 3.1.1 (2026-12-30): glenoid labrum section in the anatomy atlas, short Russian prompt instruction, and shoulder_master_v4 label schema (38 glenoid_labrum, 39 tear_glenoid_labrum). Labrum results must be re-checked across sequences and planes.

### Fixed

- The datastore guard refuses an output folder placed in a MONAI Label dataset root, including through a symlink, and checks every write path before creating a directory or temp file.
- A clavicle-only registration is no longer applied to the whole series. A transform that lowers bone Dice or increases median surface distance is reverted and flagged `registration_rejected_worse`.
- LLM preview accepts common JSON variants, retries once, and reports `no valid edits` instead of crashing when the model omits an edits list.
- Cross-series label 18 is carved on each series from its own clavicle. Shared planes are mapped through the reference frame. A cut that takes none of the parent bone is rejected, and a clavicle cut that takes more than 60% of a long clavicle is rejected.
- LLM edits accept common field aliases. A reply whose edits are all rejected is reported as `no valid edits`, with a clear missing-field reason.
- Label 18 stays the lateral clavicle piece on a short clavicle. Shared H, G, A, and C cuts are checked after overlap resolution, and a rejected cut falls back to the per-series fragment.
- Glenoid, acromion, and coracoid are cut on separate axes. Overlapping voxels go to the nearest fragment, a tilted shared-plane source is skipped, and the cross-series report records each plane origin and normal.
- A tilted target series uses the mapped shared frame for scapular fragment limits. Label 16 keeps only the humeral-head component nearest the head seed.
- The installer writes Additional module paths through Slicer, calls `settings.sync()`, re-reads the revision INI, and prints `INSTALL_OK` or `INSTALL_FAILED`.
- Consensus helper scripts live in the `shoulderseg` package, so Slicer no longer tries to load them as modules. The Subject Hierarchy plugin still registers at startup.

## 0.2.2 — 2026-12-29

Metadata: removed affiliation; added Zenodo metadata.

## 0.2.1 — 2026-12-29

Public release of the scripted 3D Slicer extension and the MONAI Label companion.

### Fixed

- The datastore guard resolves symlinks and refuses an output folder that is, sits inside, or contains a MONAI Label datastore, including `labels/original`, `labels/final`, and `datastore*.json`.
- The default voting mode is `--unagreed flag`, matching the validated consensus v2 run.
- `--config` selects the JSON settings file and overrides `SHOULDERSEG_CONFIG`.
- NIfTI-only discovery skips GDCM unless a folder actually contains DICOM.
- `split_report.json` records the resolved side fields.
- Label 18 (`lateral_clavicle_20mm`) is filled when the acromial end and the clavicle axis resolve.

### Added

- English user, CLI, configuration, protocol, companion, and developer documentation.
- Real Slicer 5.12 screenshots of the Consensus module, a synthetic phantom overlay, and the Protocol module.
- `CITATION.cff`, `CONTRIBUTING.md`, and `LICENSE.txt`.

### Notes

- Outputs remain AI pre-labels. `expert_verified` is always false.
- Model weights are not bundled.
- Tests use synthetic phantoms only.

## 0.2.0 — 2026-12-29

- `shoulder_master_v1` became the primary 20-label output.
- Voting stayed on whole bones. Fragments 16–20 are carved only when a cutoff is resolved.
- Protocol v3.1 text was published under Apache-2.0 with co-author consent. Published figures stayed excluded.

## 0.1.0 — 2026-12-29

- Initial scripted modules: Shoulder Consensus, Shoulder Protocol, Shoulder Refine, MONAI Label Exchange, and Shoulder Model Installer.
