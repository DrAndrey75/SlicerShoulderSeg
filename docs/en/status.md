# What works and what is stubbed

## Works without model weights

- Label schemas, including primary `shoulder_master_v1` and legacy Task05 converters
- Task05 voting on whole bones and post-processing
- Split of voted whole bones into master labels 1–3 and 16–20 when a cutoff is resolved
- LAS reorientation and mapping back to the original grid
- Discovery of NIfTI series, skipping mask folders and mask-like names
- Rule and geometry checks on a NIfTI mask, with a text and JSON report
- Stage-3 bone healing and the muscle corrector on a label map
- Mask validation for shape, affine, and label values
- Licence acceptance records
- Settings from environment, config file, and defaults
- Remote client and companion server info endpoint
- Slicer module source, including resume, Stop, and the progress log hook
- Cross-series harmonisation on synthetic phantoms
- Installer path edits on a settings file
- Optional LLM refinement against cloud provider presets and a local Ollama server, with mocked endpoint tests

## Needs the user's models, GPU, or servers

- Live inference of the five voters and SegmentAnyBone
- DICOM conversion during a real batch (SimpleITK is used; no sample DICOM is shipped)
- ARM Lab, MRAnnotator, MuscleMap, and TotalSegmentator downloads beyond the ARM Lab archive helper
- nnInteractive prompting
- MONAI Label training and a Task05 checkpoint
- Remote inference, which stays off until `SHOULDERSEG_REMOTE_EXECUTE=1`

## Not included

- Invented cutoff planes. Unresolved fragments stay empty and are reported.
- Live cloud LLM calls. The option stays off until the user enables it and supplies their own key. Tests use mocked endpoints only
- Published figures, Word protocol files, and patient data
