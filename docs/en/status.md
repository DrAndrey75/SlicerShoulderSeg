# What works and what is stubbed

## Works without model weights

- Label schemas and `SOURCE_LABELS` mapping
- Task05 voting and post-processing
- LAS reorientation and mapping back to the original grid
- Discovery of NIfTI series, skipping mask folders and mask-like names
- Rule and geometry checks on a NIfTI mask, with a text and JSON report
- Stage-3 bone healing and the muscle corrector on a label map
- Mask validation for shape, affine, and label values
- Licence acceptance records
- Settings from environment, config file, and defaults
- Remote client and companion server info endpoint
- Slicer module source, including resume, Stop, and the progress log hook

## Needs the user's models, GPU, or servers

- Live inference of the five voters and SegmentAnyBone
- DICOM conversion during a real batch (SimpleITK is used; no sample DICOM is shipped)
- ARM Lab, MRAnnotator, MuscleMap, and TotalSegmentator downloads beyond the ARM Lab archive helper
- nnInteractive prompting
- MONAI Label training and a Task05 checkpoint
- Remote inference, which stays off until `SHOULDERSEG_REMOTE_EXECUTE=1`

## Not included

- Automatic stage-4 split of whole bones into the five protocol regions
- Cloud LLM calls. The option stays off, and no API client is bundled
- Published figures, Word protocol files, and patient data
