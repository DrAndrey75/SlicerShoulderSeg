# Contributing

Thank you for helping with SlicerShoulderSeg.

Maintainer: GitHub [@DrAndrey75](https://github.com/DrAndrey75).

## Before you change code

- Read [README.md](README.md) and [docs/en/developer.md](docs/en/developer.md).
- Keep outputs marked as AI pre-labels. Do not set `expert_verified` to true.
- Do not commit patient images, DICOM files, masks from real studies, model weights, tokens, API keys, or personal filesystem paths.
- Tests must use synthetic phantoms only.

## Development setup

```bash
git clone https://github.com/DrAndrey75/SlicerShoulderSeg.git
cd SlicerShoulderSeg
python -m pytest Testing/Python -q
```

To load the modules, add the five module folders to Slicer Additional module paths and restart Slicer. See the README.

## Pull requests

1. Open an issue or describe the change in the pull request.
2. Keep the change focused.
3. Add or update a synthetic test when behaviour changes.
4. Update the English documentation when a user-facing flag, label, or setting changes.
5. Run `python -m pytest Testing/Python -q` before you ask for review.

## Licence

By contributing, you agree that your contribution is licensed under Apache-2.0, the licence of this repository. Model weights remain under their own licences and must not be added to the repository.

## Reporting problems

Open an issue at https://github.com/DrAndrey75/SlicerShoulderSeg/issues. Include the Slicer version, the extension version, and the command or module step. Do not attach patient data.
