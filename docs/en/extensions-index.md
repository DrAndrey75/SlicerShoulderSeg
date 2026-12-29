# Extensions Index submission

Slicer main and the ExtensionsIndex `main` branch use a JSON catalog entry, not a `.s4ext` file. The catalog file is named after the extension: `SlicerShoulderSeg.json`.

## Catalog entry

```json
{
  "$schema": "https://raw.githubusercontent.com/Slicer/Slicer/main/Schemas/slicer-extension-catalog-entry-schema-v1.0.1.json#",
  "build_dependencies": [],
  "build_subdirectory": ".",
  "category": "Segmentation",
  "scm_revision": "main",
  "scm_url": "https://github.com/DrAndrey75/SlicerShoulderSeg.git",
  "tier": 1
}
```

`build_dependencies` is empty because `EXTENSION_DEPENDS` is `NA`. The category matches `CMakeLists.txt`.

## Naming

The Extensions Index pull-request checklist says:

- The extension name should not start with `Slicer`, unless the extension is a bridge to another tool or library.
- The repository name should be `Slicer` + extension name.

This repository is named `SlicerShoulderSeg`, which matches the requested public repository. The CMake project name, and therefore the catalog file name, is also `SlicerShoulderSeg`.

If the Index asks for a catalog name that does not start with `Slicer`, the matching pair is:

- extension name: `ShoulderSeg`
- repository name: `SlicerShoulderSeg`

That rename is not applied in this release. The repository name `SlicerShoulderSeg` is the name requested for the public source.

## Checklist status

Prepared in this repository:

- Public homepage URL and raw icon and screenshot URLs
- Apache-2.0 `LICENSE` and `LICENSE.txt`
- README with the extension name, a short description, screenshots, and one sentence per module
- No publication link yet
- Tier 1, because a cross-platform Extensions Index build and Sample Data registration are not part of this release

Still done on GitHub by the repository owner, if not already done:

- Add the topic `3d-slicer-extension`
- Hide unused Wiki, Projects, and Discussions if those features are unused

## Pull request

Target: https://github.com/Slicer/ExtensionsIndex, base branch `main`.

Title:

```
Add SlicerShoulderSeg
```

The draft body is in [extensions-index-pr.md](extensions-index-pr.md).
