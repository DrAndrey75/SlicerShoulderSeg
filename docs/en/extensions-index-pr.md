# Extensions Index pull request draft

Title:

```
Add SlicerShoulderSeg
```

Body:

```markdown
# New extension

Adds SlicerShoulderSeg, a Tier 1 3D Slicer extension for consensus AI pre-labelling of shoulder MRI.

- Source: https://github.com/DrAndrey75/SlicerShoulderSeg
- Catalog file: `SlicerShoulderSeg.json`
- `scm_url`: https://github.com/DrAndrey75/SlicerShoulderSeg.git
- `scm_revision`: `main`
- Category: Segmentation
- Maintainer: @DrAndrey75
- Contributor: Andrey Zhilyakov (Ural State Medical University)
- Licence: Apache-2.0

The extension builds consensus pre-labels of shoulder bones and muscles, checks masks against protocol v3.1, and exchanges reviewed masks with MONAI Label. Every output is an AI pre-label and requires expert review. Model weights are not bundled. Several optional models are non-commercial, and the installer asks the user to accept each model licence before download.

## Tier 1

- [x] Extension has a reasonable name. The catalog name is `SlicerShoulderSeg`, matching the public repository and `CMakeLists.txt`. The checklist prefers an extension name that does not start with `Slicer`. If that rule is required for this submission, the extension name would be `ShoulderSeg` and the repository name would stay `SlicerShoulderSeg`.
- [x] Repository name is `SlicerShoulderSeg`.
- [ ] Repository is associated with the `3d-slicer-extension` GitHub topic. The repository owner adds this topic.
- [x] Extension description summarizes in 1-2 sentences what the extension is usable for.
- [x] No known related patents.
- [x] `LICENSE.txt` is present in the repository root and the licence is named on the homepage.
- [x] Extension URL and revision are correct. `scm_revision` is the branch `main`.
- [x] Extension icon URL is a raw download URL.
- [x] Screenshot URLs are raw download URLs and include at least one screenshot.
- [x] The JSON file is consistent with the top-level `CMakeLists.txt`.
- [x] Homepage URL points to a valid webpage containing:
  - [x] Extension name
  - [x] Short description
  - [x] At least one informative image
  - [x] Description of contained modules
  - [ ] Publication: none is available yet
- [ ] Unused GitHub features: the repository owner can hide Wiki, Projects, Discussions, Releases, and Packages if they are unused. Releases are used for version 0.2.1.
- [x] The extension is safe:
  - [x] Does not include or download binaries from unreliable sources. Model downloads use the upstream project URLs, and only after licence acceptance.
  - [x] Does not send information anywhere without user consent. Remote mode and optional LLM use stay off until the user enables them.

## Tier 3

Not requested. This submission is Tier 1.
```
