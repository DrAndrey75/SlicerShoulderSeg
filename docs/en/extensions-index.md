# Extensions Index checklist

This repository is prepared for a later submission. It is not submitted.

Done in this tree:

- Top-level `CMakeLists.txt` with extension metadata
- Scripted modules with contributors, help, and acknowledgement
- Apache-2.0 `LICENSE`
- README with install, quick start, and the pre-label warning
- Icon and screenshot placeholders that contain no patient data
- Unit tests on synthetic phantoms

Still required before submission:

1. Publish a public source repository. The current draft repository is private and still has a placeholder name.
2. Replace the placeholder homepage, icon URL, and screenshot URLs in `CMakeLists.txt` with the public raw URLs.
3. Replace screenshot placeholders with real Slicer captures that show the modules and no patient data.
4. Choose the maintainer name and contact that the Extensions Index entry will show.
5. Build the extension against Slicer 5.12 and confirm the packaged module load, not only the source-tree import.
6. Add the `.s4ext` file in a fork of the Extensions Index, pointing at the public repository and a release revision.
7. Protocol v3.1 text is published under Apache-2.0 with co-author consent. Figures from papers, W-Radiology, and Radiopaedia stay excluded.
8. Confirm the ARM Lab dataset folder name that users actually install (`Dataset795` versus the public `model3` archive).
9. Run one real series on a machine that holds the accepted model weights. This repository's tests do not run the neural networks.
10. Decide whether non-commercial model licences are acceptable for the intended users. The extension can be Apache-2.0 while those weights stay non-commercial, but the README must keep that warning.
