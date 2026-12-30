# SlicerShoulderSeg

SlicerShoulderSeg is a 3D Slicer extension that builds consensus AI pre-labels of shoulder MRI bones and muscles, checks those masks against protocol v3.1, and exchanges reviewed masks with MONAI Label.

**Every mask produced by this software is an AI pre-label. An expert must review and correct it. The output is not a diagnosis and is not an approved segmentation.**

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25764469.svg)](https://doi.org/10.5281/zenodo.25764469)

- Homepage and source: https://github.com/DrAndrey75/SlicerShoulderSeg
- Concept DOI (all versions): [10.5281/zenodo.25764469](https://doi.org/10.5281/zenodo.25764469)
- Maintainer: GitHub [@DrAndrey75](https://github.com/DrAndrey75)
- Contributor: Andrey Zhilyakov
- Licence of this repository: Apache-2.0. See [LICENSE.txt](LICENSE.txt).
- Model weights are not included. Several models are non-commercial. See [NOTICE](NOTICE) and [docs/en/licences.md](docs/en/licences.md).

Russian user notes remain in [docs/ru/README.md](docs/ru/README.md). The technical documentation is in English under [docs/en](docs/en/README.md).

![Shoulder Consensus module in 3D Slicer](Screenshots/consensus_module.png)

![Synthetic phantom with a shoulder_master_v1 overlay](Screenshots/phantom_segmentation_overlay.png)

The screenshots use a synthetic phantom. They contain no patient data.

## Features

- Batch consensus of a folder of NIfTI or DICOM shoulder series.
- Five voters: MRAnnotator bones, TotalSegmentator `total_mr`, TotalSegmentator task 857, ARM Lab arm muscles, and MuscleMap on axial series only.
- Optional SegmentAnyBone binary bone check. It does not vote.
- Primary output schema `shoulder_master_v1`, labels 0..20.
- Protocol v3.1 rule checks. Cutoff planes are applied only when a planes file resolves them.
- Stage-3 bone healing and a conservative muscle corrector. Results are written to a new mask.
- MONAI Label mask exchange with shape, affine, and label checks. Writes stay off until confirmed.
- A companion server for a computer with a small GPU. The server does not write into a MONAI Label datastore.
- Optional cross-series harmonisation for the series of one study and one side.
- Optional LLM-assisted refinement that may only request edits from a fixed whitelist. Off by default. Cloud providers are the primary option and need your own API key.

## Modules

| Module | What it does |
|---|---|
| Shoulder Consensus | Runs the voters on a folder of series, votes on whole bones, and writes the 20-label consensus. |
| Shoulder Protocol | Opens the protocol v3.1 text and writes a rule-check report for a segmentation. |
| Shoulder Refine | Runs stage-3 bone healing and the muscle corrector, and checks the nnInteractive connection. |
| MONAI Label Exchange | Validates a mask and pushes or pulls it after the user confirms the write. |
| Shoulder Model Installer | Records licence acceptance, explains or downloads weights, and stores local settings. |

## Quick install

In the 3D Slicer Python console, paste:

```python
import os, tempfile, urllib.request
path = os.path.join(tempfile.gettempdir(), "install_shoulderseg.py")
urllib.request.urlretrieve("https://github.com/DrAndrey75/SlicerShoulderSeg/releases/latest/download/install_shoulderseg.py", path)
exec(open(path).read())
```

The same installer can be run from a checkout:

```bash
Slicer --no-main-window --python-script install_shoulderseg.py
```

It registers the module folders in the Slicer revision settings file, backs that file up, flushes the settings, re-reads the INI, and prints `INSTALL_OK` or `INSTALL_FAILED`. Restart Slicer after a successful install. Use `--uninstall` to remove the paths. Until a release publishes `install_shoulderseg.py` as an asset, run the installer from the source tree or from the release zip.

## Install from the Extensions Manager

After the extension is listed in the Slicer Extensions Catalog:

1. Install 3D Slicer 5.12 or a compatible preview build.
2. Open View → Extensions Manager.
3. Search for **SlicerShoulderSeg** and install it.
4. Restart Slicer. The modules are in the **Segmentation** category.

Until the catalog listing is published, use Quick install or the manual source paths below.

## Install from source

No CMake build is required for the scripted modules.

1. Clone the repository:

```bash
git clone https://github.com/DrAndrey75/SlicerShoulderSeg.git
cd SlicerShoulderSeg
```

2. In Slicer, open Edit → Application Settings → Modules → Additional module paths.
3. Add these five folders: `Consensus`, `ShoulderProtocol`, `ShoulderRefine`, `MONAILabelExchange`, and `ModelInstaller`.
4. Keep `ShoulderSegLib`, `Resources`, and `orchestrator` next to those folders. That is the repository layout.
5. Restart Slicer.

A release archive unpacks to the same layout. See [TESTING_ON_SERVER.md](TESTING_ON_SERVER.md).

A CMake build against a Slicer build tree is the Extensions Index path:

```bash
mkdir build && cd build
cmake -DSlicer_DIR=/path/to/Slicer-build ..
cmake --build . --config Release
```

## Requirements

- 3D Slicer 5.12
- For local consensus: a GPU with about 12 GB of memory, and a Python environment that already contains the model tools
- For a computer with about 6 GB of GPU memory: remote mode and the companion server on a larger GPU
- Orchestrator packages: numpy, nibabel, scipy, SimpleITK

Models run in an external environment. Heavy packages such as PyTorch, nnU-Net, and TotalSegmentator belong there. The installer can install packages into a Python you choose, including Slicer's Python when you set that explicitly.

## Quick start

1. Open **Shoulder Model Installer**. Set the external Python, the weights folder, and the server URLs. Save settings.
2. For each model, read the licence, accept it, and follow the download steps. Weights are not bundled.
3. Open **Shoulder Consensus**. Choose an input folder of series and an output folder outside the input folder and outside any MONAI Label datastore. Leave Resume on. Press **Check** to list series without inference, then **Start**.
4. Load a finished case and review every label.
5. Optional: **Shoulder Refine** writes a new mask. **Shoulder Protocol** writes a rule report next to the mask.
6. **MONAI Label Exchange** stays in dry-run until you confirm a write.

Command line, same pipeline:

```bash
export SHOULDERSEG_PYTHON=/path/to/env/bin/python
python orchestrator/shoulder_consensus.py --input /path/to/series --output /path/to/runs --resume
```

The default voting mode is `--unagreed flag`, matching the validated consensus v2 run.

## Label schema

The written `consensus.nii.gz` uses `shoulder_master_v1`.

| Label | Name | Meaning |
|---|---|---|
| 0 | background | Outside every labelled structure |
| 1 | humerus_rest | Humerus outside fragment 16. The whole humerus when fragment 16 is empty |
| 2 | scapula_rest | Scapula outside fragments 17, 19, and 20 |
| 3 | clavicle_rest | Clavicle medial to label 18. The whole clavicle when label 18 is empty |
| 4 | muscle_supraspinatus | Supraspinatus |
| 5 | muscle_infraspinatus | Infraspinatus |
| 6 | muscle_subscapularis | Subscapularis |
| 7 | muscle_deltoid | Deltoid |
| 8 | muscle_biceps_brachii | Biceps brachii |
| 9 | muscle_brachialis | Brachialis |
| 10 | muscle_coracobrachialis | Coracobrachialis |
| 11 | muscle_latissimus_dorsi | Latissimus dorsi |
| 12 | muscle_pectoralis_major | Pectoralis major |
| 13 | muscle_teres_major | Teres major |
| 14 | muscle_teres_minor | Teres minor |
| 15 | muscle_triceps_brachii | Triceps brachii |
| 16 | humeral_head_to_surgical_neck | Proximal humerus to the surgical neck |
| 17 | glenoid | Glenoid |
| 18 | lateral_clavicle_20mm | Lateral 20 mm of the clavicle (`M_20mm`) |
| 19 | acromion | Acromion, standard `A_spine_transition` |
| 20 | coracoid | Coracoid |

Whole-bone unions: humerus `{1,16}`, scapula `{2,17,19,20}`, clavicle `{3,18}`.

Voting runs on whole bones. Fragments 16, 17, 19, and 20 are carved only when the matching cutoff is resolved. An unresolved fragment stays empty, and the parent bone stays on the rest label. Label 18 is filled when the acromial end and the clavicle axis can be identified, or when a planes file supplies a resolved M plane. Protocol primary M remains `M_morph` and is not invented.

The legacy 15-label Task05 map is saved as `consensus_task05_15.nii.gz`. Converters exist both ways.

## Voting rules

Voting follows `task05_build_consensus_v2`.

- `n` is the number of capable sources that ran and produced any voxel. An empty output is a failed model, not a vote of absence.
- If `n >= 2`, a voxel is accepted when votes `>= max(2, ceil(n/2))`.
- If `n == 1`, the voxel is kept and flagged `single_source`.
- Conflicts keep the highest vote fraction. Ties use anatomical priority, bones first.
- `--unagreed flag` is the default. A voxel with one vote among two or more capable sources is kept and marked in the single-source map. `--unagreed none` drops those voxels.
- `--drop-single-source` removes structures that only one source supported.
- Humerus and clavicle keep the largest component. The four cuff and deltoid muscles keep components of at least 10% of the largest. Islands below 1% are removed. The scapula is not reduced to one component.

MuscleMap is excluded from `n` on non-axial series. A model that was not selected, or that did not run, is not counted.

## Model weights and licences

The extension code and the protocol text in this repository are Apache-2.0. That licence does not relicense the models.

| Model | Role | Licence | Bundled |
|---|---|---|---|
| MRAnnotator Dataset002 | Bone voter | CC BY-NC 4.0 | no |
| TotalSegmentator `total_mr` | Bone voter | Code Apache-2.0; weights downloaded by TotalSegmentator | no |
| TotalSegmentator task 857 | Cuff and girdle voter | TotalSegmentator licence; academic form available | no |
| ARM Lab model3 | 12 arm-muscle voter | Apache-2.0 | no |
| MuscleMap v1.4 | Axial muscle voter | MIT, as stated by the project | no |
| SegmentAnyBone | Optional binary check | CC BY-NC 4.0 | no |
| nnInteractive | Refine connection | Code Apache-2.0; weights CC BY-NC-SA 4.0 | no |

Non-commercial terms apply to MRAnnotator, SegmentAnyBone, nnInteractive weights, and to TotalSegmentator task 857 when the user holds the academic licence. Accept each licence in Shoulder Model Installer before download.

## AI pre-label disclaimer

Every consensus mask, refined mask, and remote result is an AI pre-label. `expert_verified` is always false. An expert must review and correct the mask before it is used for measurement, teaching, or model training. The software does not diagnose, does not approve a segmentation, and does not write into a MONAI Label datastore.

## Protocol

Protocol v3.1 text is included under Apache-2.0 with the co-authors' consent. See [NOTICE](NOTICE) and [docs/en/protocol.md](docs/en/protocol.md). Figures from papers, W-Radiology, and Radiopaedia are not included. The protocol source files remain in the language of the published protocol. The English overview is in `docs/en/protocol.md`.

## Documentation

| Document | Contents |
|---|---|
| [docs/en/user-guide.md](docs/en/user-guide.md) | Module workflow, including LLM-assisted refinement |
| [docs/en/cli.md](docs/en/cli.md) | Command-line reference |
| [docs/en/configuration.md](docs/en/configuration.md) | Settings, environment variables, and config files |
| [docs/en/protocol.md](docs/en/protocol.md) | Protocol v3.1 overview |
| [Resources/Protocol/anatomy_atlas.md](Resources/Protocol/anatomy_atlas.md#6-суставная-губа-гленоида-shoulder_master_v4-метки-38-и-39) | Detailed anatomy atlas; section 6: glenoid labrum (Russian) |
| [Resources/Protocol/labrum_prompt_short_ru.md](Resources/Protocol/labrum_prompt_short_ru.md) | Short glenoid labrum prompt: re-check across sequences and planes |
| [Resources/Protocol/shoulder_master_v4.json](Resources/Protocol/shoulder_master_v4.json) | Label schema v4, including glenoid labrum 38 and labral tear 39 |
| [docs/en/monai-label.md](docs/en/monai-label.md) | MONAI Label companion |
| [docs/en/developer.md](docs/en/developer.md) | Layout, tests, and release archives |
| [docs/en/licences.md](docs/en/licences.md) | Licence table |
| [CONTRIBUTING.md](CONTRIBUTING.md) | How to contribute |
| [CHANGELOG.md](CHANGELOG.md) | Release notes |

## Tests

```bash
python -m pytest Testing/Python -q
```

Tests use synthetic phantoms only. Do not add patient images, DICOM files, or masks from real studies.

## How to cite

Use the concept DOI, which represents all versions: [10.5281/zenodo.25764469](https://doi.org/10.5281/zenodo.25764469). The version DOI for 0.2.2 is [10.5281/zenodo.25764470](https://doi.org/10.5281/zenodo.25764470). Machine-readable metadata is in [CITATION.cff](CITATION.cff).

APA:

Zhilyakov, A. (2026). *SlicerShoulderSeg* (Version 0.3.0) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.25764469

BibTeX:

```bibtex
@software{zhilyakov_slicershoulderseg,
  author    = {Zhilyakov, Andrey},
  title     = {SlicerShoulderSeg},
  year      = {2026},
  version   = {0.3.0},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25764469},
  url       = {https://doi.org/10.5281/zenodo.25764469}
}
```

Cite the model papers listed in [NOTICE](NOTICE). Cite 3D Slicer and MONAI Label when you use them. No separate methods paper for this extension is published yet.

Fedorov A. et al. 3D Slicer as an image computing platform for the Quantitative Imaging Network. Magnetic Resonance Imaging. 2012. https://doi.org/10.1016/j.mri.2012.05.001
