# Developer guide

## Layout

| Path | Role |
|---|---|
| `CMakeLists.txt` | Extension metadata and scripted-module build |
| `Consensus/`, `ShoulderProtocol/`, `ShoulderRefine/`, `MONAILabelExchange/`, `ModelInstaller/` | Scripted Slicer modules. Helper scripts stay in a subpackage, because Slicer loads every top-level `.py` file in these folders as a module. |
| `ShoulderSegLib/` | Shared Python library |
| `orchestrator/shoulder_consensus.py` | Batch consensus CLI |
| `monailabel/` | Companion server and label schemas |
| `Resources/Protocol/` | Protocol v3.1 text, without published figures |
| `Screenshots/` | Slicer captures used by the homepage and the Extensions Index |
| `Testing/Python/` | Synthetic tests |
| `docs/en/` | English documentation |
| `docs/ru/` | Russian user notes |

The installed layout places `ShoulderSegLib` next to `SlicerShoulderSegResources`, which holds `Resources` and `orchestrator`.

## Version

`ShoulderSegLib/version.py` holds `__version__`. The current version is 0.3.0.

## Tests

```bash
python -m pytest Testing/Python -q
```

Tests use synthetic phantoms. Do not add patient data.

Slicer smoke test, with Slicer 5.12 on the path:

```bash
Slicer --no-splash --no-main-window --python-script Testing/Python/slicer_smoke.py
```

The smoke script must call `slicer.app.quit()`.

## Release archive

```bash
python scripts/make_release_archive.py --out-dir /tmp/slicer-shoulder-seg-release --version 0.3.0
```

The archive contains the scripted extension, documentation, and screenshots. It does not contain weights, patient data, or a CMake build.

## Metadata

`CMakeLists.txt` sets:

- homepage `https://github.com/DrAndrey75/SlicerShoulderSeg`
- category `Segmentation`
- contributor `Andrey Zhilyakov`
- icon and screenshot URLs on `raw.githubusercontent.com/DrAndrey75/SlicerShoulderSeg/main/`

Maintainer: GitHub `@DrAndrey75`.

## Safety rules for changes

- Keep the datastore guard in front of every consensus write.
- Do not invent cutoff planes.
- Do not bundle weights.
- Do not log tokens, API keys, or personal paths.
- Keep `expert_verified` false unless a later, separately reviewed workflow records a real expert decision. This release never sets it true.
