# Settings

Server paths from the original pipeline (`${SHOULDER_PIPELINE_ROOT}`, `${MONAI_WORKSPACE}`, `${CONDA_ROOT}`, `${SLICER_HOME}`) are not used. Each path is a setting.

Precedence, highest first:

1. Explicit overrides in code
2. Environment variables
3. Slicer application settings under `SlicerShoulderSeg/`
4. JSON file `~/.slicer_shoulder_seg/config.json`, the file named by `SHOULDERSEG_CONFIG`, or the CLI flag `--config`
5. Defaults

| Setting | Environment variable | Default |
|---|---|---|
| External Python | `SHOULDERSEG_PYTHON` | empty; the CLI then uses the current interpreter |
| Conda environment | `SHOULDERSEG_CONDA_ENV` | empty |
| MuscleMap Python | `SHOULDERSEG_MUSCLEMAP_PYTHON` | empty |
| Weights folder | `SHOULDERSEG_WEIGHTS` | `~/.slicer_shoulder_seg/weights` |
| nnU-Net results | `SHOULDERSEG_NNUNET_RESULTS` | weights folder `/mrannotator` |
| ARM Lab root | `SHOULDERSEG_ARMSLAB_ROOT` | weights folder `/armslab` |
| ARM Lab dataset id | `SHOULDERSEG_ARMSLAB_DATASET` | `795` |
| SegmentAnyBone Python | `SHOULDERSEG_SAB_PYTHON` | external Python |
| SegmentAnyBone wrapper | `SHOULDERSEG_SAB_WRAPPER` | empty; the check stays off until set |
| MONAI Label URL | `SHOULDERSEG_MONAI_URL` | `http://127.0.0.1:8000` |
| MONAI Label token | `SHOULDERSEG_MONAI_TOKEN` | empty |
| nnInteractive URL | `SHOULDERSEG_NNINTERACTIVE_URL` | `http://127.0.0.1:1527` |
| nnInteractive token | `SHOULDERSEG_NNINTERACTIVE_TOKEN` | empty |
| Remote consensus URL | `SHOULDERSEG_REMOTE_URL` | empty; remote mode then uses the MONAI Label URL |
| Remote token | `SHOULDERSEG_REMOTE_TOKEN` | empty |
| GPU index | `SHOULDERSEG_GPU` | `0`; `-1` means CPU |
| Use Slicer Python | `SHOULDERSEG_USE_SLICER_PYTHON` | false |
| LLM enabled | `SHOULDERSEG_LLM_ENABLED` | false |
| LLM API key | `SHOULDERSEG_LLM_API_KEY` | empty |
| Protected root | `SHOULDERSEG_PROTECTED_ROOT` | empty; the CLI also accepts `--protected-root` |

`SHOULDERSEG_HOME` sets the user data directory. If it is unset, the directory is `~/.slicer_shoulder_seg`. Reading settings does not create that directory. It is created when a config file, licence record, or weights folder is written. Set `SHOULDERSEG_HOME` before the first run if the default home directory should not be used.

`SHOULDERSEG_ROOT` points at the extension root when the layout is unusual.

The CLI flag `--config` selects the JSON settings file for that run and overrides `SHOULDERSEG_CONFIG`.

An example file is `environment/config.example.json`. Copy it, edit the paths, and pass `--config` or set `SHOULDERSEG_CONFIG`. Do not commit a file that contains a token or an API key.

Licence acceptance is stored in the user data directory as `licence_acceptance.json`. The installer refuses to download a model until that model is accepted.

`SHOULDERSEG_PROTECTED_ROOT` or `--protected-root` refuses an output folder that is inside that directory. Use it for a MONAI Label `datasets` folder.
