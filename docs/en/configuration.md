# Configuration

Paths are settings. The original pipeline placeholders are not used.

## Precedence

Highest first:

1. Explicit overrides in code
2. Environment variables `SHOULDERSEG_*`
3. Slicer application settings under `SlicerShoulderSeg/`
4. JSON file `~/.slicer_shoulder_seg/config.json`, the file named by `SHOULDERSEG_CONFIG`, or the CLI flag `--config`
5. Defaults

`--config` overrides `SHOULDERSEG_CONFIG` for that run.

## Settings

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
| LLM provider | `SHOULDERSEG_LLM_PROVIDER` | `openai`. Also `xai`, `openrouter`, `anthropic`, `gemini`, `custom`, or `ollama` |
| LLM API key | `SHOULDERSEG_LLM_API_KEY` | empty; required for a cloud provider. Stored in Slicer settings or this environment variable, not in the JSON config file |
| LLM base URL | `SHOULDERSEG_LLM_BASE_URL` | `https://api.openai.com/v1` |
| LLM model | `SHOULDERSEG_LLM_MODEL` | `gpt-6.2-sol` |
| LLM prompt limit | `SHOULDERSEG_LLM_MAX_CHARS` | `24000` |
| Send mask slices | `SHOULDERSEG_LLM_SEND_SLICES` | false |
| Slice consent | `SHOULDERSEG_LLM_SLICE_CONSENT` | false |
| Protected root | `SHOULDERSEG_PROTECTED_ROOT` | empty; the CLI also accepts `--protected-root` |

## User data directory

`SHOULDERSEG_HOME` sets the user data directory. If it is unset, the directory is `~/.slicer_shoulder_seg`. Reading settings does not create that directory. It is created when a config file, licence record, or weights folder is written.

`SHOULDERSEG_ROOT` points at the extension root when the layout is unusual.

## Example files

- `environment/config.example.json`
- `environment/shoulderseg.env.example`

Copy an example, edit the paths, and pass `--config` or set `SHOULDERSEG_CONFIG`. Do not commit a file that contains a token or an API key. The LLM API key is not saved in `config.json`. Set `SHOULDERSEG_LLM_API_KEY` or enter the key in Slicer, where it is stored in Slicer application settings.

## Licence records

Acceptance is stored in the user data directory as `licence_acceptance.json`. The installer refuses to download a model until that model is accepted. The record is local. It does not replace the licence text.

## Companion server variables

These are read by `monailabel/server.py`, not by the settings table above:

| Variable | Default | Meaning |
|---|---|---|
| `SHOULDERSEG_REMOTE_HOST` | `127.0.0.1` | Bind address |
| `SHOULDERSEG_REMOTE_PORT` | `8010` | Port |
| `SHOULDERSEG_REMOTE_TOKEN` | empty | Optional bearer token |
| `SHOULDERSEG_REMOTE_EXECUTE` | unset | Inference stays off until this is `1` |

Bind to localhost unless the network is trusted.

The older settings page [settings.md](settings.md) lists the same settings table.
