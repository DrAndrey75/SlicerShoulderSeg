# Settings

The current configuration reference is [configuration.md](configuration.md).

Server paths from the original pipeline are not used. Each path is a setting.

Precedence, highest first:

1. Explicit overrides in code
2. Environment variables
3. Slicer application settings under `SlicerShoulderSeg/`
4. JSON file `~/.slicer_shoulder_seg/config.json`, the file named by `SHOULDERSEG_CONFIG`, or the CLI flag `--config`
5. Defaults

`SHOULDERSEG_HOME` sets the user data directory. If it is unset, the directory is `~/.slicer_shoulder_seg`. Reading settings does not create that directory.

The CLI flag `--config` selects the JSON settings file for that run and overrides `SHOULDERSEG_CONFIG`.

An example file is `environment/config.example.json`. Do not commit a file that contains a token or an API key.
