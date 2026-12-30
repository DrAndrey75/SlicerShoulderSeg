"""Install or uninstall SlicerShoulderSeg module paths.

Run inside 3D Slicer:

    exec(open("/path/to/install_shoulderseg.py").read())

or:

    Slicer --no-main-window --python-script install_shoulderseg.py
    Slicer --no-main-window --python-script install_shoulderseg.py -- --uninstall

The installer writes Additional module paths to the Slicer revision settings
file, for example Slicer-34621.ini. Restart Slicer after it finishes.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import zipfile
from pathlib import Path
from urllib.request import urlopen

RELEASES_API = "https://api.github.com/repos/DrAndrey75/SlicerShoulderSeg/releases/latest"
DEFAULT_INSTALL_PARENT = Path.home() / "SlicerShoulderSeg"


def _script_dir() -> Path | None:
    file_name = globals().get("__file__")
    if not file_name:
        return None
    return Path(file_name).resolve().parent


def find_extension_root(explicit: Path | None = None) -> Path | None:
    candidates = []
    if explicit is not None:
        candidates.append(Path(explicit))
    here = _script_dir()
    if here is not None:
        candidates.append(here)
    candidates.append(Path.cwd())
    for candidate in candidates:
        root = candidate.expanduser().resolve()
        if (root / "Consensus" / "Consensus.py").is_file() and (root / "ShoulderSegLib").is_dir():
            return root
        nested = list(root.glob("*/Consensus/Consensus.py"))
        if nested:
            return nested[0].parent.parent
    return None


def _download(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urlopen(url, timeout=120) as response, dest.open("wb") as handle:
        handle.write(response.read())
    return dest


def download_release(version: str | None, zip_url: str | None, dest_parent: Path) -> Path:
    if zip_url is None:
        if version:
            tag = version if version.startswith("v") else f"v{version}"
            zip_url = f"https://github.com/DrAndrey75/SlicerShoulderSeg/releases/download/{tag}/SlicerShoulderSeg-{tag[1:]}.zip"
            version_name = tag[1:]
        else:
            with urlopen(RELEASES_API, timeout=60) as response:
                payload = json.loads(response.read().decode("utf-8"))
            version_name = str(payload.get("tag_name") or "latest").lstrip("v")
            zip_url = ""
            for asset in payload.get("assets") or []:
                name = str(asset.get("name") or "")
                if name.endswith(".zip"):
                    zip_url = asset.get("browser_download_url") or ""
                    break
            if not zip_url:
                zip_url = payload.get("zipball_url") or ""
            if not zip_url:
                raise RuntimeError("latest release has no zip download")
    else:
        version_name = version or "custom"
    dest = Path(dest_parent) / version_name
    dest.mkdir(parents=True, exist_ok=True)
    archive = Path(tempfile.mkdtemp()) / "SlicerShoulderSeg.zip"
    _download(zip_url, archive)
    with zipfile.ZipFile(archive) as handle:
        handle.extractall(dest)
    found = find_extension_root(dest)
    if found is None:
        raise RuntimeError(f"downloaded archive did not contain the extension: {dest}")
    return found


def revision_settings_file() -> Path | None:
    try:
        import slicer  # type: ignore

        settings = slicer.app.revisionUserSettings()
        name = settings.fileName()
        return Path(name) if name else None
    except Exception:
        return None


def _add_lib(root: Path) -> None:
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))


def _settings_paths(current) -> list[str]:
    if current in (None, "", "@Invalid()", ()):
        return []
    if isinstance(current, (list, tuple)):
        return [str(item) for item in current if str(item).strip()]
    return [item.strip().strip('"') for item in str(current).split(",") if item.strip().strip('"')]


def apply_with_slicer(paths: list[str], remove_old: bool, uninstall: bool = False) -> Path:
    """Write Additional module paths through Slicer and flush them to the INI."""
    import slicer  # type: ignore

    settings = slicer.app.revisionUserSettings()
    existing = _settings_paths(settings.value("Modules/AdditionalPaths"))
    kept = []
    for item in existing:
        text = str(item)
        old = "SlicerShoulderSeg" in Path(text).parts or (
            Path(text).name in {"Consensus", "ShoulderProtocol", "ShoulderRefine", "MONAILabelExchange", "ModelInstaller"}
            and (Path(text).parent / "ShoulderSegLib").is_dir()
        )
        if uninstall and (old or text in paths):
            continue
        if remove_old and old and text not in paths:
            continue
        if text not in kept:
            kept.append(text)
    if not uninstall:
        for item in paths:
            if item not in kept:
                kept.append(item)
    # Slicer reads this key as a string list. A single comma-separated string is
    # rewritten to an empty value on the next start.
    settings.setValue("Modules/AdditionalPaths", kept if kept else [])
    settings.sync()
    name = settings.fileName()
    if not name:
        raise RuntimeError("Slicer revision settings file is unknown")
    return Path(name)


def _in_slicer() -> bool:
    try:
        import slicer  # type: ignore

        return slicer.app is not None
    except Exception:
        return False


def ask_restart(uninstall: bool = False) -> None:
    message = (
        "SlicerShoulderSeg module paths were removed. Restart 3D Slicer to finish uninstalling."
        if uninstall
        else "SlicerShoulderSeg module paths were updated. Restart 3D Slicer to load the modules."
    )
    print(message)
    try:
        import slicer  # type: ignore

        if slicer.util.mainWindow() is not None:
            slicer.util.infoDisplay(message + "\n\nPlease restart Slicer.")
    except Exception:
        return


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Install SlicerShoulderSeg into 3D Slicer")
    parser.add_argument("--uninstall", action="store_true")
    parser.add_argument("--version", default=None, help="Release version to download when the script is not inside the extension")
    parser.add_argument("--zip-url", default=None, help="Release zip URL")
    parser.add_argument("--settings-file", type=Path, default=None, help="Settings INI file. Default: Slicer revision settings")
    parser.add_argument("--extension-root", type=Path, default=None)
    parser.add_argument("--install-parent", type=Path, default=DEFAULT_INSTALL_PARENT)
    args = parser.parse_args(argv)

    root = find_extension_root(args.extension_root)
    if root is None and not args.uninstall:
        print("Extension folder not found beside this script. Downloading a release.")
        root = download_release(args.version, args.zip_url, args.install_parent)
    if root is None and args.uninstall:
        root = args.install_parent

    settings_file = args.settings_file or revision_settings_file()
    if settings_file is None:
        print("INSTALL_FAILED")
        print("Could not find the Slicer revision settings file. Pass --settings-file.")
        return 1

    if root is not None and (Path(root) / "ShoulderSegLib").is_dir():
        _add_lib(Path(root))
    from ShoulderSegLib.slicer_settings import (
        backup_settings,
        install_paths,
        missing_module_paths,
        module_paths,
        read_additional_paths,
        uninstall_paths,
    )

    settings_file = Path(settings_file)
    in_slicer = _in_slicer()
    try:
        if in_slicer:
            backup = backup_settings(settings_file)
            wanted = module_paths(Path(root)) if root is not None and (Path(root) / "Consensus").is_dir() else []
            written = apply_with_slicer(wanted, remove_old=True, uninstall=args.uninstall)
            settings_file = written
            result = {"backup": None if backup is None else str(backup), "added": wanted, "removed": []}
        elif args.uninstall:
            result = uninstall_paths(settings_file, Path(root) if root and (Path(root) / "Consensus").is_dir() else None)
        else:
            result = install_paths(settings_file, Path(root))
    except Exception as exc:
        print("INSTALL_FAILED")
        print(str(exc))
        return 1

    # Re-read the INI after the write. Inside Slicer this happens only after settings.sync().
    stored = read_additional_paths(settings_file)
    if args.uninstall:
        wanted_now = set(module_paths(Path(root))) if root is not None and (Path(root) / "Consensus").is_dir() else set()
        leftover = [item for item in stored if str(Path(item).resolve()) in wanted_now]
        ok = not leftover
    else:
        missing = missing_module_paths(settings_file, Path(root))
        ok = not missing

    if args.uninstall:
        print("Removed SlicerShoulderSeg module paths." if ok else "INSTALL_FAILED")
    else:
        print("Extension root: " + str(root))
        print("Module paths:")
        for item in module_paths(Path(root)):
            print("  " + item)
    if result.get("backup"):
        print("Settings backup: " + result["backup"])
    print("Settings file: " + str(settings_file))
    if ok:
        print("INSTALL_OK" if not args.uninstall else "UNINSTALL_OK")
        ask_restart(args.uninstall)
        return 0
    print("INSTALL_FAILED")
    if args.uninstall:
        print("These module paths are still in the settings file:")
        for item in leftover:
            print("  " + item)
    else:
        print("These module paths were not written:")
        for item in missing:
            print("  " + item)
    return 1


def _finish(code: int) -> None:
    """Leave a headless Slicer process without a forced interpreter shutdown."""
    if _in_slicer():
        import slicer  # type: ignore

        if slicer.util.mainWindow() is None:
            slicer.app.exit(code)
            return
    raise SystemExit(code)


if __name__ == "__main__":
    # Slicer --python-script may pass a leading "--".
    argv = sys.argv[1:]
    if argv and argv[0] == "--":
        argv = argv[1:]
    _finish(main(argv))
