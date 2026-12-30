"""Installer settings edits and subject-hierarchy action selection. No patient data."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ShoulderSegLib.hierarchy_actions import ACTION_PROTOCOL, ACTION_SERIES, ACTION_STUDY, actions_for_item, should_harmonise
from ShoulderSegLib.slicer_settings import install_paths, missing_module_paths, read_additional_paths, uninstall_paths


def test_installer_registers_module_paths_and_removes_old(tmp_path):
    settings = tmp_path / "Slicer-34621.ini"
    settings.write_text(
        "[Modules]\nAdditionalPaths=/old/SlicerShoulderSeg/Consensus, /opt/other/Module\n",
        encoding="utf-8",
    )
    extension = tmp_path / "SlicerShoulderSeg-0.3.0"
    for name in ("Consensus", "ShoulderProtocol", "ShoulderRefine", "MONAILabelExchange", "ModelInstaller", "ShoulderSegLib"):
        (extension / name).mkdir(parents=True)
    (extension / "Consensus" / "Consensus.py").write_text("# stub\n", encoding="utf-8")

    result = install_paths(settings, extension)
    paths = read_additional_paths(settings)
    assert str((extension / "Consensus").resolve()) in paths
    assert "/opt/other/Module" in paths
    assert "/old/SlicerShoulderSeg/Consensus" not in paths
    assert result["backup"] and Path(result["backup"]).is_file()

    again = install_paths(settings, extension)
    assert again["added"] == []
    assert read_additional_paths(settings).count(str((extension / "Consensus").resolve())) == 1

    removed = uninstall_paths(settings, extension)
    left = read_additional_paths(settings)
    assert str((extension / "Consensus").resolve()) not in left
    assert "/opt/other/Module" in left
    assert removed["removed"]
    assert missing_module_paths(settings, extension)


def test_module_folders_expose_only_the_scripted_module():
    module_dirs = ("Consensus", "ShoulderProtocol", "ShoulderRefine", "MONAILabelExchange", "ModelInstaller")
    for name in module_dirs:
        folder = ROOT / name
        top_level = sorted(path.name for path in folder.glob("*.py"))
        assert top_level == [f"{name}.py"], (name, top_level)
    assert (ROOT / "Consensus" / "shoulderseg" / "ShoulderSegSubjectHierarchyPlugin.py").is_file()
    assert (ROOT / "Consensus" / "shoulderseg" / "runtime.py").is_file()


def test_hierarchy_actions():
    assert actions_for_item("scalar_volume") == [ACTION_SERIES]
    assert actions_for_item("segmentation") == [ACTION_PROTOCOL]
    assert actions_for_item("study", 3) == [ACTION_STUDY]
    assert actions_for_item("folder", 0) == []
    assert should_harmonise(1) is False
    assert should_harmonise(2) is True
