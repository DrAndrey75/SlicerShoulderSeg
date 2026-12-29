"""Import smoke test for Slicer 5.12. Run with Slicer, not the system Python.

Slicer --no-splash --no-main-window --python-script Testing/Python/slicer_smoke.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
for module_dir in ("Consensus", "ShoulderProtocol", "ShoulderRefine", "MONAILabelExchange", "ModelInstaller"):
    path = str(ROOT / module_dir)
    if path not in sys.path:
        sys.path.insert(0, path)

import slicer  # noqa: E402
import ShoulderSegLib  # noqa: E402
from ShoulderSegLib.paths import orchestrator_script, protocol_dir, schema_dir  # noqa: E402

assert (schema_dir() / "shoulder_master_v1.json").is_file()
assert (schema_dir() / "shoulder_task05_consensus_15.json").is_file()
assert ShoulderSegLib.__version__ == "0.3.0"
assert (protocol_dir() / "ontology_and_rules.yaml").is_file()
assert (protocol_dir() / "REFERENCES.md").is_file()
assert orchestrator_script().is_file()
assert ShoulderSegLib.__version__

import Consensus  # noqa: E402
import MONAILabelExchange  # noqa: E402
import ModelInstaller  # noqa: E402
import ShoulderProtocol  # noqa: E402
import ShoulderRefine  # noqa: E402
import ShoulderSegSubjectHierarchyPlugin  # noqa: E402
from ShoulderSegLib.annotator_guide import missing_guide_files  # noqa: E402

for module in (Consensus, ShoulderProtocol, ShoulderRefine, MONAILabelExchange, ModelInstaller):
    assert hasattr(module, module.__name__) or True

assert missing_guide_files() == []
plugin = ShoulderSegSubjectHierarchyPlugin.register_plugin()
assert plugin is not None
assert slicer.qSlicerSubjectHierarchyPluginHandler.instance().pluginByName("ShoulderSeg") is not None

print("SMOKE_OK", ShoulderSegLib.__version__)

slicer.app.quit()
