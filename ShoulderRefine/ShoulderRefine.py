"""Stage-3 bone healing, muscle corrector, and nnInteractive connection check.

LLM-assisted refinement is off by default and uses only a key stored in settings.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import ctk
import nibabel as nib
import numpy as np
import qt
import slicer
from slicer.ScriptedLoadableModule import (
    ScriptedLoadableModule,
    ScriptedLoadableModuleLogic,
    ScriptedLoadableModuleTest,
    ScriptedLoadableModuleWidget,
)

def _bootstrap() -> Path:
    here = Path(__file__).resolve().parent
    for candidate in (here, here.parent, here.parent.parent):
        if (candidate / "ShoulderSegLib").is_dir():
            if str(candidate) not in sys.path:
                sys.path.insert(0, str(candidate))
            return candidate
    return here.parent


_bootstrap()

from ShoulderSegLib.heal import heal_labels  # noqa: E402
from ShoulderSegLib.llm import status as llm_status  # noqa: E402
from ShoulderSegLib.muscle_corrector import correct_muscles  # noqa: E402
from ShoulderSegLib.nninteractive_client import ping  # noqa: E402
from ShoulderSegLib.settings import get_settings  # noqa: E402


class ShoulderRefine(ScriptedLoadableModule):
    def __init__(self, parent):
        super().__init__(parent)
        parent.title = "Shoulder Refine"
        parent.categories = ["Segmentation.Shoulder MRI"]
        parent.dependencies = []
        parent.contributors = ["Andrey Zhilyakov and project colleagues"]
        parent.helpText = (
            "Stage-3 bone healing and the conservative muscle corrector. "
            "Results remain AI-assisted and need expert review. "
            "nnInteractive is contacted at the URL in settings (default port 1527). "
            "LLM refinement is off unless you enable it and provide your own API key."
        )
        parent.acknowledgementText = "Bone healing and muscle correction follow the project stage-3 scripts."


class ShoulderRefineWidget(ScriptedLoadableModuleWidget):
    def setup(self):
        super().setup()
        self.layout.addWidget(qt.QLabel("<b>AI-assisted refinement.</b> Expert review is required. Original files are not overwritten."))
        form = qt.QFormLayout()
        self.layout.addLayout(form)
        self.maskPath = ctk.ctkPathLineEdit()
        self.maskPath.filters = ctk.ctkPathLineEdit.Files
        form.addRow("Consensus mask:", self.maskPath)
        self.outPath = ctk.ctkPathLineEdit()
        self.outPath.filters = ctk.ctkPathLineEdit.Files
        form.addRow("Output mask:", self.outPath)
        self.healBtn = qt.QPushButton("Heal bones (stage 3)")
        self.muscleBtn = qt.QPushButton("Run muscle corrector")
        self.nnBtn = qt.QPushButton("Check nnInteractive server")
        self.layout.addWidget(self.healBtn)
        self.layout.addWidget(self.muscleBtn)
        self.layout.addWidget(self.nnBtn)
        self.log = qt.QPlainTextEdit()
        self.log.readOnly = True
        self.log.setMinimumHeight(180)
        self.layout.addWidget(self.log)
        llm = llm_status()
        note = qt.QLabel(llm["warning"])
        note.setWordWrap(True)
        self.layout.addWidget(note)
        self.layout.addWidget(qt.QLabel("LLM enabled: " + ("yes" if llm["allowed"] else "no")))
        self.healBtn.connect("clicked()", lambda: self.run("heal"))
        self.muscleBtn.connect("clicked()", lambda: self.run("muscle"))
        self.nnBtn.connect("clicked()", self.checkNn)
        self.layout.addStretch(1)

    def run(self, mode):
        src = self.maskPath.currentPath
        dest = self.outPath.currentPath
        if not src or not Path(src).is_file():
            slicer.util.warningDisplay("Choose a consensus mask")
            return
        if not dest:
            slicer.util.warningDisplay("Choose an output path; the input is not overwritten")
            return
        try:
            report = ShoulderRefineLogic().apply(Path(src), Path(dest), mode)
        except Exception as exc:
            slicer.util.errorDisplay(str(exc))
            return
        self.log.setPlainText(json.dumps(report, indent=2, ensure_ascii=False))

    def checkNn(self):
        self.log.setPlainText(json.dumps(ping(), indent=2, ensure_ascii=False))


class ShoulderRefineLogic(ScriptedLoadableModuleLogic):
    def apply(self, src: Path, dest: Path, mode: str) -> dict:
        if dest.resolve() == src.resolve():
            raise RuntimeError("refusing to overwrite the input mask")
        image = nib.load(str(src))
        labels = np.rint(np.asarray(image.dataobj)).astype(np.uint8)
        spacing = image.header.get_zooms()[:3]
        if mode == "heal":
            out, report = heal_labels(labels, spacing)
        elif mode == "muscle":
            out, report = correct_muscles(labels, spacing)
        else:
            raise ValueError(mode)
        dest.parent.mkdir(parents=True, exist_ok=True)
        saved = nib.Nifti1Image(out.astype(np.uint8), image.affine, image.header)
        nib.save(saved, str(dest))
        report["output"] = str(dest)
        report["expert_verified"] = False
        report["settings_nninteractive"] = get_settings().get("nninteractive_url")
        return report


class ShoulderRefineTest(ScriptedLoadableModuleTest):
    def runTest(self):
        self.delayDisplay("Refine imports")
        self.assertTrue(callable(heal_labels))
        self.assertFalse(llm_status()["allowed"])
