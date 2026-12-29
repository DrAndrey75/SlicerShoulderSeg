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
from ShoulderSegLib.llm import refine_mask, status as llm_status, test_connection  # noqa: E402
from ShoulderSegLib.muscle_corrector import correct_muscles  # noqa: E402
from ShoulderSegLib.nninteractive_client import ping  # noqa: E402
from ShoulderSegLib.settings import get_settings, load_file_config, save_file_config  # noqa: E402


class ShoulderRefine(ScriptedLoadableModule):
    def __init__(self, parent):
        super().__init__(parent)
        parent.title = "Shoulder Refine"
        parent.categories = ["Segmentation"]
        parent.dependencies = []
        parent.contributors = ["Andrey Zhilyakov"]
        parent.helpText = (
            "Stage-3 bone healing and the conservative muscle corrector. "
            "Results remain AI-assisted and need expert review. "
            "nnInteractive is contacted at the URL in settings (default port 1527). "
            "LLM refinement is off by default. A local OpenAI-compatible server such as Ollama "
            "can run without a key. A non-local provider needs your own key and sends the text summary off this computer."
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
        llm_box = ctk.ctkCollapsibleButton()
        llm_box.text = "LLM-assisted refinement"
        llm_box.collapsed = True
        self.layout.addWidget(llm_box)
        llm_form = qt.QFormLayout(llm_box)
        cfg = get_settings()
        self.llmEnable = qt.QCheckBox("Enable optional LLM refinement")
        self.llmEnable.checked = bool(cfg.get("llm_enabled"))
        llm_form.addRow(self.llmEnable)
        self.llmUrl = qt.QLineEdit(str(cfg.get("llm_base_url") or "http://127.0.0.1:11434/v1"))
        llm_form.addRow("Base URL:", self.llmUrl)
        self.llmModel = qt.QLineEdit(str(cfg.get("llm_model") or "qwen2.5:7b"))
        llm_form.addRow("Model:", self.llmModel)
        self.llmKey = qt.QLineEdit(str(cfg.get("llm_api_key") or ""))
        self.llmKey.setEchoMode(qt.QLineEdit.Password)
        llm_form.addRow("API key (optional for local):", self.llmKey)
        self.llmOut = ctk.ctkPathLineEdit()
        self.llmOut.filters = ctk.ctkPathLineEdit.Files
        llm_form.addRow("New mask:", self.llmOut)
        self.sliceCheck = qt.QCheckBox("Send downsampled mask slices")
        self.sliceCheck.checked = False
        self.sliceConsent = qt.QCheckBox("I consent to sending those mask slices")
        self.sliceConsent.checked = False
        llm_form.addRow(self.sliceCheck)
        llm_form.addRow(self.sliceConsent)
        self.llmWarn = qt.QLabel(llm_status()["warning"])
        self.llmWarn.setWordWrap(True)
        llm_form.addRow(self.llmWarn)
        llm_buttons = qt.QHBoxLayout()
        self.llmTestBtn = qt.QPushButton("Test connection")
        self.llmPreviewBtn = qt.QPushButton("Preview edits")
        self.llmApplyBtn = qt.QPushButton("Apply")
        llm_buttons.addWidget(self.llmTestBtn)
        llm_buttons.addWidget(self.llmPreviewBtn)
        llm_buttons.addWidget(self.llmApplyBtn)
        llm_form.addRow(llm_buttons)
        self.llmTestBtn.connect("clicked()", self.testLlm)
        self.llmPreviewBtn.connect("clicked()", lambda: self.runLlm(True))
        self.llmApplyBtn.connect("clicked()", lambda: self.runLlm(False))
        self.llmUrl.connect("textChanged(QString)", lambda _t: self.refreshLlmWarning())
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

    def refreshLlmWarning(self):
        url = self.llmUrl.text
        local = any(token in url for token in ("localhost", "127.0.0.1", "[::1]"))
        if local:
            self.llmWarn.setText("Local URL. The request stays on this computer if the server is local.")
        else:
            self.llmWarn.setText(
                "Warning: this URL is not local. The structured summary, and mask slices if you consent, will leave this computer."
            )

    def _saveLlmSettings(self):
        data = load_file_config()
        data.update(
            {
                "llm_enabled": bool(self.llmEnable.checked),
                "llm_base_url": self.llmUrl.text,
                "llm_model": self.llmModel.text,
                "llm_api_key": self.llmKey.text,
                "llm_send_slices": bool(self.sliceCheck.checked),
                "llm_slice_consent": bool(self.sliceConsent.checked),
            }
        )
        save_file_config(data)

    def testLlm(self):
        self._saveLlmSettings()
        try:
            result = test_connection(get_settings())
        except Exception as exc:
            slicer.util.errorDisplay(str(exc))
            return
        self.log.setPlainText(json.dumps(result, indent=2))

    def runLlm(self, dry):
        self._saveLlmSettings()
        src = self.maskPath.currentPath
        dest = self.llmOut.currentPath or self.outPath.currentPath
        if not src or not Path(src).is_file():
            slicer.util.warningDisplay("Choose a consensus mask")
            return
        if not dry and not dest:
            slicer.util.warningDisplay("Choose a new mask path; the input is not overwritten")
            return
        if dry and not dest:
            dest = str(Path(src).with_name(Path(src).name + ".llm-preview.nii.gz"))
        try:
            report = refine_mask(Path(src), Path(dest), dry_run=dry, settings=get_settings())
        except Exception as exc:
            slicer.util.errorDisplay(str(exc))
            return
        self.log.setPlainText(Path(report["report"]).read_text(encoding="utf-8"))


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
        from ShoulderSegLib.llm import build_system_prompt

        self.assertIn("remove_component", build_system_prompt(4000))
