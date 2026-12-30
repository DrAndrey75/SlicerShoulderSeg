"""Accept model licences and install weights or Python packages on demand."""
from __future__ import annotations

import json
import sys
from pathlib import Path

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

from ShoulderSegLib.installer import install_model, install_python_packages, record_acceptance, status  # noqa: E402
from ShoulderSegLib.models import MODELS  # noqa: E402
from ShoulderSegLib.settings import get_settings, load_file_config, save_file_config, save_slicer_secret  # noqa: E402


class ModelInstaller(ScriptedLoadableModule):
    def __init__(self, parent):
        super().__init__(parent)
        parent.title = "Shoulder Model Installer"
        parent.categories = ["Segmentation"]
        parent.dependencies = []
        parent.contributors = ["Andrey Zhilyakov"]
        parent.helpText = (
            "Weights are not bundled. Accept each model licence before download. "
            "MRAnnotator and SegmentAnyBone are CC BY-NC 4.0. nnInteractive weights are CC BY-NC-SA 4.0. "
            "TotalSegmentator task 857 needs its own licence. ARM Lab is Apache-2.0. MuscleMap is MIT."
        )
        parent.acknowledgementText = "Model weights remain under the licences of their authors."


class ModelInstallerWidget(ScriptedLoadableModuleWidget):
    def setup(self):
        super().setup()
        warn = qt.QLabel(
            "<b>Licences.</b> Non-commercial models: MRAnnotator, SegmentAnyBone, nnInteractive, "
            "and TotalSegmentator task 857 under its academic licence. Read each licence before accepting."
        )
        warn.setWordWrap(True)
        self.layout.addWidget(warn)
        self.modelCombo = qt.QComboBox()
        for key, meta in MODELS.items():
            self.modelCombo.addItem(f"{key}: {meta['title']}", key)
        self.layout.addWidget(self.modelCombo)
        self.licenceText = qt.QPlainTextEdit()
        self.licenceText.readOnly = True
        self.licenceText.setMaximumHeight(140)
        self.layout.addWidget(self.licenceText)
        self.acceptCheck = qt.QCheckBox("I have read and accept this model's licence")
        self.layout.addWidget(self.acceptCheck)
        row = qt.QHBoxLayout()
        self.layout.addLayout(row)
        self.acceptBtn = qt.QPushButton("Record acceptance")
        self.installBtn = qt.QPushButton("Install / show download steps")
        self.statusBtn = qt.QPushButton("Refresh status")
        row.addWidget(self.acceptBtn)
        row.addWidget(self.installBtn)
        row.addWidget(self.statusBtn)

        form = qt.QFormLayout()
        self.layout.addLayout(form)
        cfg = get_settings()
        self.pythonEdit = qt.QLineEdit(str(cfg.get("python_executable") or ""))
        form.addRow("External Python:", self.pythonEdit)
        self.weightsEdit = qt.QLineEdit(str(cfg.get("weights_dir") or ""))
        form.addRow("Weights folder:", self.weightsEdit)
        self.monaiEdit = qt.QLineEdit(str(cfg.get("monai_url") or ""))
        form.addRow("MONAI Label URL:", self.monaiEdit)
        self.nnEdit = qt.QLineEdit(str(cfg.get("nninteractive_url") or ""))
        form.addRow("nnInteractive URL:", self.nnEdit)
        self.remoteEdit = qt.QLineEdit(str(cfg.get("remote_url") or ""))
        form.addRow("Remote consensus URL:", self.remoteEdit)
        self.llmCheck = qt.QCheckBox("Enable optional LLM refinement (off by default)")
        self.llmCheck.checked = bool(cfg.get("llm_enabled"))
        self.layout.addWidget(self.llmCheck)
        self.keyEdit = qt.QLineEdit(str(cfg.get("llm_api_key") or ""))
        self.keyEdit.setEchoMode(qt.QLineEdit.Password)
        form.addRow("Your LLM API key:", self.keyEdit)
        self.saveBtn = qt.QPushButton("Save settings")
        self.pipBtn = qt.QPushButton("Install numpy nibabel scipy into external Python")
        self.layout.addWidget(self.saveBtn)
        self.layout.addWidget(self.pipBtn)
        self.log = qt.QPlainTextEdit()
        self.log.readOnly = True
        self.layout.addWidget(self.log)

        self.modelCombo.connect("currentIndexChanged(int)", lambda _i: self.showLicence())
        self.acceptBtn.connect("clicked()", self.accept)
        self.installBtn.connect("clicked()", self.install)
        self.statusBtn.connect("clicked()", self.refresh)
        self.saveBtn.connect("clicked()", self.saveSettings)
        self.pipBtn.connect("clicked()", self.installPackages)
        self.showLicence()
        self.refresh()
        self.layout.addStretch(1)

    def currentKey(self):
        return self.modelCombo.currentData or list(MODELS)[self.modelCombo.currentIndex]

    def showLicence(self):
        meta = MODELS[self.currentKey()]
        self.licenceText.setPlainText(
            f"{meta['title']}\nLicence: {meta['licence']}\n{meta['licence_url']}\n"
            f"Source: {meta['homepage']}\nDownload: {meta['download']}\n"
            f"Citation: {meta['citation']}\n{meta['notes']}"
        )
        self.acceptCheck.checked = False

    def accept(self):
        if not self.acceptCheck.checked:
            slicer.util.warningDisplay("Tick the licence box to record acceptance")
            return
        record_acceptance(self.currentKey(), True)
        self.refresh()

    def install(self):
        result = install_model(self.currentKey())
        self.log.setPlainText(json.dumps(result, indent=2, ensure_ascii=False))

    def refresh(self):
        self.log.setPlainText(json.dumps(status(), indent=2, ensure_ascii=False))

    def saveSettings(self):
        cfg = load_file_config()
        cfg.pop("llm_api_key", None)
        cfg.update(
            {
                "python_executable": self.pythonEdit.text,
                "weights_dir": self.weightsEdit.text,
                "monai_url": self.monaiEdit.text,
                "nninteractive_url": self.nnEdit.text,
                "remote_url": self.remoteEdit.text,
                "llm_enabled": bool(self.llmCheck.checked),
            }
        )
        path = save_file_config(cfg)
        save_slicer_secret("llm_api_key", self.keyEdit.text)
        self.log.setPlainText(f"Saved {path}")

    def installPackages(self):
        self.saveSettings()
        result = install_python_packages(["numpy", "nibabel", "scipy", "SimpleITK"])
        self.log.setPlainText(json.dumps(result, indent=2)[:4000])


class ModelInstallerLogic(ScriptedLoadableModuleLogic):
    def status(self):
        return status()


class ModelInstallerTest(ScriptedLoadableModuleTest):
    def runTest(self):
        self.delayDisplay("Installer catalogue")
        self.assertIn("mrannotator", MODELS)
        self.assertTrue(MODELS["mrannotator"]["noncommercial"])
