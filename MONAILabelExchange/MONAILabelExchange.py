"""Push and pull masks with shape, affine, and label checks. Dry-run by default."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import ctk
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

from ShoulderSegLib.exchange import pull_mask, push_mask, server_info, validate_pair  # noqa: E402
from ShoulderSegLib.settings import get_settings  # noqa: E402


class MONAILabelExchange(ScriptedLoadableModule):
    def __init__(self, parent):
        super().__init__(parent)
        parent.title = "MONAI Label Exchange"
        parent.categories = ["Segmentation.Shoulder MRI"]
        parent.dependencies = []
        parent.contributors = ["Andrey Zhilyakov and project colleagues"]
        parent.helpText = (
            "Check a mask against its image (shape, affine, labels 0..20) and push or pull it. "
            "Writes happen only after you confirm. Dry-run is the default."
        )
        parent.acknowledgementText = "Uses the MONAI Label HTTP API. MONAI Label is Apache-2.0."


class MONAILabelExchangeWidget(ScriptedLoadableModuleWidget):
    def setup(self):
        super().setup()
        form = qt.QFormLayout()
        self.layout.addLayout(form)
        settings = get_settings()
        self.server = qt.QLineEdit(settings.get("monai_url") or "http://127.0.0.1:8000")
        form.addRow("MONAI Label URL:", self.server)
        self.imagePath = ctk.ctkPathLineEdit()
        self.imagePath.filters = ctk.ctkPathLineEdit.Files
        form.addRow("Image:", self.imagePath)
        self.maskPath = ctk.ctkPathLineEdit()
        self.maskPath.filters = ctk.ctkPathLineEdit.Files
        form.addRow("Mask:", self.maskPath)
        self.datastore = ctk.ctkDirectoryButton()
        form.addRow("Local datastore:", self.datastore)
        self.caseId = qt.QLineEdit()
        form.addRow("Case id:", self.caseId)
        self.schema = qt.QComboBox()
        self.schema.addItem("Master 20 (labels 0..20)", "shoulder_master_v1")
        self.schema.addItem("Legacy consensus 15 (labels 0..15)", "shoulder_task05_consensus_15")
        self.schema.addItem("Bones v3.1 (labels 0..5)", "shoulder_bones5_v3_1")
        form.addRow("Schema:", self.schema)
        self.applyCheck = qt.QCheckBox("Write for real (otherwise dry-run)")
        self.applyCheck.checked = False
        self.layout.addWidget(self.applyCheck)
        row = qt.QHBoxLayout()
        self.layout.addLayout(row)
        self.checkBtn = qt.QPushButton("Validate")
        self.pushBtn = qt.QPushButton("Push mask")
        self.pullBtn = qt.QPushButton("Pull mask")
        self.infoBtn = qt.QPushButton("Server info")
        for button in (self.checkBtn, self.pushBtn, self.pullBtn, self.infoBtn):
            row.addWidget(button)
        self.log = qt.QPlainTextEdit()
        self.log.readOnly = True
        self.layout.addWidget(self.log)
        self.checkBtn.connect("clicked()", self.validate)
        self.pushBtn.connect("clicked()", self.push)
        self.pullBtn.connect("clicked()", self.pull)
        self.infoBtn.connect("clicked()", self.info)
        self.layout.addStretch(1)

    def _schema(self):
        return self.schema.currentData or "shoulder_master_v1"

    def validate(self):
        try:
            result = validate_pair(Path(self.imagePath.currentPath), Path(self.maskPath.currentPath), schema_id=self._schema())
        except Exception as exc:
            slicer.util.errorDisplay(str(exc))
            return
        self.log.setPlainText(json.dumps(result, indent=2))

    def push(self):
        if self.applyCheck.checked and not slicer.util.confirmYesNoDisplay("Write this mask into the datastore?"):
            return
        result = push_mask(
            Path(self.imagePath.currentPath),
            Path(self.maskPath.currentPath),
            Path(self.datastore.directory),
            self.caseId.text or Path(self.maskPath.currentPath).name.split(".")[0],
            apply=bool(self.applyCheck.checked),
            schema_id=self._schema(),
        )
        self.log.setPlainText(json.dumps(result, indent=2))

    def pull(self):
        dest = Path(self.maskPath.currentPath or "pulled_label.nii.gz")
        result = pull_mask(
            self.server.text,
            self.caseId.text,
            dest,
            token=get_settings().get("monai_token") or "",
            image_path=Path(self.imagePath.currentPath) if self.imagePath.currentPath else None,
            schema_id=self._schema(),
            apply=bool(self.applyCheck.checked),
        )
        self.log.setPlainText(json.dumps(result, indent=2))

    def info(self):
        self.log.setPlainText(json.dumps(server_info(self.server.text), indent=2)[:4000])


class MONAILabelExchangeLogic(ScriptedLoadableModuleLogic):
    def validate(self, image, mask, schema_id="shoulder_master_v1"):
        return validate_pair(Path(image), Path(mask), schema_id=schema_id)


class MONAILabelExchangeTest(ScriptedLoadableModuleTest):
    def runTest(self):
        self.delayDisplay("Exchange module loaded")
        self.assertTrue(callable(validate_pair))
