"""Browse protocol v3.1 and run automatic rule checks on a segmentation."""
from __future__ import annotations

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

from ShoulderSegLib.paths import protocol_dir  # noqa: E402
from ShoulderSegLib.rules_check import check_segmentation, format_report, write_report  # noqa: E402

DOCS = [
    ("SKILL.md", "Skill"),
    ("system_prompt.md", "System prompt"),
    ("ontology_and_rules.yaml", "Ontology and rules"),
    ("anatomy_atlas.md", "Anatomy atlas"),
    ("validation_protocol.md", "Validation protocol"),
    ("clinical_context_soft_tissue.md", "Soft-tissue context"),
    ("REFERENCES.md", "References"),
    ("diagrams.md", "Diagrams"),
    ("morphometry_automation_guide_ru.md", "Morphometry guide"),
    ("README.md", "Protocol map"),
]


class ShoulderProtocol(ScriptedLoadableModule):
    def __init__(self, parent):
        super().__init__(parent)
        parent.title = "Shoulder Protocol"
        parent.categories = ["Segmentation.Shoulder MRI"]
        parent.dependencies = []
        parent.contributors = ["Andrey Zhilyakov and project colleagues"]
        parent.helpText = (
            "Browse protocol v3.1 and run automatic geometry and label checks. "
            "The report lists violated rules. It does not replace expert review. "
            "Published figures are not included; see References for citations and links."
        )
        parent.acknowledgementText = "Protocol v3.1 text by the shoulder MRI project. Literature is cited, not reproduced."


class ShoulderProtocolWidget(ScriptedLoadableModuleWidget):
    def setup(self):
        super().setup()
        self.layout.addWidget(qt.QLabel("<b>Protocol v3.1.</b> Research labelling rules. Expert review is required."))
        self.docCombo = qt.QComboBox()
        for filename, title in DOCS:
            self.docCombo.addItem(title, filename)
        self.layout.addWidget(self.docCombo)
        self.viewer = qt.QPlainTextEdit()
        self.viewer.readOnly = True
        self.viewer.setMinimumHeight(220)
        self.layout.addWidget(self.viewer)
        self.docCombo.connect("currentIndexChanged(int)", lambda _i: self.showDoc())

        form = qt.QFormLayout()
        self.layout.addLayout(form)
        self.labelPath = ctk.ctkPathLineEdit()
        self.labelPath.filters = ctk.ctkPathLineEdit.Files
        self.labelPath.nameFilters = ["*.nii.gz", "*.nii", "*.nrrd"]
        form.addRow("Segmentation:", self.labelPath)
        self.imagePath = ctk.ctkPathLineEdit()
        self.imagePath.filters = ctk.ctkPathLineEdit.Files
        form.addRow("Image (optional):", self.imagePath)
        self.runBtn = qt.QPushButton("Run rule checks")
        self.layout.addWidget(self.runBtn)
        self.report = qt.QPlainTextEdit()
        self.report.readOnly = True
        self.report.setMinimumHeight(180)
        self.layout.addWidget(self.report)
        self.runBtn.connect("clicked()", self.runChecks)
        self.showDoc()
        self.layout.addStretch(1)

    def showDoc(self):
        name = self.docCombo.currentData
        if not name:
            name = DOCS[self.docCombo.currentIndex][0]
        path = protocol_dir() / str(name)
        if path.is_file():
            self.viewer.setPlainText(path.read_text(encoding="utf-8"))
        else:
            self.viewer.setPlainText(f"Missing document: {path}")

    def runChecks(self):
        label = self.labelPath.currentPath
        if not label or not Path(label).is_file():
            slicer.util.warningDisplay("Choose a segmentation file")
            return
        image = self.imagePath.currentPath or None
        try:
            report = ShoulderProtocolLogic().check(Path(label), Path(image) if image else None)
        except Exception as exc:
            slicer.util.errorDisplay(str(exc))
            return
        self.report.setPlainText(format_report(report))
        json_path = Path(str(label) + ".rules.json")
        write_report(report, json_path, Path(str(label) + ".rules.txt"))
        self.report.appendPlainText(f"\nWrote {json_path}")


class ShoulderProtocolLogic(ScriptedLoadableModuleLogic):
    def check(self, label_path: Path, image_path: Path | None = None):
        return check_segmentation(label_path, image_path)


class ShoulderProtocolTest(ScriptedLoadableModuleTest):
    def runTest(self):
        self.delayDisplay("Protocol resources")
        self.assertTrue((protocol_dir() / "ontology_and_rules.yaml").is_file())
        self.assertTrue((protocol_dir() / "REFERENCES.md").is_file())
