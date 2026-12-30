"""Consensus — batch shoulder MRI pre-labelling inside 3D Slicer.

The widget launches orchestrator/shoulder_consensus.py in a separate process.
Outputs are AI pre-labels and require expert review.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import ctk
import qt
import slicer
import vtk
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


_LIB = _bootstrap()

from ShoulderSegLib.models import MODELS  # noqa: E402
from ShoulderSegLib.paths import orchestrator_script, schema_dir  # noqa: E402
from ShoulderSegLib.remote import remote_info, submit_series  # noqa: E402
from ShoulderSegLib.schemas import RU_NAMES  # noqa: E402
from ShoulderSegLib.settings import get_settings, python_for_cli  # noqa: E402

SETTINGS = "SlicerShoulderSeg/Consensus/"

MODEL_UI = [
    ("mrannotator", "MRAnnotator — bones (humerus, scapula, clavicle)", True),
    ("totalseg_bones", "TotalSegmentator total_mr — bone vote", True),
    ("totalseg_muscles", "TotalSegmentator 857 — cuff and shoulder girdle", True),
    ("armslab", "ARM Lab — 12 arm muscles", True),
    ("musclemap", "MuscleMap v1.4 — axial series only", True),
    ("segmentanybone", "SegmentAnyBone — binary bone check (does not vote)", False),
]


class Consensus(ScriptedLoadableModule):
    def __init__(self, parent):
        super().__init__(parent)
        parent.title = "Shoulder Consensus"
        parent.categories = ["Segmentation"]
        parent.dependencies = []
        parent.contributors = ["Andrey Zhilyakov"]
        parent.helpText = (
            "Runs MRAnnotator, TotalSegmentator total_mr and task 857, ARM Lab, and MuscleMap, "
            "then votes on whole bones and writes the 20-label shoulder_master_v1 schema. "
            "Fragments 16-20 are carved only when a cutoff is resolved. MuscleMap runs only on axial series. "
            "MRAnnotator input is reoriented to LAS and the result is mapped back to the original grid. "
            "The result is an AI pre-label and must be reviewed by an expert. "
            "Remote mode sends the series to a MONAI Label companion server for computers with a small GPU."
        )
        parent.acknowledgementText = (
            "Voting rules follow task05_build_consensus_v2. Model authors: MRAnnotator, "
            "TotalSegmentator (Wasserthal et al.), TheARMSLab, MuscleMap consortium, SegmentAnyBone (Mazurowski Lab)."
        )
        slicer.app.connect("startupCompleted()", self.registerContextMenu)
        qt.QTimer.singleShot(0, self.registerContextMenu)

    def registerContextMenu(self):
        try:
            from shoulderseg.ShoulderSegSubjectHierarchyPlugin import register_plugin

            register_plugin()
        except Exception as exc:
            print(f"ShoulderSeg context menu was not registered: {exc}")
        try:
            from shoulderseg.runtime import install_file_drop

            install_file_drop()
        except Exception as exc:
            print(f"ShoulderSeg file drop was not registered: {exc}")


class ConsensusWidget(ScriptedLoadableModuleWidget):
    def setup(self):
        super().setup()
        self.proc = None
        self.total = 0
        self._buf = ""
        settings = qt.QSettings()

        warn = qt.QLabel(
            "<b>AI pre-label.</b> Every mask must be reviewed and corrected by an expert. "
            "This module does not write into a MONAI Label datastore."
        )
        warn.setWordWrap(True)
        self.layout.addWidget(warn)

        box = ctk.ctkCollapsibleButton()
        box.text = "Folders"
        self.layout.addWidget(box)
        form = qt.QFormLayout(box)
        self.inDir = ctk.ctkDirectoryButton()
        self.inDir.directory = settings.value(SETTINGS + "input", str(Path.home()))
        form.addRow("Input NIfTI / DICOM:", self.inDir)
        self.outDir = ctk.ctkDirectoryButton()
        self.outDir.directory = settings.value(SETTINGS + "output", str(Path.home() / "shoulder_consensus_runs"))
        form.addRow("Output:", self.outDir)
        self.crossCheck = qt.QCheckBox("Cross-series harmonisation (optional, after per-series consensus)")
        self.crossCheck.checked = settings.value(SETTINGS + "cross", "false") in (True, "true", "1")
        form.addRow(self.crossCheck)
        self.crossDir = ctk.ctkDirectoryButton()
        self.crossDir.directory = settings.value(SETTINGS + "cross_output", str(Path.home() / "shoulder_consensus_cross"))
        form.addRow("Cross-series output:", self.crossDir)
        self.manifestPath = ctk.ctkPathLineEdit()
        self.manifestPath.filters = ctk.ctkPathLineEdit.Files
        self.manifestPath.setToolTip("CSV or JSON manifest with case, study, and side. Required to group NIfTI series.")
        form.addRow("Study manifest:", self.manifestPath)
        self.frameCheck = qt.QCheckBox("Confirm differing DICOM frames of reference")
        self.frameCheck.checked = False
        form.addRow(self.frameCheck)
        self.archiveBtn = qt.QPushButton("Run on file/archive...")
        form.addRow(self.archiveBtn)

        model_box = ctk.ctkCollapsibleButton()
        model_box.text = "Models"
        self.layout.addWidget(model_box)
        model_layout = qt.QVBoxLayout(model_box)
        self.modelChecks = {}
        saved = settings.value(SETTINGS + "models", "")
        saved = saved.split(",") if saved else None
        for key, title, default in MODEL_UI:
            check = qt.QCheckBox(title)
            check.checked = (key in saved) if saved else default
            model_layout.addWidget(check)
            self.modelChecks[key] = check
        row = qt.QHBoxLayout()
        model_layout.addLayout(row)
        self.resumeCheck = qt.QCheckBox("Resume (skip finished series)")
        self.resumeCheck.checked = True
        row.addWidget(self.resumeCheck)
        row.addWidget(qt.QLabel("Unagreed:"))
        self.unagreedCombo = qt.QComboBox()
        self.unagreedCombo.addItem("flag — keep one-vote voxels (consensus v2)", "flag")
        self.unagreedCombo.addItem("none — drop one-vote voxels", "none")
        self.unagreedCombo.currentIndex = 0
        row.addWidget(self.unagreedCombo)
        row.addWidget(qt.QLabel("GPU:"))
        self.gpuSpin = qt.QSpinBox()
        self.gpuSpin.minimum = -1
        self.gpuSpin.maximum = 7
        self.gpuSpin.value = 0
        row.addWidget(self.gpuSpin)
        self.remoteCheck = qt.QCheckBox("Remote mode (send work to the MONAI Label server)")
        self.remoteCheck.checked = False
        model_layout.addWidget(self.remoteCheck)
        model_layout.addWidget(qt.QLabel("Use remote mode when this computer has about 6 GB of GPU memory. Full local consensus needs about 12 GB."))

        run_box = ctk.ctkCollapsibleButton()
        run_box.text = "Run"
        self.layout.addWidget(run_box)
        run_layout = qt.QVBoxLayout(run_box)
        buttons = qt.QHBoxLayout()
        run_layout.addLayout(buttons)
        self.checkBtn = qt.QPushButton("Check (no inference)")
        self.startBtn = qt.QPushButton("Start")
        self.stopBtn = qt.QPushButton("Stop")
        self.stopBtn.enabled = False
        buttons.addWidget(self.checkBtn)
        buttons.addWidget(self.startBtn)
        buttons.addWidget(self.stopBtn)
        self.progress = qt.QProgressBar()
        self.progress.setFormat("%v / %m series")
        self.progress.setMaximum(1)
        run_layout.addWidget(self.progress)
        self.status = qt.QLabel("Ready")
        run_layout.addWidget(self.status)
        self.logView = qt.QPlainTextEdit()
        self.logView.readOnly = True
        self.logView.setMaximumBlockCount(20000)
        self.logView.setMinimumHeight(200)
        run_layout.addWidget(self.logView)

        result_box = ctk.ctkCollapsibleButton()
        result_box.text = "Result"
        self.layout.addWidget(result_box)
        result_layout = qt.QHBoxLayout(result_box)
        self.caseCombo = qt.QComboBox()
        result_layout.addWidget(self.caseCombo, 1)
        self.refreshBtn = qt.QPushButton("Refresh")
        self.loadBtn = qt.QPushButton("Load result")
        result_layout.addWidget(self.refreshBtn)
        result_layout.addWidget(self.loadBtn)
        self.layout.addStretch(1)

        self.checkBtn.connect("clicked()", lambda: self.start(dry=True))
        self.startBtn.connect("clicked()", lambda: self.start(dry=False))
        self.archiveBtn.connect("clicked()", self.runArchive)
        self.stopBtn.connect("clicked()", self.stop)
        self.refreshBtn.connect("clicked()", self.refreshCases)
        self.loadBtn.connect("clicked()", self.loadSelected)
        self.outDir.connect("directoryChanged(QString)", lambda _d: self.refreshCases())
        self.refreshCases()

    def cleanup(self):
        if self.proc and self.proc.state() != qt.QProcess.NotRunning:
            self.stop()

    def log(self, text):
        self.logView.appendPlainText(text)

    def selectedModels(self):
        return [key for key, check in self.modelChecks.items() if check.checked]

    def runArchive(self):
        path = qt.QFileDialog.getOpenFileName(
            slicer.util.mainWindow(),
            "Run consensus on a NIfTI file or a zip archive",
            str(Path.home()),
            "Series (*.nii *.nii.gz *.zip)",
        )
        if not path:
            return
        from shoulderseg.runtime import run_consensus_on_path

        run_consensus_on_path(Path(path))

    def start(self, dry=False):
        if self.proc and self.proc.state() != qt.QProcess.NotRunning:
            self.log("A run is already in progress")
            return
        if self.remoteCheck.checked and not dry:
            self.runRemote()
            return
        models = self.selectedModels()
        if not models:
            slicer.util.warningDisplay("Select at least one model")
            return
        inp, out = self.inDir.directory, self.outDir.directory
        if not Path(inp).is_dir():
            slicer.util.warningDisplay("Input folder does not exist")
            return
        cli = orchestrator_script()
        python = python_for_cli()
        if not cli.exists():
            slicer.util.errorDisplay(f"Orchestrator not found:\n{cli}")
            return
        settings = qt.QSettings()
        settings.setValue(SETTINGS + "input", inp)
        settings.setValue(SETTINGS + "output", out)
        settings.setValue(SETTINGS + "cross", "true" if self.crossCheck.checked else "false")
        settings.setValue(SETTINGS + "cross_output", self.crossDir.directory)
        settings.setValue(SETTINGS + "models", ",".join(models))
        unagreed = self.unagreedCombo.currentData or "flag"
        args = [
            str(cli),
            "--input",
            inp,
            "--output",
            out,
            "--models",
            ",".join(models),
            "--gpu",
            str(self.gpuSpin.value),
            "--unagreed",
            str(unagreed),
        ]
        self.log(f"Voting mode: unagreed={unagreed}")
        if self.resumeCheck.checked:
            args.append("--resume")
        if self.crossCheck.checked and not dry:
            args.extend(["--cross-series", "--cross-output", self.crossDir.directory])
            manifest = self.manifestPath.currentPath
            if manifest:
                args.extend(["--manifest", manifest])
            if self.frameCheck.checked:
                args.append("--confirm-frame-of-reference")
        if dry:
            args.append("--dry-run")
        self.proc = qt.QProcess()
        self.proc.setProcessChannelMode(qt.QProcess.MergedChannels)
        env = qt.QProcessEnvironment()
        system = qt.QProcessEnvironment.systemEnvironment()
        for key in ("HOME", "USER", "LOGNAME", "LANG", "LC_ALL", "DISPLAY", "TMPDIR", "XDG_RUNTIME_DIR", "PATH"):
            if system.contains(key):
                env.insert(key, system.value(key))
        env.insert("PYTHONUNBUFFERED", "1")
        env.insert("SHOULDERSEG_ROOT", str(_LIB))
        cfg = get_settings()
        if cfg.get("weights_dir"):
            env.insert("SHOULDERSEG_WEIGHTS", str(cfg["weights_dir"]))
        if cfg.get("python_executable"):
            env.insert("SHOULDERSEG_PYTHON", str(cfg["python_executable"]))
        self.proc.setProcessEnvironment(env)
        self.proc.setWorkingDirectory(str(cli.parent))
        self.proc.connect("readyReadStandardOutput()", self.onOutput)
        self.proc.connect("finished(int,QProcess::ExitStatus)", self.onFinished)
        self._buf = ""
        self.progress.setValue(0)
        self.logView.clear()
        self.log("$ " + " ".join([python] + args))
        self.proc.start(python, args)
        if not self.proc.waitForStarted(5000):
            self.log("Could not start the process")
            self.proc = None
            return
        self.startBtn.enabled = False
        self.checkBtn.enabled = False
        self.stopBtn.enabled = True
        self.status.text = "Checking…" if dry else "Running…"

    def runRemote(self):
        from ShoulderSegLib.discover import discover

        info = remote_info()
        self.log("Remote server: " + json.dumps(info, ensure_ascii=False)[:500])
        cases = discover(Path(self.inDir.directory))
        self.progress.setMaximum(max(len(cases), 1))
        out = Path(self.outDir.directory)
        for i, case in enumerate(cases, 1):
            if case["kind"] != "nifti":
                self.log(f"{case['case']}: remote mode currently uploads NIfTI; convert DICOM first or run locally")
                continue
            dest = out / case["case"] / "consensus.nii.gz"
            if self.resumeCheck.checked and dest.exists():
                self.log(f"skip {case['case']}")
            else:
                result = submit_series(Path(case["path"]), dest)
                self.log(f"{case['case']}: {result.get('status')} {result.get('error', '')}")
            self.progress.setValue(i)
        self.refreshCases()
        self.status.text = "Remote run finished"

    def stop(self):
        if not self.proc or self.proc.state() == qt.QProcess.NotRunning:
            return
        self.log("Stop: interrupting the current model. Finished series are kept.")
        self.status.text = "Stopping…"
        self.proc.terminate()
        proc = self.proc
        qt.QTimer.singleShot(30000, lambda: proc.kill() if proc.state() != qt.QProcess.NotRunning else None)

    def onOutput(self):
        if not self.proc:
            return
        data = self.proc.readAllStandardOutput().data()
        self._buf += data.decode("utf-8", "replace") if isinstance(data, (bytes, bytearray)) else str(data)
        lines = self._buf.split("\n")
        self._buf = lines.pop()
        for line in lines:
            self.handleLine(line.rstrip("\r"))

    def handleLine(self, line):
        match = re.match(r"^(PROGRESS|CASE_DONE) (\d+)/(\d+) ?(.*)$", line)
        if match:
            done, total = int(match.group(2)), int(match.group(3))
            self.progress.setMaximum(max(total, 1))
            self.progress.setValue(done)
            if match.group(1) == "PROGRESS" and match.group(4) and done < total:
                self.status.text = f"Series {done + 1} of {total}: {match.group(4)}"
            else:
                self.refreshCases()
            return
        match = re.match(r"^Series found: (\d+)", line)
        if match:
            self.progress.setMaximum(max(int(match.group(1)), 1))
        self.log(line)

    def onFinished(self, code, status):
        if self._buf:
            self.handleLine(self._buf)
            self._buf = ""
        self.startBtn.enabled = True
        self.checkBtn.enabled = True
        self.stopBtn.enabled = False
        text = {0: "Done", 1: "Done, with errors (see log)", 130: "Stopped"}.get(code, f"Finished with code {code}")
        if code not in (0, 1, 130) and status == qt.QProcess.CrashExit:
            text = "Process stopped"
        self.status.text = text
        self.log(f"=== {text} ===")
        self.proc = None
        self.refreshCases()

    def refreshCases(self):
        current = self.caseCombo.currentText
        self.caseCombo.clear()
        out = Path(self.outDir.directory)
        if out.is_dir():
            for folder in sorted(out.iterdir()):
                if (folder / "consensus.nii.gz").exists():
                    self.caseCombo.addItem(folder.name)
        index = self.caseCombo.findText(current)
        if index >= 0:
            self.caseCombo.setCurrentIndex(index)

    def loadSelected(self):
        case = self.caseCombo.currentText
        if not case:
            slicer.util.warningDisplay("No finished result in the output folder")
            return
        try:
            ConsensusLogic().loadCase(Path(self.outDir.directory) / case)
        except Exception as exc:
            slicer.util.errorDisplay(f"Could not load {case}:\n{exc}")


class ConsensusLogic(ScriptedLoadableModuleLogic):
    def loadCase(self, case_dir: Path, show=True):
        case_dir = Path(case_dir)
        prov = json.loads((case_dir / "provenance.json").read_text(encoding="utf-8"))
        src = Path(prov.get("source_image") or case_dir / "source.nii.gz")
        if not src.exists():
            raise RuntimeError(f"source image missing: {src}")
        case = case_dir.name
        volume = slicer.util.loadVolume(str(src), {"name": case, "show": show})
        schema_id = ((prov.get("schema") or {}).get("id")) or "shoulder_master_v1"
        schema_path = schema_dir() / f"{schema_id}.json"
        if not schema_path.is_file():
            schema_path = schema_dir() / "shoulder_master_v1.json"
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        labels = {k: int(v) for k, v in schema["labels"].items() if k != "background"}
        colors = schema.get("colors", {})
        label_node = slicer.util.loadLabelVolume(str(case_dir / "consensus.nii.gz"), {"name": case + "_consensus_label", "show": False})
        segmentation = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentationNode", case + "_consensus (AI, not reviewed)")
        segmentation.CreateDefaultDisplayNodes()
        segmentation.SetReferenceImageGeometryParameterFromVolumeNode(volume)
        array = slicer.util.arrayFromVolume(label_node)
        segmentation_obj = segmentation.GetSegmentation()
        for name, value in sorted(labels.items(), key=lambda item: item[1]):
            segmentation_obj.AddEmptySegment(name, name)
            segment = segmentation_obj.GetSegment(name)
            rgb = colors.get(name, [128, 128, 128])
            segment.SetColor(rgb[0] / 255.0, rgb[1] / 255.0, rgb[2] / 255.0)
            segment.SetTag("TerminologyLabelValue", str(value))
            segment.SetTag("RussianName", RU_NAMES.get(name, name))
            if (array == value).any():
                tmp = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLLabelMapVolumeNode")
                tmp.CopyOrientation(label_node)
                slicer.util.updateVolumeFromArray(tmp, (array == value).astype("uint8"))
                ids = vtk.vtkStringArray()
                ids.InsertNextValue(name)
                slicer.modules.segmentations.logic().ImportLabelmapToSegmentationNode(tmp, segmentation, ids)
                slicer.mrmlScene.RemoveNode(tmp)
        slicer.mrmlScene.RemoveNode(label_node)
        if show:
            slicer.util.setSliceViewerLayers(background=volume, fit=True)
        return volume, segmentation


class ConsensusTest(ScriptedLoadableModuleTest):
    def runTest(self):
        self.delayDisplay("Consensus module import check")
        self.assertTrue(orchestrator_script().exists())
        self.assertTrue((schema_dir() / "shoulder_master_v1.json").exists())
        self.assertTrue((schema_dir() / "shoulder_task05_consensus_15.json").exists())
        self.assertIn("mrannotator", MODELS)
