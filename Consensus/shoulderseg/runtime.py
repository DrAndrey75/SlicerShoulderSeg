"""Background consensus and protocol checks launched from Slicer."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import qt
import slicer

_HERE = Path(__file__).resolve().parent
for candidate in (_HERE.parent, _HERE.parent.parent):
    if (candidate / "ShoulderSegLib").is_dir() and str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from ShoulderSegLib.datastore import refuse_write  # noqa: E402
from ShoulderSegLib.paths import orchestrator_script  # noqa: E402
from ShoulderSegLib.rules_check import check_segmentation, format_report  # noqa: E402
from ShoulderSegLib.settings import python_for_cli  # noqa: E402


def _work_root() -> Path:
    path = Path(slicer.app.temporaryPath) / "SlicerShoulderSeg"
    refuse_write(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def run_consensus_on_volumes(volumes, cross_series: bool) -> None:
    volumes = [node for node in volumes if node is not None]
    if not volumes:
        slicer.util.warningDisplay("No scalar volume is available for consensus")
        return
    work = _work_root() / "run"
    if work.exists():
        import shutil

        shutil.rmtree(work)
    inputs = work / "input"
    outputs = work / "output"
    refuse_write(inputs)
    refuse_write(outputs)
    inputs.mkdir(parents=True)
    outputs.mkdir(parents=True)
    manifest = ["case,study,side"]
    for node in volumes:
        case = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in node.GetName()) or "series"
        dest = inputs / f"{case}.nii.gz"
        if not slicer.util.saveNode(node, str(dest)):
            slicer.util.errorDisplay(f"Could not save {node.GetName()}")
            return
        manifest.append(f"{case},loaded_study,unknown")
    (inputs / "manifest.csv").write_text("\n".join(manifest) + "\n", encoding="utf-8")
    cross = work / "cross"
    args = [
        str(orchestrator_script()),
        "--input",
        str(inputs),
        "--output",
        str(outputs),
        "--gpu",
        "-1",
    ]
    if cross_series:
        args.extend(["--cross-series", "--cross-output", str(cross), "--manifest", str(inputs / "manifest.csv")])
    _run_cli(args, outputs, cross if cross_series else None)


def run_consensus_on_path(path: Path) -> None:
    path = Path(path)
    work = _work_root() / "file_run"
    outputs = work / "output"
    refuse_write(outputs)
    outputs.mkdir(parents=True, exist_ok=True)
    args = [
        str(orchestrator_script()),
        "--input",
        str(path),
        "--output",
        str(outputs),
        "--gpu",
        "-1",
    ]
    _run_cli(args, outputs, None)


def _run_cli(args, outputs: Path, cross: Path | None) -> None:
    dialog = qt.QProgressDialog("ShoulderSeg consensus is running. Outputs are AI pre-labels.", "Cancel", 0, 0, slicer.util.mainWindow())
    dialog.setWindowTitle("ShoulderSeg")
    dialog.setMinimumDuration(0)
    process = qt.QProcess()
    process.setProcessChannelMode(qt.QProcess.MergedChannels)
    python = python_for_cli()
    log = []

    def on_output():
        data = process.readAllStandardOutput().data()
        text = data.decode("utf-8", "replace") if isinstance(data, (bytes, bytearray)) else str(data)
        log.append(text)
        dialog.setLabelText(text.strip().splitlines()[-1] if text.strip() else dialog.labelText)

    def on_cancel():
        process.kill()

    def on_finished(code, _status):
        dialog.reset()
        if code != 0:
            slicer.util.errorDisplay("Consensus failed. See the application log.\n" + "".join(log)[-1500:])
            return
        _load_outputs(outputs, cross)
        slicer.util.infoDisplay("Consensus finished. Loaded masks are AI pre-labels and need expert review.")

    process.connect("readyReadStandardOutput()", on_output)
    process.connect("finished(int,QProcess::ExitStatus)", on_finished)
    dialog.connect("canceled()", on_cancel)
    dialog.show()
    process.start(python, args)


def _load_outputs(outputs: Path, cross: Path | None) -> None:
    from Consensus import ConsensusLogic

    logic = ConsensusLogic()
    roots = []
    if cross is not None and cross.is_dir():
        roots.extend(sorted(path for path in cross.glob("*/*") if (path / "harmonised.nii.gz").is_file()))
    if not roots:
        roots.extend(sorted(path for path in outputs.iterdir() if (path / "consensus.nii.gz").is_file()))
    for case_dir in roots:
        label = case_dir / ("harmonised.nii.gz" if (case_dir / "harmonised.nii.gz").is_file() else "consensus.nii.gz")
        source = case_dir / "consensus_input_copy.nii.gz"
        if not source.is_file():
            prov = case_dir / "provenance.json"
            if prov.is_file():
                source = Path(json.loads(prov.read_text(encoding="utf-8")).get("source_image") or "")
        if not source.is_file():
            continue
        volume = slicer.util.loadVolume(str(source), {"name": case_dir.name, "show": False})
        segmentation = slicer.util.loadSegmentation(str(label))
        segmentation.SetName(case_dir.name + " AI pre-label (not reviewed)")
        segmentation.SetReferenceImageGeometryParameterFromVolumeNode(volume)


_DROP_FILTER = None


class _FileDropFilter(qt.QObject):
    def eventFilter(self, _obj, event):
        if event.type() != qt.QEvent.Drop:
            return False
        mime = event.mimeData()
        if mime is None or not mime.hasUrls():
            return False
        paths = [url.toLocalFile() for url in mime.urls() if url.isLocalFile()]
        chosen = [path for path in paths if path.lower().endswith((".zip", ".nii", ".nii.gz"))]
        if len(chosen) != 1:
            return False
        if not slicer.util.confirmYesNoDisplay(
            "Run ShoulderSeg consensus on this file? The result will be an AI pre-label."
        ):
            return False
        run_consensus_on_path(Path(chosen[0]))
        event.acceptProposedAction()
        return True


def install_file_drop() -> None:
    global _DROP_FILTER
    window = slicer.util.mainWindow()
    if window is None or _DROP_FILTER is not None:
        return
    window.setAcceptDrops(True)
    _DROP_FILTER = _FileDropFilter()
    window.installEventFilter(_DROP_FILTER)


def check_segmentation_node(node) -> None:
    if node is None:
        slicer.util.warningDisplay("Select a segmentation")
        return
    work = _work_root() / "protocol"
    refuse_write(work)
    work.mkdir(parents=True, exist_ok=True)
    label_path = work / "segmentation.nii.gz"
    # Export the segmentation through a labelmap so the checker sees the stored labels.
    labelmap = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLLabelMapVolumeNode")
    slicer.modules.segmentations.logic().ExportAllSegmentsToLabelmapNode(node, labelmap)
    slicer.util.saveNode(labelmap, str(label_path))
    slicer.mrmlScene.RemoveNode(labelmap)
    report = check_segmentation(label_path)
    slicer.util.infoDisplay(format_report(report))
