"""Settings, licence gate, remote stub, and vote-only CLI. No patient data."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import nibabel as nib
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ShoulderSegLib.installer import install_model, record_acceptance
from ShoulderSegLib.llm import status as llm_status
from ShoulderSegLib.phantom import consensus_phantom
from ShoulderSegLib.remote import remote_info, submit_series
from ShoulderSegLib.schemas import consensus_label_map
from ShoulderSegLib.settings import get_settings


def test_settings_env_overrides_file(tmp_path, monkeypatch):
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps({"gpu": 1, "monai_url": "http://example.invalid:8000"}), encoding="utf-8")
    monkeypatch.setenv("SHOULDERSEG_CONFIG", str(cfg))
    monkeypatch.setenv("SHOULDERSEG_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("SHOULDERSEG_GPU", "3")
    settings = get_settings()
    assert settings["gpu"] == 3
    assert settings["monai_url"] == "http://example.invalid:8000"
    assert settings["llm_enabled"] is False


def test_llm_off_by_default(monkeypatch, tmp_path):
    monkeypatch.setenv("SHOULDERSEG_HOME", str(tmp_path))
    monkeypatch.setenv("SHOULDERSEG_CONFIG", str(tmp_path / "missing.json"))
    monkeypatch.delenv("SHOULDERSEG_LLM_ENABLED", raising=False)
    monkeypatch.delenv("SHOULDERSEG_LLM_API_KEY", raising=False)
    info = llm_status()
    assert info["allowed"] is False
    assert info["enabled"] is False


def test_installer_requires_licence(monkeypatch, tmp_path):
    monkeypatch.setenv("SHOULDERSEG_HOME", str(tmp_path))
    monkeypatch.setenv("SHOULDERSEG_CONFIG", str(tmp_path / "config.json"))
    result = install_model("mrannotator")
    assert result["status"] == "licence_required"
    record_acceptance("mrannotator", True)
    result = install_model("mrannotator")
    assert result["status"] == "manual"
    assert "CC BY-NC" in result["note"]


def test_vote_only_cli(tmp_path):
    image, labels = consensus_phantom(orientation="LAS")
    case_in = tmp_path / "input"
    case_in.mkdir()
    nib.save(image, str(case_in / "phantom_Ax.nii.gz"))
    out = tmp_path / "output"
    # First dry discovery, then plant native raw outputs and vote.
    dry = subprocess.run(
        [sys.executable, str(ROOT / "orchestrator" / "shoulder_consensus.py"), "--input", str(case_in), "--output", str(out), "--dry-run"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "phantom_Ax" in dry.stdout
    raw = out / "phantom_Ax" / "work" / "raw"
    raw.mkdir(parents=True)
    lab = np.asarray(labels.dataobj)
    native_bones = np.zeros(lab.shape, np.uint8)
    native_bones[lab == 1] = 5
    native_bones[lab == 2] = 7
    native_bones[lab == 3] = 6
    native_tot = np.zeros(lab.shape, np.uint8)
    native_tot[lab == 1] = 30
    native_tot[lab == 2] = 32
    native_tot[lab == 3] = 34
    nib.save(nib.Nifti1Image(native_bones, labels.affine), str(raw / "mrannotator.nii.gz"))
    nib.save(nib.Nifti1Image(native_tot, labels.affine), str(raw / "totalseg_bones.nii.gz"))
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "orchestrator" / "shoulder_consensus.py"),
            "--input",
            str(case_in),
            "--output",
            str(out),
            "--models",
            "mrannotator,totalseg_bones",
            "--vote-only",
            "--gpu",
            "-1",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    consensus = nib.load(str(out / "phantom_Ax" / "consensus.nii.gz"))
    data = np.asarray(consensus.dataobj)
    assert data.shape == lab.shape
    assert np.allclose(consensus.affine, labels.affine, atol=1e-4)
    assert (data == 1).any()
    assert int(data.max()) <= 20
    assert (out / "phantom_Ax" / "consensus_task05_15.nii.gz").is_file()
    split = json.loads((out / "phantom_Ax" / "split_report.json").read_text(encoding="utf-8"))
    assert split["local_seeds_applied"] is False
    prov = json.loads((out / "phantom_Ax" / "provenance.json").read_text(encoding="utf-8"))
    assert prov["expert_verified"] is False
    assert prov["status"] == "ok"
    assert prov["schema"]["id"] == "shoulder_master_v1"
    assert prov["consensus"]["unagreed"] == "flag"
    assert "Voting: unagreed=flag" in proc.stdout
    split = json.loads((out / "phantom_Ax" / "split_report.json").read_text(encoding="utf-8"))
    assert split["side_true"] in {"left", "right", "unknown"}
    assert split["side_true"] is not None
    assert split["local_hints"]["frame"]["side_true"] == split["side_true"]
    labels_map = consensus_label_map()
    assert labels_map["bone_humerus"] == 1


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, _fmt, *_args):
        return

    def do_GET(self):
        if self.path == "/shoulderseg/info":
            body = json.dumps({"status": "ok", "schema": "shoulder_task05_consensus_15"}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(404)
        self.end_headers()

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        payload = self.rfile.read(length)
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


def test_remote_client_roundtrip(tmp_path, monkeypatch):
    server = HTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}"
        monkeypatch.setenv("SHOULDERSEG_REMOTE_URL", url)
        monkeypatch.setenv("SHOULDERSEG_HOME", str(tmp_path / "home"))
        image, _labels = consensus_phantom()
        src = tmp_path / "series.nii.gz"
        nib.save(image, str(src))
        info = remote_info()
        assert info["status"] == "ok"
        dest = tmp_path / "back.nii.gz"
        result = submit_series(src, dest)
        assert result["status"] == "ok"
        assert dest.read_bytes() == src.read_bytes()
    finally:
        server.shutdown()
