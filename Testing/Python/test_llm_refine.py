"""Optional LLM refinement against a mocked OpenAI-compatible server. Synthetic masks only."""
from __future__ import annotations

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import nibabel as nib
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ShoulderSegLib.llm import build_system_prompt, parse_edits, refine_mask
from ShoulderSegLib.llm import test_connection as check_llm_connection
from ShoulderSegLib.phantom import consensus_phantom
from ShoulderSegLib.schema_convert import task05_to_master_rest


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, _fmt, *_args):
        return

    def do_GET(self):
        if self.path.endswith("/models"):
            body = json.dumps({"data": [{"id": "qwen2.5:7b"}]}).encode()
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
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        user = payload["messages"][1]["content"]
        assert "pixel_data_included" in user
        assert "MRI pixels were not sent" in user or "No image pixels" in user
        content = {
            "edits": [
                {"op": "fill_holes", "label": 4},
                {"op": "paint_everything", "label": 1},
                {"op": "flag_for_review", "reason": "check the glenoid boundary"},
            ],
            "notes": "mock",
        }
        body = json.dumps({"choices": [{"message": {"content": json.dumps(content)}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def test_prompt_uses_protocol_and_respects_limit():
    prompt = build_system_prompt(5000)
    assert "remove_component" in prompt
    assert "SKILL.md" in prompt
    assert len(prompt) <= 5000


def test_unknown_operation_is_rejected():
    accepted, rejected = parse_edits({"edits": [{"op": "remove_component", "label": 4}, {"op": "invent_voxels"}]})
    assert accepted[0]["op"] == "remove_component"
    assert rejected


def test_mocked_refine_writes_new_mask_and_report(tmp_path, monkeypatch):
    server = HTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{server.server_address[1]}/v1"
        monkeypatch.setenv("SHOULDERSEG_HOME", str(tmp_path / "home"))
        monkeypatch.setenv("SHOULDERSEG_CONFIG", str(tmp_path / "missing.json"))
        settings = {
            "llm_enabled": True,
            "llm_api_key": "",
            "llm_base_url": base,
            "llm_model": "qwen2.5:7b",
            "llm_max_chars": 8000,
            "llm_send_slices": False,
            "llm_slice_consent": False,
        }
        info = check_llm_connection(settings)
        assert info["ok"] is True
        assert "qwen2.5:7b" in info["models"]

        image, labels = consensus_phantom()
        master = task05_to_master_rest(np.asarray(labels.dataobj))
        src = tmp_path / "consensus.nii.gz"
        nib.save(nib.Nifti1Image(master, image.affine), str(src))
        dest = tmp_path / "refined.nii.gz"
        report = refine_mask(src, dest, dry_run=False, settings=settings)
        assert dest.is_file()
        assert src.read_bytes() != b""
        saved = nib.load(str(dest))
        assert "ai_prelabel" in str(saved.header["descrip"])
        text = Path(report["report"]).read_text(encoding="utf-8")
        assert "Expert review is required" in text
        assert "paint_everything" in text or "unknown" in text
        log_dir = dest.parent / "refined_llm"
        assert (log_dir / "prompt_system.txt").is_file()
        assert (log_dir / "response.txt").is_file()
        assert report["expert_verified"] is False
    finally:
        server.shutdown()
