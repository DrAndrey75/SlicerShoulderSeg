#!/usr/bin/env python3
"""Companion HTTP server for remote consensus.

GET  /shoulderseg/info
POST /shoulderseg/consensus   body: NIfTI bytes

The server runs the same orchestrator as the Slicer module. It does not ship
model weights. Set SHOULDERSEG_REMOTE_EXECUTE=1 only on a machine that already
has the models and accepted licences. Without that flag the server answers
info and refuses inference, so a client can be tested without a GPU.

This process is not a full MONAI Label install. See README.md to attach the
shoulder_master_v1 schema to an official MONAI Label radiology app.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ShoulderSegLib.version import TOOL_VERSION  # noqa: E402

HOST = os.environ.get("SHOULDERSEG_REMOTE_HOST", "127.0.0.1")
PORT = int(os.environ.get("SHOULDERSEG_REMOTE_PORT", "8010"))
TOKEN = os.environ.get("SHOULDERSEG_REMOTE_TOKEN", "")


def _authorized(handler: BaseHTTPRequestHandler) -> bool:
    if not TOKEN:
        return True
    header = handler.headers.get("Authorization", "")
    return header == f"Bearer {TOKEN}"


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

    def _send(self, code: int, body: bytes, content_type: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.rstrip("/") == "/shoulderseg/info":
            payload = {
                "status": "ok",
                "tool": TOOL_VERSION,
                "schema": "shoulder_master_v1",
                "labels": 20,
                "execute": os.environ.get("SHOULDERSEG_REMOTE_EXECUTE", "") == "1",
                "expert_verified": False,
                "note": "AI pre-label service. Expert review is required.",
            }
            self._send(200, json.dumps(payload).encode(), "application/json")
            return
        self._send(404, b'{"error":"not found"}', "application/json")

    def do_POST(self):
        if self.path.rstrip("/") != "/shoulderseg/consensus":
            self._send(404, b'{"error":"not found"}', "application/json")
            return
        if not _authorized(self):
            self._send(401, b'{"error":"unauthorized"}', "application/json")
            return
        if os.environ.get("SHOULDERSEG_REMOTE_EXECUTE", "") != "1":
            msg = {
                "error": "remote inference is disabled",
                "hint": "Set SHOULDERSEG_REMOTE_EXECUTE=1 on the GPU server after models and licences are installed.",
            }
            self._send(503, json.dumps(msg).encode(), "application/json")
            return
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > 512 * 1024 * 1024:
            self._send(400, b'{"error":"invalid upload size"}', "application/json")
            return
        payload = self.rfile.read(length)
        with tempfile.TemporaryDirectory(prefix="shoulderseg_") as tmp:
            tmp_path = Path(tmp)
            incoming = tmp_path / "input"
            outgoing = tmp_path / "output"
            incoming.mkdir()
            (incoming / "series.nii.gz").write_bytes(payload)
            cmd = [
                sys.executable,
                str(ROOT / "orchestrator" / "shoulder_consensus.py"),
                "--input",
                str(incoming),
                "--output",
                str(outgoing),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            mask = outgoing / "series" / "consensus.nii.gz"
            if proc.returncode != 0 or not mask.is_file():
                err = {"error": "consensus failed", "log": (proc.stdout + proc.stderr)[-2000:]}
                self._send(500, json.dumps(err).encode(), "application/json")
                return
            self._send(200, mask.read_bytes(), "application/octet-stream")


def main() -> None:
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"{TOOL_VERSION} remote consensus on http://{HOST}:{PORT}", flush=True)
    print("AI pre-label only. Expert review is required.", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
