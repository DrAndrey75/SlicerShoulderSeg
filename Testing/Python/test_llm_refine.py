"""Optional LLM refinement against mocked provider endpoints. Synthetic masks only."""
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

from ShoulderSegLib.llm import PROVIDERS, build_system_prompt, parse_edits, provider_spec, refine_mask
from ShoulderSegLib.llm import test_connection as check_llm_connection
from ShoulderSegLib.phantom import consensus_phantom
from ShoulderSegLib.schema_convert import task05_to_master_rest
from ShoulderSegLib.settings import get_settings, save_file_config

VALID_EDITS = {
    "edits": [
        {"op": "fill_holes", "label": 4},
        {"op": "paint_everything", "label": 1},
        {"op": "flag_for_review", "reason": "check the glenoid boundary"},
    ],
    "notes": "mock",
}


class _State:
    def __init__(self):
        self.requests = []
        self.reply = VALID_EDITS
        self.replies = None


STATE = _State()


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, _fmt, *_args):
        return

    def _send(self, payload):
        body = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        STATE.requests.append({"method": "GET", "path": self.path, "headers": dict(self.headers), "payload": None})
        if self.path.endswith("/models"):
            self._send({"data": [{"id": "mock-model"}]})
            return
        self.send_response(404)
        self.end_headers()

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        STATE.requests.append({"method": "POST", "path": self.path, "headers": dict(self.headers), "payload": payload})
        if STATE.replies:
            content = STATE.replies.pop(0)
        else:
            content = STATE.reply
        text = content if isinstance(content, str) else json.dumps(content)
        if self.path.endswith("/messages"):
            self._send({"content": [{"type": "text", "text": text}]})
            return
        self._send({"choices": [{"message": {"content": text}}]})


def _serve():
    server = HTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


def _settings(base, provider, model="mock-model", key="test-key"):
    return {
        "llm_enabled": True,
        "llm_api_key": key,
        "llm_provider": provider,
        "llm_base_url": base,
        "llm_model": model,
        "llm_max_chars": 8000,
        "llm_send_slices": False,
        "llm_slice_consent": False,
    }


def _mask(tmp_path):
    image, labels = consensus_phantom()
    master = task05_to_master_rest(np.asarray(labels.dataobj))
    src = tmp_path / "consensus.nii.gz"
    nib.save(nib.Nifti1Image(master, image.affine), str(src))
    return src


def test_prompt_uses_protocol_schema_and_respects_limit():
    prompt = build_system_prompt(5000)
    assert "remove_component" in prompt
    assert "SKILL.md" in prompt
    assert '"edits"' in prompt
    assert "fill_holes" in prompt
    assert "to_label" in prompt
    assert len(prompt) <= 5000


def test_unknown_operation_is_rejected():
    accepted, rejected = parse_edits({"edits": [{"op": "remove_component", "label": 4}, {"op": "invent_voxels"}]})
    assert accepted[0]["op"] == "remove_component"
    assert rejected


def test_parse_normalises_aliases_and_names_missing_fields():
    accepted, rejected = parse_edits({"edits": [{"op": "fill_holes", "componentLabel": 4}]})
    assert accepted[0]["label"] == 4
    accepted, rejected = parse_edits(
        {"edits": [{"op": "relabel_component", "label_id": "supraspinatus", "new_label": "infraspinatus"}]}
    )
    assert accepted[0]["label"] == "supraspinatus"
    assert accepted[0]["to_label"] == "infraspinatus"
    _accepted, rejected = parse_edits({"edits": [{"op": "remove_component"}]})
    assert rejected[0]["reason"] == "missing field label"
    _accepted, rejected = parse_edits({"edits": [{"op": "relabel_component", "label": 4}]})
    assert rejected[0]["reason"] == "missing field to_label"


def test_all_rejected_edits_set_no_valid_edits(tmp_path):
    STATE.requests = []
    STATE.reply = {"edits": [{"op": "remove_component"}, {"op": "paint_everything", "label": 1}]}
    STATE.replies = None
    server = _serve()
    try:
        base = f"http://127.0.0.1:{server.server_address[1]}/v1"
        src = _mask(tmp_path)
        dest = tmp_path / "rejected.nii.gz"
        report = refine_mask(src, dest, dry_run=True, settings=_settings(base, "openai"))
        assert report["accepted"] == []
        assert report["no_valid_edits"] is True
        reasons = [item["reason"] for item in report["rejected_before_apply"]]
        assert "missing field label" in reasons
        text = Path(report["report"]).read_text(encoding="utf-8")
        assert "no valid edits" in text
        assert "int() argument" not in text
    finally:
        server.shutdown()
        STATE.reply = VALID_EDITS


def test_parse_accepts_common_variants():
    accepted, _rejected = parse_edits([{"op": "fill_holes", "label": 4}])
    assert accepted[0]["op"] == "fill_holes"
    accepted, _rejected = parse_edits({"actions": [{"op": "flag_for_review", "reason": "check"}]})
    assert accepted[0]["op"] == "flag_for_review"
    accepted, _rejected = parse_edits({"changes": [{"op": "fill_holes", "label": 4}]})
    assert accepted[0]["op"] == "fill_holes"


def test_mocked_refine_writes_new_mask_and_report(tmp_path, monkeypatch):
    STATE.requests = []
    STATE.reply = VALID_EDITS
    STATE.replies = None
    server = _serve()
    try:
        base = f"http://127.0.0.1:{server.server_address[1]}/v1"
        monkeypatch.setenv("SHOULDERSEG_HOME", str(tmp_path / "home"))
        monkeypatch.setenv("SHOULDERSEG_CONFIG", str(tmp_path / "missing.json"))
        settings = _settings(base, "custom", key="")
        settings["llm_api_key"] = ""
        info = check_llm_connection(settings)
        assert info["ok"] is True
        assert "mock-model" in info["models"]

        src = _mask(tmp_path)
        dest = tmp_path / "refined.nii.gz"
        report = refine_mask(src, dest, dry_run=False, settings=settings)
        assert dest.is_file()
        saved = nib.load(str(dest))
        assert "ai_prelabel" in str(saved.header["descrip"])
        text = Path(report["report"]).read_text(encoding="utf-8")
        assert "Expert review is required" in text
        assert "paint_everything" in text or "unknown" in text
        log_dir = dest.parent / "refined_llm"
        assert (log_dir / "prompt_system.txt").is_file()
        assert (log_dir / "response.txt").is_file()
        assert report["expert_verified"] is False
        posted = [item for item in STATE.requests if item["method"] == "POST"]
        assert posted
        assert posted[0]["payload"]["response_format"] == {"type": "json_object"}
        assert "test-key" not in text
    finally:
        server.shutdown()


def test_malformed_response_retries_then_reports_no_valid_edits(tmp_path):
    STATE.requests = []
    STATE.reply = {"notes": "looks fine"}
    STATE.replies = [{"notes": "looks fine"}, {"notes": "still no list"}]
    server = _serve()
    try:
        base = f"http://127.0.0.1:{server.server_address[1]}/v1"
        src = _mask(tmp_path)
        dest = tmp_path / "preview.nii.gz"
        report = refine_mask(src, dest, dry_run=True, settings=_settings(base, "ollama", key=""))
        assert report["no_valid_edits"] is True
        assert report["accepted"] == []
        text = Path(report["report"]).read_text(encoding="utf-8")
        assert "no valid edits" in text
        assert not dest.exists()
        posts = [item for item in STATE.requests if item["method"] == "POST"]
        assert len(posts) == 2
        assert "previous reply was not valid" in posts[1]["payload"]["messages"][1]["content"]
    finally:
        server.shutdown()
        STATE.replies = None
        STATE.reply = VALID_EDITS


def test_retry_accepts_corrected_json(tmp_path):
    STATE.requests = []
    STATE.replies = ["not json", VALID_EDITS]
    server = _serve()
    try:
        base = f"http://127.0.0.1:{server.server_address[1]}/v1"
        src = _mask(tmp_path)
        dest = tmp_path / "retry.nii.gz"
        report = refine_mask(src, dest, dry_run=True, settings=_settings(base, "openai"))
        assert report["no_valid_edits"] is False
        assert report["accepted"][0]["op"] == "fill_holes"
    finally:
        server.shutdown()
        STATE.replies = None


def _assert_adapter(provider, path_suffix, header_check, payload_check):
    STATE.requests = []
    STATE.reply = VALID_EDITS
    STATE.replies = None
    server = _serve()
    try:
        root = f"http://127.0.0.1:{server.server_address[1]}"
        base = root if provider == "anthropic" else root + "/v1"
        if provider == "gemini":
            base = root + "/v1beta/openai/"
        settings = _settings(base, provider, key="" if provider == "ollama" else "secret-key")
        info = check_llm_connection(settings)
        assert info["ok"] is True
        from ShoulderSegLib.llm import chat

        text = chat("system", "user", settings)
        assert "fill_holes" in text
        posted = [item for item in STATE.requests if item["method"] == "POST"][-1]
        assert posted["path"].endswith(path_suffix)
        header_check({key.lower(): value for key, value in posted["headers"].items()})
        payload_check(posted["payload"])
        assert "secret-key" not in json.dumps(posted["payload"])
    finally:
        server.shutdown()


def test_openai_adapter():
    _assert_adapter(
        "openai",
        "/chat/completions",
        lambda headers: headers.get("authorization") == "Bearer secret-key",
        lambda payload: payload["response_format"] == {"type": "json_object"},
    )


def test_xai_adapter():
    _assert_adapter(
        "xai",
        "/chat/completions",
        lambda headers: headers.get("authorization") == "Bearer secret-key",
        lambda payload: payload["response_format"]["type"] == "json_object",
    )


def test_openrouter_adapter():
    _assert_adapter(
        "openrouter",
        "/chat/completions",
        lambda headers: headers.get("authorization") == "Bearer secret-key" and headers.get("x-title") == "SlicerShoulderSeg",
        lambda payload: payload["response_format"]["type"] == "json_object",
    )


def test_gemini_adapter():
    _assert_adapter(
        "gemini",
        "/chat/completions",
        lambda headers: headers.get("authorization") == "Bearer secret-key",
        lambda payload: payload["model"] == "mock-model" and payload["response_format"]["type"] == "json_object",
    )


def test_custom_adapter():
    _assert_adapter(
        "custom",
        "/chat/completions",
        lambda headers: headers.get("authorization") == "Bearer secret-key",
        lambda payload: payload["response_format"]["type"] == "json_object",
    )


def test_ollama_adapter():
    _assert_adapter(
        "ollama",
        "/chat/completions",
        lambda headers: "authorization" not in headers,
        lambda payload: payload.get("format") == "json" and payload["response_format"]["type"] == "json_object",
    )


def test_anthropic_adapter():
    _assert_adapter(
        "anthropic",
        "/v1/messages",
        lambda headers: headers.get("x-api-key") == "secret-key" and headers.get("anthropic-version") == "2026-10-21",
        lambda payload: payload["system"] == "system" and payload["messages"][0]["role"] == "user" and "max_tokens" in payload and "temperature" not in payload,
    )


def test_api_key_is_not_written_to_config(tmp_path, monkeypatch):
    monkeypatch.setenv("SHOULDERSEG_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("SHOULDERSEG_CONFIG", str(tmp_path / "config.json"))
    path = save_file_config({"llm_enabled": True, "llm_provider": "openai", "llm_api_key": "should-not-be-saved"})
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert "llm_api_key" not in saved
    assert "should-not-be-saved" not in path.read_text(encoding="utf-8")
    (tmp_path / "config.json").write_text(json.dumps({"llm_api_key": "legacy-key", "llm_provider": "openai"}), encoding="utf-8")
    monkeypatch.delenv("SHOULDERSEG_LLM_API_KEY", raising=False)
    settings = get_settings()
    assert settings["llm_api_key"] == ""
    assert PROVIDERS["openai"]["base_url"].startswith("https://api.openai.com/")
    spec = provider_spec(
        {
            "llm_provider": "xai",
            "llm_base_url": "https://api.openai.com/v1",
            "llm_model": "gpt-6.2-sol",
        }
    )
    assert spec["base_url"] == "https://api.x.ai/v1"
    assert spec["model"] == "grok-4.7"
