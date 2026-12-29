"""Optional LLM-assisted refinement.

Off unless the user enables it. Cloud providers are the primary option and need
the user's own API key. Local Ollama is an optional alternative and may run
without a key. The model never writes voxels. It may only return JSON edits
from a fixed whitelist, and this module applies those edits. No pixel data is
sent unless the user separately consents to downsampled mask slices.
"""
from __future__ import annotations

import json
import struct
import zlib
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

import numpy as np
from scipy import ndimage as ndi

from .annotator_guide import split_markdown_sections
from .cutoffs import cut_mask, plane_from_dict
from .geometry_io import index_to_ras, save_label
from .paths import protocol_dir
from .rules_check import check_segmentation
from .schemas import MASTER_LABELS
from .settings import get_settings, llm_allowed

ALLOWED_OPS = (
    "remove_component",
    "relabel_component",
    "fill_holes",
    "restrict_to_cutoff",
    "grow_into_label_within_mm",
    "flag_for_review",
)
LABEL_BY_NAME = {name: value for name, value in MASTER_LABELS.items()}
NAME_BY_LABEL = {value: name for name, value in MASTER_LABELS.items()}
ATLAS_SECTIONS = (
    "A. Общий цикл",
    "B. Плоскости отсечения",
    "C. Контраст",
    "1. glenoid",
    "2. acromion",
    "3. coracoid",
    "4. humeral_head_to_surgical_neck",
    "5. lateral_clavicle",
    "D. Артефакты",
)
ONTOLOGY_KEYS = ("classes:", "execution_order:", "cut_planes:", "qc", "rules")
EDIT_SCHEMA = {
    "type": "object",
    "required": ["edits"],
    "properties": {
        "edits": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["op"],
                "properties": {"op": {"type": "string", "enum": list(ALLOWED_OPS)}},
            },
        },
        "notes": {"type": "string"},
    },
}
EDIT_EXAMPLE = {
    "edits": [
        {"op": "fill_holes", "label": "supraspinatus"},
        {"op": "relabel_component", "label": "supraspinatus", "to_label": "infraspinatus", "component": 2},
    ],
    "notes": "use label and to_label",
}
PROVIDERS = {
    "openai": {
        "label": "OpenAI",
        "adapter": "openai",
        "base_url": "https://api.openai.com/v1",
        "model": "gpt-6.2-sol",
        "needs_key": True,
    },
    "xai": {
        "label": "xAI (Grok)",
        "adapter": "openai",
        "base_url": "https://api.x.ai/v1",
        "model": "grok-4.7",
        "needs_key": True,
    },
    "openrouter": {
        "label": "OpenRouter",
        "adapter": "openai",
        "base_url": "https://openrouter.ai/api/v1",
        "model": "openai/gpt-6.2-sol",
        "needs_key": True,
    },
    "anthropic": {
        "label": "Anthropic",
        "adapter": "anthropic",
        "base_url": "https://api.anthropic.com",
        "model": "claude-opus-5-6",
        "needs_key": True,
    },
    "gemini": {
        "label": "Google Gemini",
        "adapter": "openai",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "model": "gemini-helium",
        "needs_key": True,
    },
    "custom": {
        "label": "Custom OpenAI-compatible",
        "adapter": "openai",
        "base_url": "",
        "model": "",
        "needs_key": True,
    },
    "ollama": {
        "label": "Local (Ollama)",
        "adapter": "ollama",
        "base_url": "http://127.0.0.1:11434/v1",
        "model": "qwen2.5:7b",
        "needs_key": False,
    },
}
PROVIDER_ORDER = ("openai", "xai", "openrouter", "anthropic", "gemini", "custom", "ollama")


def is_local_url(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return host in {"localhost", "127.0.0.1", "::1"}


def provider_spec(settings: dict | None = None) -> dict:
    settings = settings or get_settings()
    name = str(settings.get("llm_provider") or "openai")
    if name not in PROVIDERS:
        name = "custom"
    spec = dict(PROVIDERS[name])
    spec["id"] = name
    openai_base = PROVIDERS["openai"]["base_url"].rstrip("/")
    openai_model = PROVIDERS["openai"]["model"]
    base = str(settings.get("llm_base_url") or "")
    model = str(settings.get("llm_model") or "")
    # Defaults are the OpenAI preset. Another provider keeps its own URL and
    # model unless the user entered a different value.
    if base and not (name not in {"openai", "custom"} and base.rstrip("/") == openai_base):
        spec["base_url"] = base
    if model and not (name not in {"openai", "custom"} and model == openai_model):
        spec["model"] = model
    return spec


def status() -> dict:
    settings = get_settings()
    spec = provider_spec(settings)
    base = str(spec.get("base_url") or "")
    local = spec["id"] == "ollama" or is_local_url(base)
    return {
        "enabled": bool(settings.get("llm_enabled")),
        "key_present": bool(settings.get("llm_api_key")),
        "allowed": llm_allowed(settings),
        "provider": spec["id"],
        "base_url": base,
        "model": spec.get("model"),
        "local": local,
        "warning": (
            "LLM refinement is off by default. The primary option is a cloud provider with your own API key. "
            "With a cloud provider, only the structured text summary leaves this computer, unless you turn on "
            "the separate mask-slice toggle and consent. MRI pixels are not sent. Follow your institution's data rules. "
            "Local Ollama is an optional alternative and keeps the request on this computer."
        ),
    }


def refuse_if_disabled() -> None:
    if not llm_allowed():
        raise RuntimeError(
            "LLM refinement is disabled. Enable it in Shoulder Refine. "
            "A cloud provider needs your own API key."
        )


def _read(name: str) -> str:
    path = protocol_dir() / name
    return path.read_text(encoding="utf-8") if path.is_file() else ""


def _take_sections(text: str, wanted: tuple[str, ...], budget: int) -> str:
    chosen = []
    used = 0
    for title, body in split_markdown_sections(text):
        if not any(token.lower() in title.lower() for token in wanted):
            continue
        if used + len(body) > budget:
            remain = max(0, budget - used)
            if remain > 200:
                chosen.append(body[:remain])
            break
        chosen.append(body)
        used += len(body)
    return "\n\n".join(chosen)


def _take_ontology(text: str, budget: int) -> str:
    lines = text.splitlines()
    keep = []
    active = False
    for line in lines:
        if line and not line.startswith(" ") and not line.startswith("#") and line.endswith(":"):
            active = any(line.startswith(key.rstrip(":")) or key.rstrip(":") in line for key in ONTOLOGY_KEYS)
        if active or line.startswith("protocol_version") or line.startswith("classes"):
            keep.append(line)
    blob = "\n".join(keep)
    return blob[:budget]


def build_system_prompt(max_chars: int | None = None) -> str:
    settings = get_settings()
    limit = int(max_chars or settings.get("llm_max_chars") or 24000)
    header = (
        "You assist with shoulder MRI AI pre-labels. You do not diagnose and you do not approve a mask. "
        "Reply with one JSON object only, no markdown fence. "
        "The object must match this schema: "
        + json.dumps(EDIT_SCHEMA, separators=(",", ":"))
        + ". Example: "
        + json.dumps(EDIT_EXAMPLE, separators=(",", ":"))
        + ". Allowed op values: "
        + ", ".join(ALLOWED_OPS)
        + ". Unknown operations are rejected. Do not return voxel arrays. "
        "The protocol source text may be in Russian; the JSON keys and op names stay in English.\n\n"
    )
    parts = [header]
    budget = max(1000, limit - len(header))
    skill = _read("SKILL.md")
    system = _read("system_prompt.md")
    atlas = _take_sections(_read("anatomy_atlas.md"), ATLAS_SECTIONS, budget // 3)
    ontology = _take_ontology(_read("ontology_and_rules.yaml"), budget // 4)
    for title, body in (
        ("SKILL.md", skill),
        ("system_prompt.md", system),
        ("anatomy_atlas.md selected sections", atlas),
        ("ontology_and_rules.yaml selected sections", ontology),
    ):
        if not body:
            continue
        block = f"## {title}\n{body}\n\n"
        if sum(len(part) for part in parts) + len(block) > limit:
            remain = limit - sum(len(part) for part in parts)
            if remain > 200:
                parts.append(block[:remain])
            break
        parts.append(block)
    return "".join(parts)[:limit]


LABEL_ALIASES = ("label", "componentLabel", "label_id", "labelId")
TO_LABEL_ALIASES = ("to_label", "newName", "new_label", "to")
REQUIRED_FIELDS = {
    "remove_component": ("label",),
    "relabel_component": ("label", "to_label"),
    "fill_holes": ("label",),
    "restrict_to_cutoff": ("label", "plane"),
    "grow_into_label_within_mm": ("label", "distance_mm"),
    "flag_for_review": (),
}


def _label_id(value: Any) -> int:
    if value is None or value == "":
        raise ValueError("missing field label")
    if isinstance(value, str) and value in LABEL_BY_NAME:
        return int(LABEL_BY_NAME[value])
    try:
        number = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"unknown label {value}") from exc
    if number not in NAME_BY_LABEL:
        raise ValueError(f"unknown label {value}")
    return number


def normalise_edit(item: dict) -> dict:
    """Copy common small-model field names onto the canonical edit keys."""
    edit = dict(item)
    if edit.get("label") in (None, ""):
        for key in LABEL_ALIASES:
            if edit.get(key) not in (None, ""):
                edit["label"] = edit[key]
                break
    if edit.get("to_label") in (None, ""):
        for key in TO_LABEL_ALIASES:
            if edit.get(key) not in (None, ""):
                edit["to_label"] = edit[key]
                break
    return edit


def _missing_field(edit: dict) -> str | None:
    for field in REQUIRED_FIELDS.get(edit.get("op"), ()):
        if edit.get(field) in (None, ""):
            return f"missing field {field}"
    return None


def _clear_reason(exc: Exception) -> str:
    if isinstance(exc, ValueError):
        return str(exc)
    if isinstance(exc, KeyError):
        return f"missing field {exc.args[0]}"
    if isinstance(exc, TypeError):
        return "invalid edit field"
    return "edit could not be applied"


def summarise_mask(
    labels: np.ndarray,
    affine: np.ndarray,
    *,
    side: str = "unknown",
    plane: str = "",
    sequence: str = "",
    rules: dict | None = None,
    cross_series_flags: list[str] | None = None,
) -> dict:
    spacing = np.linalg.norm(np.asarray(affine, float)[:3, :3], axis=0)
    voxel_ml = float(np.prod(spacing) / 1000.0)
    structures = []
    for label, name in NAME_BY_LABEL.items():
        if label == 0:
            continue
        mask = labels == label
        count = int(mask.sum())
        if count == 0:
            continue
        idx = np.argwhere(mask)
        ras = index_to_ras(idx, affine)
        _labelled, components = ndi.label(mask)
        structures.append(
            {
                "label": label,
                "name": name,
                "voxels": count,
                "volume_ml": round(count * voxel_ml, 3),
                "centroid_ras_mm": [round(float(v), 2) for v in ras.mean(axis=0)],
                "extent_ras_mm": {
                    "min": [round(float(v), 2) for v in ras.min(axis=0)],
                    "max": [round(float(v), 2) for v in ras.max(axis=0)],
                },
                "connected_components": int(components),
            }
        )
    return {
        "kind": "ai_prelabel",
        "expert_verified": False,
        "side": side,
        "plane": plane,
        "sequence": sequence,
        "structures": structures,
        "rules_findings": (rules or {}).get("findings", []),
        "cross_series_flags": list(cross_series_flags or []),
        "pixel_data_included": False,
    }


def _png_rgb(rgb: np.ndarray) -> bytes:
    height, width, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[row].tobytes() for row in range(height))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    return b"".join(
        [
            b"\x89PNG\r\n\x1a\n",
            chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)),
            chunk(b"IDAT", zlib.compress(raw, 9)),
            chunk(b"IEND", b""),
        ]
    )


def downsample_mask_pngs(labels: np.ndarray, dest: Path, max_side: int = 64) -> list[Path]:
    """Write a few downsampled label-colour PNGs. These are mask slices, not MRI pixels."""
    dest = Path(dest)
    from .datastore import refuse_write

    refuse_write(dest)
    dest.mkdir(parents=True, exist_ok=True)
    palette = np.zeros((21, 3), np.uint8)
    for label in range(1, 21):
        palette[label] = ((37 * label) % 255, (91 * label) % 255, (17 * label) % 255)
    written = []
    depth = labels.shape[2]
    picks = sorted({0, depth // 2, max(depth - 1, 0)})
    for index in picks:
        slice_ = labels[:, :, index]
        step = max(1, int(np.ceil(max(slice_.shape) / max_side)))
        small = slice_[::step, ::step]
        rgb = palette[np.clip(small, 0, 20)]
        path = dest / f"mask_slice_{index:03d}.png"
        path.write_bytes(_png_rgb(rgb))
        written.append(path)
    return written


def _decode_payload(payload: Any) -> Any:
    if not isinstance(payload, str):
        return payload
    text = payload.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:]
        text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start_obj = text.find("{")
        start_list = text.find("[")
        starts = [index for index in (start_obj, start_list) if index >= 0]
        if not starts:
            raise
        start = min(starts)
        end = max(text.rfind("}"), text.rfind("]"))
        if end <= start:
            raise
        return json.loads(text[start : end + 1])


def extract_edits(payload: Any) -> list | None:
    """Return the edit list, or None when the payload has no recognised list."""
    payload = _decode_payload(payload)
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for key in ("edits", "actions", "changes"):
            value = payload.get(key)
            if isinstance(value, list):
                return value
    return None


def parse_edits(payload: Any) -> tuple[list[dict], list[dict]]:
    edits = extract_edits(payload)
    if edits is None:
        raise ValueError("model response has no edits list")
    accepted = []
    rejected = []
    for item in edits:
        if not isinstance(item, dict) or item.get("op") not in ALLOWED_OPS:
            rejected.append({"edit": item, "reason": "unknown or malformed operation"})
            continue
        edit = normalise_edit(item)
        missing = _missing_field(edit)
        if missing:
            rejected.append({"edit": edit, "reason": missing})
            continue
        accepted.append(edit)
    return accepted, rejected


def _component_mask(labels: np.ndarray, label: int, component: Any) -> np.ndarray:
    mask = labels == label
    labelled, count = ndi.label(mask)
    if count == 0:
        return np.zeros(labels.shape, bool)
    sizes = [(int((labelled == index).sum()), index) for index in range(1, count + 1)]
    sizes.sort(reverse=True)
    if component in (None, "largest"):
        chosen = sizes[0][1]
    elif component == "all_but_largest":
        keep = sizes[0][1]
        return mask & (labelled != keep)
    else:
        index = int(component)
        if index < 1 or index > len(sizes):
            raise ValueError(f"component {component} is out of range")
        chosen = sizes[index - 1][1]
    return labelled == chosen


def apply_edits(labels: np.ndarray, edits: list[dict], affine: np.ndarray, spacing) -> tuple[np.ndarray, list[dict]]:
    out = np.asarray(labels).copy()
    log = []
    for edit in edits:
        op = edit["op"]
        record = {"edit": edit, "status": "applied"}
        try:
            if op == "flag_for_review":
                record["status"] = "flagged"
                record["reason"] = str(edit.get("reason") or "review requested")
            elif op == "remove_component":
                label = _label_id(edit.get("label"))
                component = edit.get("component", "all_but_largest")
                chosen = _component_mask(out, label, component)
                if edit.get("max_voxels") is not None:
                    # Keep the request bounded: only remove if the component is small.
                    if int(chosen.sum()) > int(edit["max_voxels"]):
                        raise ValueError("component is larger than max_voxels")
                out[chosen] = 0
                record["voxels"] = int(chosen.sum())
            elif op == "relabel_component":
                label = _label_id(edit.get("label"))
                target = _label_id(edit.get("to_label"))
                chosen = _component_mask(out, label, edit.get("component", 1))
                out[chosen] = target
                record["voxels"] = int(chosen.sum())
            elif op == "fill_holes":
                label = _label_id(edit.get("label"))
                filled = ndi.binary_fill_holes(out == label)
                add = filled & (out == 0)
                out[add] = label
                record["voxels"] = int(add.sum())
            elif op == "restrict_to_cutoff":
                label = _label_id(edit.get("label"))
                plane_spec = edit.get("plane") or {}
                if plane_spec.get("status") not in ("draft", "approved"):
                    raise ValueError("cutoff is unresolved; plane was not applied")
                plane = plane_from_dict(str(edit.get("plane_name") or "H"), plane_spec)
                plane.unit()
                keep = cut_mask(out == label, affine, plane)
                drop = (out == label) & ~keep
                parent = {16: 1, 17: 2, 18: 3, 19: 2, 20: 2}.get(label, 0)
                out[drop] = parent
                record["voxels"] = int(drop.sum())
            elif op == "grow_into_label_within_mm":
                label = _label_id(edit.get("label"))
                source = _label_id(edit.get("from_label", 0))
                distance = float(edit.get("distance_mm", 0))
                if distance <= 0 or distance > 5:
                    raise ValueError("distance_mm must be within (0, 5]")
                radius = max(spacing)
                iterations = max(1, int(np.ceil(distance / max(radius, 1e-3))))
                grown = ndi.binary_dilation(out == label, iterations=iterations)
                add = grown & (out == source)
                out[add] = label
                record["voxels"] = int(add.sum())
            else:
                raise ValueError("unknown operation")
        except Exception as exc:
            record["status"] = "rejected"
            record["reason"] = _clear_reason(exc)
        log.append(record)
    return out.astype(np.uint8), log


def _endpoint(base_url: str, suffix: str) -> str:
    return base_url.rstrip("/") + suffix


def _request(url: str, payload: dict | None, api_key: str, timeout: float = 60.0, headers: dict | None = None) -> dict:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request_headers = {"Content-Type": "application/json"}
    if headers:
        request_headers.update(headers)
    elif api_key:
        request_headers["Authorization"] = f"Bearer {api_key}"
    request = Request(url, data=data, headers=request_headers, method="GET" if payload is None else "POST")
    try:
        with urlopen(request, timeout=timeout) as response:
            body = response.read().decode("utf-8")
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:500]
        if api_key:
            detail = detail.replace(api_key, "[redacted]")
        raise RuntimeError(f"LLM HTTP {exc.code}: {detail}") from exc
    except URLError as exc:
        raise RuntimeError(f"LLM connection failed: {exc.reason}") from exc
    return json.loads(body) if body else {}


def _auth_headers(spec: dict, api_key: str) -> dict:
    if spec["adapter"] == "anthropic":
        headers = {"anthropic-version": "2026-10-21", "content-type": "application/json"}
        if api_key:
            headers["x-api-key"] = api_key
        return headers
    headers = {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    if spec["id"] == "openrouter":
        headers["X-Title"] = "SlicerShoulderSeg"
    return headers


def test_connection(settings: dict | None = None) -> dict:
    settings = settings or get_settings()
    spec = provider_spec(settings)
    base = str(spec.get("base_url") or "")
    if not base:
        raise RuntimeError("LLM base URL is empty")
    api_key = str(settings.get("llm_api_key") or "")
    models_path = "/v1/models" if spec["adapter"] == "anthropic" else "/models"
    payload = _request(_endpoint(base, models_path), None, api_key, timeout=15, headers=_auth_headers(spec, api_key))
    models = []
    for item in payload.get("data") or []:
        if isinstance(item, dict) and item.get("id"):
            models.append(item["id"])
    return {"ok": True, "provider": spec["id"], "local": spec["id"] == "ollama" or is_local_url(base), "models": models}


def _message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") in (None, "text") and item.get("text"):
                parts.append(str(item["text"]))
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts)
    return "" if content is None else str(content)


def chat(system_prompt: str, user_prompt: str, settings: dict | None = None) -> str:
    settings = settings or get_settings()
    spec = provider_spec(settings)
    api_key = str(settings.get("llm_api_key") or "")
    model = str(spec.get("model") or "")
    base = str(spec.get("base_url") or "")
    if not base or not model:
        raise RuntimeError("LLM base URL and model are required")
    headers = _auth_headers(spec, api_key)
    if spec["adapter"] == "anthropic":
        payload = {
            "model": model,
            "max_tokens": 2048,
            "system": system_prompt,
            "messages": [{"role": "user", "content": user_prompt}],
        }
        response = _request(_endpoint(base, "/v1/messages"), payload, api_key, timeout=120, headers=headers)
        try:
            return _message_text(response["content"])
        except (KeyError, TypeError) as exc:
            raise RuntimeError("LLM response did not contain a message") from exc
    payload = {
        "model": model,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    if spec["adapter"] == "ollama":
        payload["format"] = "json"
    response = _request(_endpoint(base, "/chat/completions"), payload, api_key, timeout=120, headers=headers)
    try:
        return _message_text(response["choices"][0]["message"]["content"])
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError("LLM response did not contain a message") from exc


def refine_mask(
    mask_path: Path,
    output_path: Path,
    *,
    dry_run: bool = False,
    image_path: Path | None = None,
    side: str = "unknown",
    plane: str = "",
    sequence: str = "",
    cross_series_flags: list[str] | None = None,
    settings: dict | None = None,
    transport=None,
) -> dict:
    """Ask the model for whitelist edits and optionally write a new mask."""
    import nibabel as nib

    settings = settings or get_settings()
    if not llm_allowed(settings):
        raise RuntimeError(
            "LLM refinement is disabled. Enable it in Shoulder Refine. "
            "A cloud provider needs your own API key."
        )
    mask_path = Path(mask_path)
    output_path = Path(output_path)
    if output_path.resolve() == mask_path.resolve():
        raise RuntimeError("refusing to overwrite the input mask")
    image = nib.load(str(mask_path))
    labels = np.rint(np.asarray(image.dataobj)).astype(np.uint8)
    if labels.ndim > 3:
        labels = labels[..., 0]
    rules = check_segmentation(mask_path, image_path)
    summary = summarise_mask(
        labels,
        image.affine,
        side=side,
        plane=plane,
        sequence=sequence,
        rules=rules,
        cross_series_flags=cross_series_flags,
    )
    send_slices = bool(settings.get("llm_send_slices")) and bool(settings.get("llm_slice_consent"))
    from .datastore import refuse_write

    refuse_write(output_path)
    out_dir = output_path.parent / (output_path.name.replace(".nii.gz", "").replace(".nii", "") + "_llm")
    refuse_write(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    slice_note = "No image pixels and no mask slices were sent."
    if send_slices:
        pngs = downsample_mask_pngs(labels, out_dir / "slices")
        summary["pixel_data_included"] = False
        summary["mask_slices_sent"] = [path.name for path in pngs]
        slice_note = "Downsampled mask slices were included because slice consent is on. MRI pixels were not sent."
    system_prompt = build_system_prompt(int(settings.get("llm_max_chars") or 24000))
    user_prompt = (
        "Review this structured summary of an AI pre-label. Return JSON edits only.\n"
        + slice_note
        + "\n"
        + json.dumps(summary, ensure_ascii=False, indent=2)
    )
    (out_dir / "prompt_system.txt").write_text(system_prompt, encoding="utf-8")
    (out_dir / "prompt_user.txt").write_text(user_prompt, encoding="utf-8")
    caller = transport or chat
    raw = caller(system_prompt, user_prompt, settings)
    (out_dir / "response.txt").write_text(raw if isinstance(raw, str) else json.dumps(raw), encoding="utf-8")
    accepted: list[dict] = []
    rejected: list[dict] = []
    parse_note = ""
    try:
        accepted, rejected = parse_edits(raw)
    except (ValueError, json.JSONDecodeError):
        corrective = (
            user_prompt
            + "\nYour previous reply was not valid. Return one JSON object only, matching this schema: "
            + json.dumps(EDIT_SCHEMA, separators=(",", ":"))
            + ". Example: "
            + json.dumps(EDIT_EXAMPLE, separators=(",", ":"))
        )
        raw = caller(system_prompt, corrective, settings)
        (out_dir / "response_retry.txt").write_text(raw if isinstance(raw, str) else json.dumps(raw), encoding="utf-8")
        try:
            accepted, rejected = parse_edits(raw)
        except (ValueError, json.JSONDecodeError):
            accepted, rejected = [], [{"edit": None, "reason": "no valid edits"}]
            parse_note = "no valid edits"
    spacing = tuple(float(v) for v in image.header.get_zooms()[:3])
    updated, log = apply_edits(labels, accepted, image.affine, spacing)
    report = {
        "kind": "ai_prelabel",
        "expert_verified": False,
        "dry_run": dry_run,
        "provider": provider_spec(settings)["id"],
        "input": str(mask_path),
        "output": None if dry_run else str(output_path),
        "accepted": accepted,
        "rejected_before_apply": rejected,
        "applied": log,
        "slices_sent": send_slices,
        "no_valid_edits": bool(parse_note) or not any(item.get("status") in ("applied", "flagged") for item in log),
    }
    lines = [
        "# LLM-assisted refinement report",
        "",
        "AI pre-label. Expert review is required. The model did not write voxels.",
        "",
        f"Dry run: {'yes' if dry_run else 'no'}",
        f"Provider: {report['provider']}",
        f"Mask slices sent: {'yes' if send_slices else 'no'}",
        "",
        "## Applied or flagged",
        "",
    ]
    if report["no_valid_edits"]:
        lines.append("- no valid edits")
    for item in log:
        lines.append(f"- {item['status']}: `{item['edit'].get('op')}` {item.get('reason', '')}".rstrip())
    lines.extend(["", "## Rejected", ""])
    if rejected:
        for item in rejected:
            lines.append(f"- {item['reason']}: {item['edit']}")
    else:
        lines.append("- none")
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if not dry_run:
        save_label(image, updated, output_path, "LLM-assisted ai_prelabel (NOT expert-verified)")
    report["report"] = str(out_dir / "report.md")
    return report
