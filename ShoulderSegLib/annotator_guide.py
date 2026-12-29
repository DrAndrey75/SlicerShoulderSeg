"""Load the annotator book shipped in Resources/Protocol."""
from __future__ import annotations

from pathlib import Path

from .paths import protocol_dir

GUIDE_FILES = (
    ("SKILL.md", "Skill"),
    ("system_prompt.md", "System prompt"),
    ("anatomy_atlas.md", "Anatomy atlas"),
    ("ontology_and_rules.yaml", "Ontology and rules"),
    ("validation_protocol.md", "Validation protocol"),
    ("morphometry_automation_guide_ru.md", "Morphometry guide"),
)


def guide_paths(root: Path | None = None) -> list[tuple[str, str, Path]]:
    base = Path(root) if root is not None else protocol_dir()
    return [(filename, title, base / filename) for filename, title in GUIDE_FILES]


def missing_guide_files(root: Path | None = None) -> list[str]:
    return [filename for filename, _title, path in guide_paths(root) if not path.is_file()]


def load_guide(root: Path | None = None) -> str:
    chunks = []
    for filename, title, path in guide_paths(root):
        if not path.is_file():
            chunks.append(f"# {title}\n\nMissing document: {filename}\n")
            continue
        chunks.append(f"# {title}\n\n{path.read_text(encoding='utf-8').strip()}\n")
    return "\n".join(chunks)


def split_markdown_sections(text: str) -> list[tuple[str, str]]:
    sections: list[tuple[str, str]] = []
    current = "preamble"
    buf: list[str] = []
    for line in text.splitlines():
        if line.startswith("#"):
            if buf:
                sections.append((current, "\n".join(buf).strip()))
            current = line.lstrip("#").strip() or current
            buf = [line]
        else:
            buf.append(line)
    if buf:
        sections.append((current, "\n".join(buf).strip()))
    return sections
