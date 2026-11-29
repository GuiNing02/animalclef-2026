"""Resolve named artifacts and read legacy cache metadata without rewriting it."""

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
_LAYOUT = json.loads((ROOT / "compatibility/cache_layout.json").read_text(encoding="utf-8"))
_FIELDS = {old: new for new, old in _LAYOUT["fields"].items()}
_LABELS = {old: new for new, old in _LAYOUT["labels"].items()}
_LABEL_SUFFIXES = {old: new for new, old in _LAYOUT["label_suffixes"].items()}
_DIRECTORIES = {old: new for new, old in _LAYOUT["directories"].items()}
_FILENAMES = {old: new for new, old in _LAYOUT["filenames"].items()}


def artifact_names(kind):
    return kind, _LAYOUT["directories"][kind]


def artifact_dir(project, kind):
    base = Path(project) / "artifacts"
    name, old_name = artifact_names(kind)
    current, legacy = base / name, base / old_name
    return legacy if not current.exists() and legacy.is_dir() else current


def artifact_file(folder, name):
    current = folder / name
    prior = _LAYOUT["filenames"].get(name)
    if prior and not current.exists() and (folder / prior).is_file():
        return folder / prior
    return current


def resolve_recorded_file(project, relative):
    """Honor the recorded path first, then search the equivalent named directory."""

    original = project / relative
    if original.exists():
        return original
    parts = Path(relative).parts
    if len(parts) > 2 and parts[0] == "artifacts":
        kind = _DIRECTORIES.get(parts[1], parts[1])
        if kind in _LAYOUT["directories"]:
            return artifact_dir(project, kind).joinpath(*parts[2:-1], _FILENAMES.get(parts[-1], parts[-1]))
    return original


def workspace_venv(project):
    current = Path(project) / ".venv-animalclef"
    legacy = Path(project) / _LAYOUT["virtualenv"]
    return legacy if not current.exists() and legacy.is_dir() else current


def config_matches_digest(path, digest):
    current = hashlib.sha256(path.read_bytes()).hexdigest()
    migrated = _LAYOUT["config_digests"].get(path.name)
    return digest == current or migrated == {"current": current, "legacy": digest}


def cache_field(record, name):
    """Select the field spelling used by a descriptor cache."""

    return name if name in record else _LAYOUT["fields"].get(name, name)


def _normalize_string(text):
    if text in _LABELS:
        return _LABELS[text]
    for old, new in _LABEL_SUFFIXES.items():
        if text.endswith(old):
            return text[:-len(old)] + new
    return text


def normalize_record(value):
    """Translate saved field and model names. Keep paths and digests verbatim."""

    if isinstance(value, dict):
        return {_FIELDS.get(key, _normalize_string(key)): normalize_record(item) for key, item in value.items()}
    if isinstance(value, list):
        return [normalize_record(item) for item in value]
    return _normalize_string(value) if isinstance(value, str) else value
