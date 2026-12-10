"""Language hints from recognizer metadata, not transcript wording."""
from __future__ import annotations

from collections import Counter
from pathlib import Path

from .storage import read_json


_ALIASES = {"chinese": "zh", "zh-cn": "zh", "english": "en", "cantonese": "yue",
            "japanese": "ja", "korean": "ko"}
_TAGS = {"zh", "en", "yue", "ja", "ko"}


def asr_language(value: str | None) -> str:
    code = (value or "auto").strip().lower()
    return _ALIASES.get(code, code)


def recognized_language(path: Path | None) -> str:
    """Use strongly dominant SenseVoice tags; leave mixed or untagged speech on auto."""
    if path is None or path.suffix.lower() != ".json" or not path.is_file():
        return "auto"
    try:
        data = read_json(path)
    except (OSError, ValueError):
        return "auto"
    rows = data.get("segments", []) if isinstance(data, dict) else []
    if not isinstance(rows, list):
        return "auto"
    counts = Counter()
    for row in rows:
        if not isinstance(row, dict):
            continue
        meta = row.get("metadata")
        tag = asr_language(str(row.get("language") or (meta.get("language") if isinstance(meta, dict) else "") or ""))
        if tag in _TAGS:
            counts[tag] += 1
    if not counts:
        return "auto"
    tag, count = counts.most_common(1)[0]
    return tag if count / counts.total() >= 0.85 else "auto"
