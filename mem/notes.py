"""Turn a stream message into the plain text we index. No interpretation, no model."""
from __future__ import annotations


def render_text(msg: dict) -> str:
    """Searchable text of one message: chat turns as 'role: content', events as 'key: value' lines."""
    if msg.get("type") == "chat":
        return "\n".join(f"{t.get('role', '')}: {t.get('content', '')}"
                         for t in msg.get("turns") or [] if isinstance(t, dict))
    parts = [f"{msg.get('op', '')} {msg.get('source', '')}".strip()]
    _flatten(msg.get("data"), parts)
    return "\n".join(p for p in parts if p)


def _flatten(v, out: list, key: str = "") -> None:
    if isinstance(v, dict):
        for k, x in v.items():
            _flatten(x, out, str(k))
    elif isinstance(v, list):
        for x in v:
            _flatten(x, out, key)
    elif v is not None and v != "":
        out.append(f"{key}: {v}" if key else str(v))
