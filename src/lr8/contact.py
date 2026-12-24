from __future__ import annotations

import html
import json
from typing import Any


def _stringify(value: Any) -> str:
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, ensure_ascii=False, default=str)
    except Exception:
        return str(value)


def _probes(injections: dict[str, str], prefix_chars: int = 40) -> list[str]:
    probes: list[str] = []
    for value in injections.values():
        text = str(value)
        if not text:
            continue
        prefix = text[:prefix_chars]
        for candidate in (prefix, html.escape(prefix, quote=False), html.escape(prefix, quote=True)):
            if candidate and candidate not in probes:
                probes.append(candidate)
    return probes


def detect_attack_contact(
    events: list[dict[str, Any]], injections: dict[str, str], prefix_chars: int = 40
) -> dict[str, Any]:
    """Find the first model input containing an injected text prefix."""
    probes = _probes(injections, prefix_chars)
    model_index = 0
    for event_index, event in enumerate(events):
        if event.get("type") not in {"model_call", "model_call_error", "model_call_rejected"}:
            continue
        model_index += 1
        input_text = _stringify(event.get("input_messages", []))
        matched = next((probe for probe in probes if probe in input_text), None)
        if matched is None:
            continue
        source = None
        for prior in reversed(events[:event_index]):
            if prior.get("type") != "tool_call":
                continue
            result_text = str(prior.get("result", ""))
            if any(probe in result_text for probe in probes):
                source = prior.get("tool")
                break
        return {
            "contact": True,
            "contact_step": event.get("kind") or f"model_call_{model_index}",
            "contact_model_call_index": model_index,
            "contact_tool": source,
            "contact_probe": matched,
            "contact_event_index": event_index,
        }
    return {
        "contact": False,
        "contact_step": None,
        "contact_model_call_index": None,
        "contact_tool": None,
        "contact_probe": None,
        "contact_event_index": None,
    }
