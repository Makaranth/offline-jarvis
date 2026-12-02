"""Tool: type_into_element — locate a text/search input field, focus it, type text, and verify."""
from __future__ import annotations


def handler(parameters, vision, confirm_gate):
    if not getattr(vision.cfg, "vision_enabled", True):
        return {"ok": False, "error": "Vision is disabled in configuration."}
    target = str(parameters.get("target", "") or "").strip()
    text = str(parameters.get("text", "") or "")
    if not target:
        return {"ok": False, "error": "Missing 'target' input field name."}
    if not text:
        return {"ok": False, "error": "Missing 'text' to type."}
    window_title = parameters.get("window_title")
    press_enter = bool(parameters.get("press_enter", False))
    index = parameters.get("index")
    if index is not None:
        index = max(0, int(index) - 1) if int(index) >= 1 else 0

    vision.emit_status("Executing action")
    try:
        res = vision.control.type_into_target(
            target=target,
            text=text,
            window_title=window_title,
            press_enter=press_enter,
            index=index,
            confirm_gate=confirm_gate,
        )
        return res.to_dict()
    finally:
        vision.emit_status("")


TOOL = {
    "name": "type_into_element",
    "description": "Find an input box or search field by name/label, focus it, type text, and verify the result.",
    "brief": "Find an input field and type text into it.",
    "tier": "core",
    "group": "vision_control",
    "parameters": {
        "type": "object",
        "properties": {
            "target": {"type": "string", "description": "Name or label of the input field, e.g. 'Search'"},
            "text": {"type": "string", "description": "Text to type into the field"},
            "window_title": {"type": "string"},
            "press_enter": {"type": "boolean"},
            "index": {"type": "integer", "description": "1-based index if multiple fields match"},
        },
        "required": ["target", "text"],
    },
    "handler": handler,
}
