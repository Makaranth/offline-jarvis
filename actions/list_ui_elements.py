"""Tool: list_ui_elements — enumerate accessible controls (buttons, inputs, tabs, menus) in a window."""
from __future__ import annotations


def handler(parameters, vision):
    if not getattr(vision.cfg, "uia_enabled", True):
        return {"ok": False, "error": "UI Automation is disabled in configuration."}
    if not vision.uia.is_available():
        return {"ok": False, "error": "Windows UI Automation (pywinauto) is not available."}
    window_title = parameters.get("window_title")
    control_type = parameters.get("control_type")
    max_elements = min(60, max(5, int(parameters.get("max_elements", 30))))

    vision.emit_status("Locating element")
    try:
        els, resolved_win, elapsed_ms = vision.uia.list_elements(
            window_title=window_title,
            control_type=control_type,
            interactive_only=(control_type is None),
            max_elements=max_elements,
        )
        vision.emit_overlay([{"bbox": list(e.bbox), "label": e.name or e.control_type} for e in els[:15]])
        return {
            "ok": True,
            "window_title": resolved_win,
            "count": len(els),
            "latency_ms": elapsed_ms,
            "elements": [e.to_dict() for e in els],
        }
    finally:
        vision.emit_status("")


TOOL = {
    "name": "list_ui_elements",
    "description": "List available buttons, text fields, menus, tabs, or checkboxes in the active or specified window.",
    "brief": "List UI buttons/controls in a window.",
    "tier": "extra",
    "group": "vision_control",
    "parameters": {
        "type": "object",
        "properties": {
            "window_title": {"type": "string"},
            "control_type": {"type": "string", "description": "Optional filter: button, input, menu, tab, checkbox, dropdown"},
            "max_elements": {"type": "integer"},
        },
        "required": [],
    },
    "handler": handler,
}
