"""Tool: find_element — hybrid 4-level locator (UIA -> OCR -> Template -> VLM)."""
from __future__ import annotations


def handler(parameters, vision):
    if not getattr(vision.cfg, "vision_enabled", True):
        return {"ok": False, "error": "Vision is disabled in configuration."}
    query = str(parameters.get("query", "")).strip()
    if not query:
        return {"ok": False, "error": "Missing 'query' to locate."}
    control_type = parameters.get("control_type")
    window_title = parameters.get("window_title")
    template_path = parameters.get("template_path")

    vision.emit_status("Locating element")
    try:
        res = vision.locator.locate(
            query=query,
            control_type=control_type,
            window_title=window_title,
            template_path=template_path,
        )
        vision.emit_overlay([{"bbox": list(m.bbox), "label": f"{m.name} ({m.method})"} for m in res.matches[:8]])
        return res.to_dict()
    finally:
        vision.emit_status("")


TOOL = {
    "name": "find_element",
    "description": "Locate a UI button, menu, tab, input field, or visible text on screen and return its coordinates and bounding box.",
    "brief": "Locate a UI element or text on screen.",
    "tier": "extra",
    "group": "vision_control",
    "parameters": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Button label, menu name, or visible text"},
            "control_type": {"type": "string", "description": "Optional: button, input, menu, tab, checkbox, dropdown"},
            "window_title": {"type": "string", "description": "Optional target window title"},
            "template_path": {"type": "string", "description": "Optional local template image path"},
        },
        "required": ["query"],
    },
    "handler": handler,
}
