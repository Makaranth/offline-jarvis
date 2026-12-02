"""Tool: click_element — smart verified UI interaction (click, double_click, right_click, hover, toggle, select, scroll)."""
from __future__ import annotations


def handler(parameters, vision, confirm_gate):
    if not getattr(vision.cfg, "vision_enabled", True):
        return {"ok": False, "error": "Vision is disabled in configuration."}
    action = str(parameters.get("action", "click")).strip().lower()
    query = str(parameters.get("query", "") or "").strip()
    control_type = parameters.get("control_type")
    window_title = parameters.get("window_title")
    index = parameters.get("index")
    if index is not None:
        index = max(0, int(index) - 1) if int(index) >= 1 else 0

    if action == "scroll":
        vision.emit_status("Executing action")
        try:
            direction = str(parameters.get("direction", "down")).strip().lower()
            amount = int(parameters.get("amount", 3))
            res = vision.control.scroll_window(direction=direction, amount=amount)
            return res.to_dict()
        finally:
            vision.emit_status("")

    x = parameters.get("x")
    y = parameters.get("y")
    if not query and (x is None or y is None):
        return {"ok": False, "error": "Provide 'query' (element/text name) or explicit coordinates."}

    vision.emit_status("Locating element")
    try:
        vision.emit_status("Executing action")
        res = vision.control.click_target(
            query=query,
            action=action,
            control_type=control_type,
            window_title=window_title,
            index=index,
            x=x,
            y=y,
            confirm_gate=confirm_gate,
        )
        if res.coordinates:
            vision.emit_overlay([{"bbox": [res.coordinates[0] - 20, res.coordinates[1] - 12, 40, 24],
                                  "label": res.target}])
        vision.emit_status("Verifying result")
        return res.to_dict()
    finally:
        vision.emit_status("")


TOOL = {
    "name": "click_element",
    "description": "Click, double-click, right-click, hover, toggle, select, or scroll on a visible UI element or text.",
    "brief": "Click/interact with a UI element or scroll.",
    "tier": "core",
    "group": "vision_control",
    "parameters": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Button, menu, tab, checkbox, or visible text to target"},
            "action": {"type": "string", "enum": ["click", "double_click", "right_click", "hover", "toggle", "select", "scroll"]},
            "control_type": {"type": "string", "description": "Optional: button, menu, tab, checkbox, dropdown"},
            "window_title": {"type": "string", "description": "Optional target window title"},
            "index": {"type": "integer", "description": "1-based index when multiple matches exist (e.g. 2 for second)"},
            "direction": {"type": "string", "enum": ["up", "down"], "description": "For scroll action"},
            "amount": {"type": "integer", "description": "Scroll ticks (1-20)"},
        },
        "required": [],
    },
    "handler": handler,
}
