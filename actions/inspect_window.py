"""Tool: inspect_window — get active window title, process, bounds, and monitor info."""
from __future__ import annotations


def handler(parameters, vision):
    active = vision.uia.get_active_window()
    mons = vision.screen.monitors()
    out = {
        "ok": True,
        "active_window": {
            "title": active.title,
            "process": active.process_name,
            "bbox": list(active.bbox),
        } if active else None,
        "monitors": [
            {"index": m.index, "left": m.left, "top": m.top, "width": m.width, "height": m.height}
            for m in mons
        ],
    }
    return out


TOOL = {
    "name": "inspect_window",
    "description": "Inspect the currently active window title, application process, bounds, and connected monitors.",
    "brief": "Inspect active window and monitor geometry.",
    "tier": "extra",
    "group": "vision_screen",
    "parameters": {"type": "object", "properties": {}, "required": []},
    "handler": handler,
}
