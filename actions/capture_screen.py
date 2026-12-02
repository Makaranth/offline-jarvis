"""Tool: capture_screen — full screen, active window, or region, optionally saving locally."""
from __future__ import annotations

from pathlib import Path


def handler(parameters, vision):
    if not getattr(vision.cfg, "vision_enabled", True):
        return {"ok": False, "error": "Vision is disabled in configuration."}
    mode = str(parameters.get("mode", "full")).strip().lower()
    if mode not in ("full", "active_window", "region"):
        mode = "full"
    monitor = int(parameters.get("monitor", 1))
    region = parameters.get("region")
    if region and isinstance(region, list) and len(region) == 4:
        region_t = tuple(int(v) for v in region)
        mode = "region"
    else:
        region_t = None

    vision.emit_status("Capturing screen")
    try:
        img = vision.screen.capture(mode=mode, monitor=monitor, region=region_t, use_cache=False)
        out = {
            "ok": True,
            "mode": mode,
            "width": img.orig_width,
            "height": img.orig_height,
            "origin": [img.left, img.top],
            "window_title": img.window_title,
            "capture_ms": img.capture_ms,
        }
        save_flag = bool(parameters.get("save", False))
        save_path = parameters.get("save_path")
        if save_flag or save_path:
            dest = Path(str(save_path)) if save_path else None
            saved = vision.screen.save(img, dest)
            out["saved_path"] = str(saved)
        return out
    finally:
        vision.emit_status("")


TOOL = {
    "name": "capture_screen",
    "description": "Capture the screen or active window using offline MSS. Only save to disk when explicitly requested.",
    "brief": "Capture screen or active window (optional save).",
    "tier": "core",
    "group": "vision_screen",
    "parameters": {
        "type": "object",
        "properties": {
            "mode": {"type": "string", "enum": ["full", "active_window", "region"], "description": "Capture mode"},
            "monitor": {"type": "integer", "description": "Monitor index (1 = primary, 0 = all monitors)"},
            "region": {"type": "array", "items": {"type": "integer"}, "description": "[left, top, width, height]"},
            "save": {"type": "boolean", "description": "Set true only if user asked to save the screenshot"},
            "save_path": {"type": "string", "description": "Optional explicit file path or directory"},
        },
        "required": [],
    },
    "handler": handler,
}
