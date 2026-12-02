"""Tool: screen_debug — offline error inspection via UIA -> OCR -> VLM."""
from __future__ import annotations


def handler(parameters, vision):
    if not getattr(vision.cfg, "vision_enabled", True):
        return {"ok": False, "error": "Vision is disabled in configuration."}
    focus_hint = str(parameters.get("question", "") or "").strip()
    vision.emit_status("Reading screen")
    try:
        return vision.debugger.inspect_error(focus_hint=focus_hint)
    finally:
        vision.emit_status("")


TOOL = {
    "name": "screen_debug",
    "description": "Inspect the active terminal, editor, or dialog for visible errors or tracebacks so you can explain them and suggest a fix.",
    "brief": "Extract active window error/traceback for debugging.",
    "tier": "core",
    "group": "vision_debug",
    "parameters": {
        "type": "object",
        "properties": {
            "question": {"type": "string", "description": "Optional user question about the error"},
        },
        "required": [],
    },
    "handler": handler,
}
