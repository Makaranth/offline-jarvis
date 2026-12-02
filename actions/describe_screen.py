"""Tool: describe_screen — describe screen/image via local VLM with OCR+UIA fallback."""
from __future__ import annotations

from pathlib import Path
from core.vision.debugger import redact_secrets


def handler(parameters, vision):
    if not getattr(vision.cfg, "vision_enabled", True):
        return {"ok": False, "error": "Vision is disabled in configuration."}
    question = str(parameters.get("question", "") or "Describe what is currently visible on screen concisely.").strip()
    mode = str(parameters.get("mode", "full")).strip().lower()
    image_path = parameters.get("image_path")

    vision.emit_status("Analyzing image")
    try:
        if image_path:
            import cv2
            p = Path(str(image_path)).expanduser()
            if not p.is_file():
                return {"ok": False, "error": f"Image file not found: {p}"}
            bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if bgr is None:
                return {"ok": False, "error": f"Could not decode image: {p}"}
            win_title = p.name
        else:
            img = vision.screen.capture(mode=mode if mode in ("full", "active_window") else "full", use_cache=True)
            bgr = img.bgr
            win_title = img.window_title

        if vision.vlm.is_available():
            resp = vision.vlm.analyze(bgr, question)
            if resp.ok:
                return {
                    "ok": True,
                    "method": "vlm",
                    "model": resp.model,
                    "window_title": win_title,
                    "description": redact_secrets(resp.text),
                    "latency_ms": resp.latency_ms,
                }

        # Graceful fallback to UIA + OCR when VLM is unavailable
        vision.emit_status("Vision model unavailable")
        summary_parts = []
        active = vision.uia.get_active_window()
        if active and active.title and not image_path:
            summary_parts.append(f"Active window: {active.title} ({active.process_name})")
        if not image_path and vision.ocr.is_available():
            ocr_res = vision.ocr.read(img)
            if ocr_res.full_text:
                summary_parts.append(f"Visible text: {redact_secrets(ocr_res.full_text[:1200])}")
        return {
            "ok": bool(summary_parts),
            "method": "uia_ocr_fallback",
            "vlm_available": False,
            "description": "\n".join(summary_parts) if summary_parts else "Local vision model is unavailable and no text could be extracted.",
        }
    finally:
        vision.emit_status("")


TOOL = {
    "name": "describe_screen",
    "description": "Describe what is currently on the screen or in a local image file using the local vision model (falls back to UIA/OCR if VLM unavailable).",
    "brief": "Describe screen or local image offline.",
    "tier": "core",
    "group": "vision_screen",
    "parameters": {
        "type": "object",
        "properties": {
            "question": {"type": "string", "description": "What to describe or inspect"},
            "mode": {"type": "string", "enum": ["full", "active_window"]},
            "image_path": {"type": "string", "description": "Optional path to a local image file"},
        },
        "required": [],
    },
    "handler": handler,
}
