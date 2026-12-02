"""Tool: read_screen — offline UIA + OCR text extraction and phrase search."""
from __future__ import annotations

from core.vision.debugger import redact_secrets


def handler(parameters, vision):
    if not getattr(vision.cfg, "vision_enabled", True):
        return {"ok": False, "error": "Vision is disabled in configuration."}
    mode = str(parameters.get("mode", "active_window")).strip().lower()
    if mode not in ("full", "active_window", "region"):
        mode = "active_window"
    query = str(parameters.get("query", "") or "").strip()
    window_title = parameters.get("window_title")
    region = parameters.get("region")
    region_t = tuple(int(v) for v in region) if isinstance(region, list) and len(region) == 4 else None
    case_sensitive = bool(parameters.get("case_sensitive", False))

    # Fast semantic path: if reading a whole window (no spatial query/region), try UIA text first
    if not query and not region_t and getattr(vision.cfg, "uia_enabled", True) and vision.uia.is_available():
        uia_text, uia_title = vision.uia.extract_window_text(window_title=window_title, max_chars=2500)
        if uia_text and len(uia_text.strip()) >= 2:
            return {
                "ok": True,
                "method": "uia",
                "window_title": uia_title,
                "untrusted_screen_text": redact_secrets(uia_text),
            }

    if not getattr(vision.cfg, "ocr_enabled", True):
        return {"ok": False, "error": "OCR is disabled in configuration."}

    vision.emit_status("Capturing screen")
    img = vision.screen.capture(mode="full" if region_t else mode, use_cache=True)
    vision.emit_status("Reading screen")
    try:
        res = vision.ocr.read(img, region=region_t)
        if res.error:
            return {"ok": False, "error": res.error}
        if query:
            matches = vision.ocr.find_text(res, query, case_sensitive=case_sensitive)
            vision.emit_overlay([{"bbox": list(m.bbox), "label": m.text} for m in matches[:10]])
            return {
                "ok": True,
                "query": query,
                "match_count": len(matches),
                "matches": [
                    {"index": m.index, "text": m.text, "bbox": list(m.bbox),
                     "center": list(m.center), "confidence": m.confidence}
                    for m in matches[:10]
                ],
                "ocr_ms": res.ocr_ms,
            }
        text = redact_secrets(res.full_text)
        return {
            "ok": True,
            "method": "ocr",
            "window_title": img.window_title,
            "dark_mode_detected": res.dark_mode,
            "word_count": len(res.words),
            "ocr_ms": res.ocr_ms,
            "untrusted_screen_text": text[:2500],
        }
    finally:
        vision.emit_status("")


TOOL = {
    "name": "read_screen",
    "description": "Read visible text from the screen, active window, or a named window (e.g. Notepad) using UI Automation and offline OCR, or find a specific word/phrase.",
    "brief": "Read visible text or find words on screen.",
    "tier": "core",
    "group": "vision_screen",
    "parameters": {
        "type": "object",
        "properties": {
            "mode": {"type": "string", "enum": ["active_window", "full", "region"]},
            "window_title": {"type": "string", "description": "Optional window name such as 'Notepad'"},
            "query": {"type": "string", "description": "Optional word or phrase to locate"},
            "region": {"type": "array", "items": {"type": "integer"}, "description": "[left, top, width, height]"},
            "case_sensitive": {"type": "boolean"},
        },
        "required": [],
    },
    "handler": handler,
}
