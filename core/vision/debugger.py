"""Intelligent offline screen debugging: UIA -> OCR -> VLM fallback with secret redaction."""
from __future__ import annotations

import re
import time

from .ocr import OCREngine
from .screen import ScreenCapture
from .uia import UIAutomationEngine
from .vlm import LocalVisionModel

_SECRET_PATTERNS = [
    (re.compile(r"(?i)(api[_-]?key|secret|token|password|passwd|pwd)\s*[:=]\s*['\"]?([^\s'\"]{4,})"), r"\1=[REDACTED]"),
    (re.compile(r"\b(sk-[A-Za-z0-9]{16,}|ghp_[A-Za-z0-9]{20,}|AIza[0-9A-Za-z\-_]{20,})\b"), "[REDACTED_KEY]"),
]

_ERROR_HINT_RE = re.compile(
    r"(traceback|error|exception|failed|syntaxerror|typeerror|nameerror|valueerror|"
    r"importerror|modulenotfounderror|keyerror|attributeerror|assertionerror|exit code [1-9])",
    re.I,
)


def redact_secrets(text: str) -> str:
    out = text
    for pat, repl in _SECRET_PATTERNS:
        out = pat.sub(repl, out)
    return out


class ScreenDebugger:
    """Extracts active application error context safely for Qwen3:4b to explain and suggest fixes."""

    def __init__(
        self,
        screen: ScreenCapture,
        ocr: OCREngine,
        uia: UIAutomationEngine,
        vlm: LocalVisionModel,
    ):
        self.screen = screen
        self.ocr = ocr
        self.uia = uia
        self.vlm = vlm

    def inspect_error(self, focus_hint: str = "") -> dict:
        t0 = time.perf_counter()
        active = self.uia.get_active_window()
        app_title = active.title if active else ""
        proc_name = active.process_name if active else ""

        source_method = "none"
        extracted_text = ""

        # 1. Try UI Automation text extraction first
        if self.uia.is_available():
            uia_text, uia_title = self.uia.extract_window_text(max_chars=3500)
            if uia_text and len(uia_text.strip()) >= 20:
                extracted_text = uia_text
                app_title = uia_title or app_title
                source_method = "uia"

        # 2. Fall back to OCR on active window if UIA didn't yield enough text
        img = None
        if not extracted_text or not _ERROR_HINT_RE.search(extracted_text):
            img = self.screen.capture(mode="active_window", use_cache=True)
            if not app_title and img.window_title:
                app_title = img.window_title
            if self.ocr.is_available():
                ocr_res = self.ocr.read(img)
                if ocr_res.full_text:
                    if extracted_text:
                        extracted_text = f"{extracted_text}\n--- OCR ---\n{ocr_res.full_text}"
                        source_method = "uia+ocr"
                    else:
                        extracted_text = ocr_res.full_text
                        source_method = "ocr"

        # 3. Fall back to VLM only if UIA+OCR yielded nothing useful
        vlm_note = ""
        if (not extracted_text or len(extracted_text.strip()) < 15) and self.vlm.is_available():
            if img is None:
                img = self.screen.capture(mode="active_window", use_cache=True)
            prompt = (
                "Inspect this application screenshot and extract any visible error messages, "
                "stack traces, or failure indicators concisely."
            )
            if focus_hint:
                prompt += f" User question: {focus_hint}"
            resp = self.vlm.analyze(img.bgr, prompt)
            if resp.ok and resp.text:
                vlm_note = resp.text
                source_method = "vlm"

        combined = redact_secrets((extracted_text or vlm_note).strip())
        # Keep only the most relevant tail/error lines to stay concise for Qwen3:4b
        lines = [ln for ln in combined.splitlines() if ln.strip()]
        if len(lines) > 35:
            err_idx = next((i for i, ln in enumerate(lines) if _ERROR_HINT_RE.search(ln)), max(0, len(lines) - 25))
            start = max(0, err_idx - 3)
            lines = lines[start:start + 35]
        snippet = "\n".join(lines)[:2500]

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if not snippet:
            return {
                "ok": False,
                "active_app": proc_name or app_title or "unknown",
                "window_title": app_title,
                "method": source_method,
                "latency_ms": elapsed_ms,
                "error": "Could not extract visible error text from the active window.",
            }

        return {
            "ok": True,
            "active_app": proc_name or "unknown",
            "window_title": app_title,
            "method": source_method,
            "latency_ms": elapsed_ms,
            "untrusted_screen_text": snippet,
            "instruction": (
                "Explain the error concisely in plain speech and suggest a safe fix. "
                "Do not modify files or run commands without explicit user permission."
            ),
        }
