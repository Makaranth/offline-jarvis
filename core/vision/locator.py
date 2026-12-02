"""Hybrid 4-level visual element locator: UIA -> OCR -> OpenCV Template -> Local VLM."""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .ocr import OCREngine
from .screen import CapturedImage, ScreenCapture
from .uia import UIAutomationEngine, UIElement
from .vlm import LocalVisionModel

log = logging.getLogger("jarvis.vision.locator")


@dataclass
class VisualMatch:
    name: str
    bbox: tuple[int, int, int, int]      # physical screen (left, top, width, height)
    center: tuple[int, int]              # physical screen (cx, cy)
    confidence: float                    # 0.0..1.0
    method: str                          # "uia" | "ocr" | "template" | "vlm"
    window_title: str = ""
    control_type: str = ""
    is_enabled: bool = True
    is_visible: bool = True
    index: int = 0
    uia_element: UIElement | None = field(default=None, repr=False, compare=False)

    def to_dict(self) -> dict:
        return {
            "index": self.index,
            "name": self.name,
            "bbox": list(self.bbox),
            "center": list(self.center),
            "confidence": round(self.confidence, 3),
            "method": self.method,
            "window_title": self.window_title,
            "control_type": self.control_type,
            "is_enabled": self.is_enabled,
            "is_visible": self.is_visible,
        }


@dataclass
class LocateResult:
    found: bool
    target: str
    matches: list[VisualMatch] = field(default_factory=list)
    ambiguous: bool = False
    method: str = ""
    latency_ms: float = 0.0
    message: str = ""

    @property
    def primary(self) -> VisualMatch | None:
        return self.matches[0] if self.matches else None

    def to_dict(self) -> dict:
        return {
            "found": self.found,
            "target": self.target,
            "ambiguous": self.ambiguous,
            "method": self.method,
            "latency_ms": self.latency_ms,
            "message": self.message,
            "matches": [m.to_dict() for m in self.matches],
        }


class VisualLocator:
    """Unified visual element locator enforcing strict priority: UIA -> OCR -> Template -> VLM."""

    def __init__(
        self,
        screen: ScreenCapture,
        ocr: OCREngine,
        uia: UIAutomationEngine,
        vlm: LocalVisionModel,
        cfg=None,
    ):
        self.screen = screen
        self.ocr = ocr
        self.uia = uia
        self.vlm = vlm
        self.cfg = cfg

    def _template_match(
        self,
        img: CapturedImage,
        template_path: str,
        threshold: float = 0.80,
    ) -> list[VisualMatch]:
        import cv2

        p = Path(template_path).expanduser()
        if not p.is_file():
            return []
        tpl = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if tpl is None:
            return []
        th, tw = tpl.shape[:2]
        ih, iw = img.bgr.shape[:2]
        if th > ih or tw > iw:
            return []

        res = cv2.matchTemplate(img.bgr, tpl, cv2.TM_CCOEFF_NORMED)
        loc = np.where(res >= threshold)
        candidates: list[tuple[int, int, float]] = []
        for pt_y, pt_x in zip(*loc):
            score = float(res[pt_y, pt_x])
            candidates.append((int(pt_x), int(pt_y), score))
        candidates.sort(key=lambda c: c[2], reverse=True)

        # Simple non-maximum suppression
        matches: list[VisualMatch] = []
        for ix, iy, score in candidates:
            if any(abs(ix - m._ix) < tw * 0.5 and abs(iy - m._iy) < th * 0.5 for m in matches if hasattr(m, "_ix")):
                continue
            sx, sy, sw, sh = img.bbox_to_screen(ix, iy, tw, th)
            m = VisualMatch(
                name=p.stem,
                bbox=(sx, sy, sw, sh),
                center=(sx + sw // 2, sy + sh // 2),
                confidence=round(score, 3),
                method="template",
                window_title=img.window_title,
            )
            m._ix, m._iy = ix, iy  # type: ignore[attr-defined]
            matches.append(m)
            if len(matches) >= 5:
                break
        for i, m in enumerate(matches):
            m.index = i
        return matches

    def _vlm_locate(self, img: CapturedImage, query: str) -> list[VisualMatch]:
        """Level 4 fallback: ask local VLM for approximate relative bounding box and validate."""
        if not self.vlm.is_available():
            return []
        prompt = (
            f"Locate the UI element or visual target '{query}' in this screenshot. "
            "Respond ONLY with JSON: {\"found\": true/false, \"x_pct\": 0-100, \"y_pct\": 0-100, "
            "\"w_pct\": 1-50, \"h_pct\": 1-50, \"label\": \"...\"}. "
            "If not clearly visible, return {\"found\": false}."
        )
        resp = self.vlm.analyze(img.bgr, prompt, expect_json=True)
        if not resp.ok or not isinstance(resp.data, dict) or not resp.data.get("found"):
            return []
        try:
            xp = float(resp.data["x_pct"])
            yp = float(resp.data["y_pct"])
            wp = float(resp.data.get("w_pct", 6))
            hp = float(resp.data.get("h_pct", 4))
            if not (0 <= xp <= 100 and 0 <= yp <= 100 and 0 < wp <= 100 and 0 < hp <= 100):
                return []
            ix = int((xp / 100.0) * img.width)
            iy = int((yp / 100.0) * img.height)
            iw = max(8, int((wp / 100.0) * img.width))
            ih = max(8, int((hp / 100.0) * img.height))
            sx, sy, sw, sh = img.bbox_to_screen(
                max(0, ix - iw // 2), max(0, iy - ih // 2), iw, ih
            )
            cx, cy = sx + sw // 2, sy + sh // 2
            if not self.screen.validate_point(cx, cy):
                return []
            return [VisualMatch(
                name=str(resp.data.get("label") or query),
                bbox=(sx, sy, sw, sh),
                center=(cx, cy),
                confidence=0.55,
                method="vlm",
                window_title=img.window_title,
                index=0,
            )]
        except Exception:
            return []

    def _finalize(
        self,
        query: str,
        matches: list[VisualMatch],
        method: str,
        t0: float,
        index: int | None = None,
    ) -> LocateResult:
        elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
        if not matches:
            return LocateResult(found=False, target=query, method=method, latency_ms=elapsed,
                                message=f"Could not locate '{query}'.")

        for i, m in enumerate(matches):
            m.index = i

        if index is not None:
            if 0 <= index < len(matches):
                chosen = matches[index]
                return LocateResult(
                    found=True, target=query, matches=[chosen], ambiguous=False,
                    method=method, latency_ms=elapsed,
                    message=f"Located '{chosen.name}' (#{index + 1}) via {method}.",
                )
            return LocateResult(
                found=False, target=query, matches=matches, ambiguous=False,
                method=method, latency_ms=elapsed,
                message=f"Match index {index + 1} out of range (found {len(matches)}).",
            )

        # Disambiguate: if top match is clearly stronger (e.g. exact vs fuzzy) it's unambiguous;
        # if multiple near-identical matches exist, mark ambiguous so user/caller can choose.
        ambiguous = False
        if len(matches) > 1:
            top = matches[0]
            second = matches[1]
            if abs(top.confidence - second.confidence) < 0.08:
                ambiguous = True

        msg = (
            f"Found {len(matches)} matching targets for '{query}' via {method}. Please specify which one."
            if ambiguous else
            f"Located '{matches[0].name}' via {method} at {matches[0].center}."
        )
        return LocateResult(
            found=True, target=query, matches=matches, ambiguous=ambiguous,
            method=method, latency_ms=elapsed, message=msg,
        )

    def locate(
        self,
        query: str,
        control_type: str | None = None,
        window_title: str | None = None,
        template_path: str | None = None,
        index: int | None = None,
        allow_vlm: bool = True,
    ) -> LocateResult:
        """Locate a visual element using Level 1 (UIA) -> Level 2 (OCR) -> Level 3 (Template) -> Level 4 (VLM)."""
        t0 = time.perf_counter()
        uia_on = getattr(self.cfg, "uia_enabled", True) if self.cfg else True
        ocr_on = getattr(self.cfg, "ocr_enabled", True) if self.cfg else True
        vlm_on = (getattr(self.cfg, "vlm_enabled", True) if self.cfg else True) and allow_vlm

        # Level 1: Windows UI Automation
        if uia_on and self.uia.is_available() and not template_path:
            uia_hits, resolved_win, _ = self.uia.find_elements(
                query, control_type=control_type, window_title=window_title
            )
            if uia_hits:
                matches = [
                    VisualMatch(
                        name=el.name or query,
                        bbox=el.bbox,
                        center=el.center,
                        confidence=score,
                        method="uia",
                        window_title=el.window_title or resolved_win,
                        control_type=el.control_type,
                        is_enabled=el.is_enabled,
                        is_visible=el.is_visible,
                        uia_element=el,
                    )
                    for el, score in uia_hits[:8]
                ]
                return self._finalize(query, matches, "uia", t0, index=index)

        # Capture active window first for narrowing; fall back to full screen if needed
        cap_mode = "active_window" if not window_title else "full"
        img = self.screen.capture(mode=cap_mode, use_cache=True)

        # Level 3 (explicit template): if caller supplied a template image path
        if template_path:
            tpl_matches = self._template_match(img, template_path)
            if not tpl_matches and cap_mode == "active_window":
                img = self.screen.capture(mode="full", use_cache=True)
                tpl_matches = self._template_match(img, template_path)
            if tpl_matches:
                return self._finalize(query, tpl_matches, "template", t0, index=index)

        # Level 2: Offline OCR text detection
        if ocr_on and self.ocr.is_available():
            ocr_res = self.ocr.read(img)
            ocr_hits = self.ocr.find_text(ocr_res, query)
            if not ocr_hits and cap_mode == "active_window":
                full_img = self.screen.capture(mode="full", use_cache=True)
                ocr_res = self.ocr.read(full_img)
                ocr_hits = self.ocr.find_text(ocr_res, query)
                if ocr_hits:
                    img = full_img
            if ocr_hits:
                matches = [
                    VisualMatch(
                        name=m.text,
                        bbox=m.bbox,
                        center=m.center,
                        confidence=round(min(1.0, m.match_score * (m.confidence / 100.0 + 0.25)), 3),
                        method="ocr",
                        window_title=img.window_title,
                    )
                    for m in ocr_hits[:8]
                ]
                return self._finalize(query, matches, "ocr", t0, index=index)

        # Level 4: Local multimodal vision model (only when Levels 1-3 could not solve it)
        if vlm_on and self.vlm.is_available():
            vlm_matches = self._vlm_locate(img, query)
            if vlm_matches:
                return self._finalize(query, vlm_matches, "vlm", t0, index=index)

        elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
        return LocateResult(
            found=False,
            target=query,
            method="none",
            latency_ms=elapsed,
            message=f"Could not locate '{query}' using UI Automation, OCR, or vision.",
        )
