"""Unified VisionService facade connecting screen, OCR, UIA, VLM, locator, control, camera, debugger."""
from __future__ import annotations

import logging
from typing import Callable

from .camera import CameraManager
from .control import VisualController
from .debugger import ScreenDebugger
from .locator import VisualLocator
from .ocr import OCREngine
from .screen import ScreenCapture
from .uia import UIAutomationEngine
from .vlm import LocalVisionModel, ModelResourceManager

log = logging.getLogger("jarvis.vision.service")


class VisionService:
    """Lazy-initialized coordinator for all Phase 3 offline vision capabilities."""

    def __init__(self, cfg, status_cb: Callable[[str], None] | None = None,
                 overlay_cb: Callable[[list[dict]], None] | None = None):
        self.cfg = cfg
        self._status_cb = status_cb
        self._overlay_cb = overlay_cb

        self.screen = ScreenCapture(cfg)
        self.ocr = OCREngine(cfg)
        self.uia = UIAutomationEngine(cfg)
        self.model_mgr = ModelResourceManager(cfg)
        self.vlm = LocalVisionModel(cfg, self.model_mgr)
        self.locator = VisualLocator(self.screen, self.ocr, self.uia, self.vlm, cfg)
        self.control = VisualController(self.screen, self.uia, self.locator, cfg)
        self.camera = CameraManager(self.ocr, self.vlm, cfg)
        self.debugger = ScreenDebugger(self.screen, self.ocr, self.uia, self.vlm)

    def set_callbacks(
        self,
        status_cb: Callable[[str], None] | None = None,
        overlay_cb: Callable[[list[dict]], None] | None = None,
    ) -> None:
        if status_cb is not None:
            self._status_cb = status_cb
        if overlay_cb is not None:
            self._overlay_cb = overlay_cb

    def emit_status(self, status: str) -> None:
        if self._status_cb:
            try:
                self._status_cb(status)
            except Exception:
                pass

    def emit_overlay(self, boxes: list[dict]) -> None:
        if self._overlay_cb and getattr(self.cfg, "hud_debug_overlay", False):
            try:
                self._overlay_cb(boxes)
            except Exception:
                pass

    def readiness_summary(self) -> dict:
        return {
            "vision_enabled": bool(getattr(self.cfg, "vision_enabled", True)),
            "ocr_available": self.ocr.is_available(),
            "ocr_path": self.ocr.tesseract_path() or "",
            "uia_available": self.uia.is_available(),
            "vlm_enabled": self.vlm.is_enabled(),
            "vlm_model": self.vlm.model_name(),
            "vlm_available": self.vlm.is_available(),
            "camera_active": self.camera.is_active,
        }
