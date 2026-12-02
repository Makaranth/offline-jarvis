"""Offline webcam capture, OCR, and optional VLM description using OpenCV."""
from __future__ import annotations

import logging
import threading
import time
from pathlib import Path

import numpy as np

from .ocr import OCREngine
from .screen import CapturedImage, _fast_hash
from .vlm import LocalVisionModel

log = logging.getLogger("jarvis.vision.camera")


class CameraManager:
    """Manages local webcam access on-demand; always releases hardware immediately after use."""

    def __init__(self, ocr: OCREngine, vlm: LocalVisionModel, cfg=None):
        self.ocr = ocr
        self.vlm = vlm
        self.cfg = cfg
        self._lock = threading.Lock()
        self._active = False
        self._preview_stop = threading.Event()
        self._preview_thread: threading.Thread | None = None

    @property
    def is_active(self) -> bool:
        return self._active

    def detect_cameras(self, max_index: int = 3) -> list[int]:
        import cv2

        found: list[int] = []
        for idx in range(max_index + 1):
            cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW) if hasattr(cv2, "CAP_DSHOW") else cv2.VideoCapture(idx)
            try:
                if cap.isOpened():
                    ok, _ = cap.read()
                    if ok:
                        found.append(idx)
            finally:
                cap.release()
        return found

    def capture_frame(self, camera_index: int | None = None) -> tuple[bool, np.ndarray | None, str]:
        """Open camera, warm up a few frames, capture one frame, and immediately release."""
        import cv2

        idx = int(camera_index if camera_index is not None else getattr(self.cfg, "camera_index", 0))
        with self._lock:
            self._active = True
            cap = None
            try:
                cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW) if hasattr(cv2, "CAP_DSHOW") else cv2.VideoCapture(idx)
                if not cap.isOpened():
                    return False, None, f"Camera {idx} is not available."
                frame = None
                for _ in range(5):
                    ok, f = cap.read()
                    if ok and f is not None:
                        frame = f
                if frame is None:
                    return False, None, f"Camera {idx} opened but returned no frame."
                return True, frame, "Captured frame."
            except Exception as e:
                return False, None, f"Camera capture failed: {e}"
            finally:
                if cap is not None:
                    cap.release()
                self._active = False

    def save_frame(self, frame: np.ndarray, path: str | Path | None = None) -> Path:
        import cv2
        from PIL import Image

        if path is None:
            base = Path(getattr(self.cfg, "data_dir", ".")) / "camera"
            out = base / f"jarvis_cam_{time.strftime('%Y%m%d_%H%M%S')}.png"
        else:
            out = Path(path).expanduser()
            if out.is_dir():
                out = out / f"jarvis_cam_{time.strftime('%Y%m%d_%H%M%S')}.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        Image.fromarray(rgb).save(out, format="PNG")
        return out

    def read_text(self, camera_index: int | None = None) -> dict:
        ok, frame, msg = self.capture_frame(camera_index)
        if not ok or frame is None:
            return {"ok": False, "error": msg}
        h, w = frame.shape[:2]
        img = CapturedImage(bgr=frame, left=0, top=0, orig_width=w, orig_height=h, width=w, height=h,
                            image_hash=_fast_hash(frame))
        res = self.ocr.read(img, use_cache=False)
        if res.error:
            return {"ok": False, "error": res.error}
        return {"ok": True, "text": res.full_text, "ocr_ms": res.ocr_ms}

    def describe(self, prompt: str = "Describe what is visible in front of the camera concisely.",
                 camera_index: int | None = None) -> dict:
        ok, frame, msg = self.capture_frame(camera_index)
        if not ok or frame is None:
            return {"ok": False, "error": msg}
        if not self.vlm.is_available():
            # Graceful fallback to OCR if VLM is unavailable
            h, w = frame.shape[:2]
            img = CapturedImage(bgr=frame, left=0, top=0, orig_width=w, orig_height=h, width=w, height=h,
                                image_hash=_fast_hash(frame))
            ocr_res = self.ocr.read(img, use_cache=False)
            return {
                "ok": bool(ocr_res.full_text),
                "method": "ocr_fallback",
                "description": ocr_res.full_text or "Vision model is unavailable and no text was detected.",
                "vlm_available": False,
            }
        resp = self.vlm.analyze(frame, prompt)
        if not resp.ok:
            return {"ok": False, "error": resp.error}
        return {"ok": True, "method": "vlm", "model": resp.model,
                "description": resp.text, "latency_ms": resp.latency_ms}

    def start_preview(self, camera_index: int | None = None) -> tuple[bool, str]:
        if self._preview_thread and self._preview_thread.is_alive():
            return True, "Camera preview is already running."
        idx = int(camera_index if camera_index is not None else getattr(self.cfg, "camera_index", 0))
        self._preview_stop.clear()

        def _loop():
            import cv2
            cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW) if hasattr(cv2, "CAP_DSHOW") else cv2.VideoCapture(idx)
            if not cap.isOpened():
                self._active = False
                return
            self._active = True
            try:
                while not self._preview_stop.is_set():
                    ok, frame = cap.read()
                    if not ok:
                        break
                    cv2.imshow("JARVIS Camera Preview (press Q to close)", frame)
                    if cv2.waitKey(30) & 0xFF in (ord("q"), 27):
                        break
            finally:
                cap.release()
                try:
                    cv2.destroyWindow("JARVIS Camera Preview (press Q to close)")
                except Exception:
                    pass
                self._active = False

        self._preview_thread = threading.Thread(target=_loop, daemon=True, name="jarvis-cam-preview")
        self._preview_thread.start()
        return True, f"Opened camera {idx} preview."

    def stop_preview(self) -> str:
        self._preview_stop.set()
        if self._preview_thread and self._preview_thread.is_alive():
            self._preview_thread.join(timeout=2.0)
        self._active = False
        return "Camera closed."
