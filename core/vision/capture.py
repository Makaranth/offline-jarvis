"""Offline screen capture using MSS with Windows DPI awareness and coordinate mapping."""
from __future__ import annotations

import ctypes
import hashlib
import io
import logging
import platform
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image

log = logging.getLogger("jarvis.vision.capture")

_DPI_INITIALIZED = False


def ensure_dpi_awareness() -> None:
    """Enable Per-Monitor v2 DPI awareness on Windows so coordinates match physical pixels."""
    global _DPI_INITIALIZED
    if _DPI_INITIALIZED or platform.system() != "Windows":
        _DPI_INITIALIZED = True
        return
    try:
        user32 = ctypes.windll.user32
        # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = -4
        if not user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4)):
            try:
                ctypes.windll.shcore.SetProcessDpiAwareness(2)
            except Exception:
                user32.SetProcessDPIAware()
    except Exception as e:
        log.debug("DPI awareness setup skipped: %s", e)
    _DPI_INITIALIZED = True


@dataclass
class MonitorInfo:
    index: int
    left: int
    top: int
    width: int
    height: int

    @property
    def right(self) -> int:
        return self.left + self.width

    @property
    def bottom(self) -> int:
        return self.top + self.height

    def contains(self, x: int, y: int) -> bool:
        return self.left <= x < self.right and self.top <= y < self.bottom


@dataclass
class WindowInfo:
    hwnd: int
    title: str
    left: int
    top: int
    right: int
    bottom: int
    dpi: int = 96

    @property
    def width(self) -> int:
        return max(0, self.right - self.left)

    @property
    def height(self) -> int:
        return max(0, self.bottom - self.top)

    @property
    def rect(self) -> tuple[int, int, int, int]:
        return (self.left, self.top, self.right, self.bottom)

    @property
    def scale(self) -> float:
        return self.dpi / 96.0 if self.dpi else 1.0


@dataclass
class CaptureResult:
    image: np.ndarray              # BGR uint8 numpy array (H, W, 3)
    origin_x: int                  # physical screen left of captured region
    origin_y: int                  # physical screen top of captured region
    raw_width: int                 # physical width before any optional resize
    raw_height: int                # physical height before any optional resize
    scale_x: float = 1.0           # image_width / raw_width
    scale_y: float = 1.0           # image_height / raw_height
    monitor_index: int = 0
    window_title: str = ""
    window_hwnd: int = 0
    frame_hash: str = ""
    latency_ms: float = 0.0
    saved_path: str = ""
    monitors: list[MonitorInfo] = field(default_factory=list)

    @property
    def width(self) -> int:
        return int(self.image.shape[1])

    @property
    def height(self) -> int:
        return int(self.image.shape[0])

    def image_to_screen(self, ix: float, iy: float) -> tuple[int, int]:
        """Convert image-local pixel coordinates to physical screen coordinates."""
        sx = int(round(self.origin_x + (ix / self.scale_x)))
        sy = int(round(self.origin_y + (iy / self.scale_y)))
        return sx, sy

    def box_image_to_screen(self, left: float, top: float, right: float, bottom: float) -> tuple[int, int, int, int]:
        x1, y1 = self.image_to_screen(left, top)
        x2, y2 = self.image_to_screen(right, bottom)
        return (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))

    def screen_to_image(self, sx: int, sy: int) -> tuple[int, int]:
        """Convert physical screen coordinates to image-local pixel coordinates."""
        ix = int(round((sx - self.origin_x) * self.scale_x))
        iy = int(round((sy - self.origin_y) * self.scale_y))
        return ix, iy

    def to_pil(self) -> Image.Image:
        rgb = self.image[:, :, ::-1]
        return Image.fromarray(rgb)

    def to_png_bytes(self) -> bytes:
        buf = io.BytesIO()
        self.to_pil().save(buf, format="PNG")
        return buf.getvalue()


def compute_frame_hash(image: np.ndarray) -> str:
    """Fast perceptual/downsampled hash to detect screen changes."""
    if image is None or image.size == 0:
        return ""
    step_y = max(1, image.shape[0] // 32)
    step_x = max(1, image.shape[1] // 32)
    sample = np.ascontiguousarray(image[::step_y, ::step_x])
    return hashlib.blake2b(sample.tobytes(), digest_size=12).hexdigest()


def get_active_window_info() -> WindowInfo | None:
    """Return foreground window title and physical bounding rectangle on Windows."""
    if platform.system() != "Windows":
        return None
    ensure_dpi_awareness()
    try:
        user32 = ctypes.windll.user32
        hwnd = user32.GetForegroundWindow()
        if not hwnd:
            return None
        length = user32.GetWindowTextLengthW(hwnd)
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)
        rect = ctypes.wintypes.RECT()
        if not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
            return None
        dpi = 96
        try:
            dpi = int(user32.GetDpiForWindow(hwnd)) or 96
        except Exception:
            pass
        return WindowInfo(
            hwnd=int(hwnd),
            title=buf.value,
            left=int(rect.left),
            top=int(rect.top),
            right=int(rect.right),
            bottom=int(rect.bottom),
            dpi=dpi,
        )
    except Exception as e:
        log.debug("get_active_window_info failed: %s", e)
        return None


def list_monitors() -> list[MonitorInfo]:
    ensure_dpi_awareness()
    import mss
    with mss.mss() as sct:
        return [
            MonitorInfo(
                index=i,
                left=int(m["left"]),
                top=int(m["top"]),
                width=int(m["width"]),
                height=int(m["height"]),
            )
            for i, m in enumerate(sct.monitors)
        ]


def validate_coordinates(
    x: int,
    y: int,
    monitors: list[MonitorInfo] | None = None,
    expected_rect: tuple[int, int, int, int] | None = None,
) -> tuple[bool, str]:
    """Validate that (x, y) is within virtual/monitor bounds and optional expected window rect."""
    if not isinstance(x, (int, float)) or not isinstance(y, (int, float)):
        return False, "Coordinates must be numeric."
    xi, yi = int(x), int(y)
    mons = monitors if monitors is not None else list_monitors()
    if mons:
        # monitors[0] is the virtual bounding box; monitors[1:] are physical displays
        physical = mons[1:] if len(mons) > 1 else mons
        if not any(m.contains(xi, yi) for m in physical):
            return False, f"Coordinates ({xi}, {yi}) are outside all active monitors."
    if expected_rect is not None:
        l, t, r, b = expected_rect
        if not (l <= xi <= r and t <= yi <= b):
            return False, f"Coordinates ({xi}, {yi}) are outside expected window bounds {expected_rect}."
    return True, "OK"


class ScreenCapturer:
    """On-demand MSS screen capturer with HUD exclusion and DPI-safe coordinate mapping."""

    def __init__(self, cfg=None, hud_visibility_cb: Callable[[bool], None] | None = None):
        ensure_dpi_awareness()
        self.cfg = cfg
        self._hud_visibility_cb = hud_visibility_cb

    def set_hud_visibility_cb(self, cb: Callable[[bool], None] | None) -> None:
        self._hud_visibility_cb = cb

    @contextmanager
    def _hide_hud_if_needed(self, hide_hud: bool):
        if hide_hud and self._hud_visibility_cb is not None:
            try:
                self._hud_visibility_cb(False)
                time.sleep(0.06)
            except Exception:
                pass
            try:
                yield
            finally:
                try:
                    self._hud_visibility_cb(True)
                except Exception:
                    pass
        else:
            yield

    def capture(
        self,
        mode: str = "full",
        monitor: int = 0,
        region: tuple[int, int, int, int] | None = None,
        save_path: str | Path | None = None,
        hide_hud: bool = True,
        max_width: int | None = None,
        max_height: int | None = None,
    ) -> CaptureResult:
        """Capture full screen, specific monitor, active window, or explicit region (left, top, width, height)."""
        import cv2
        import mss

        t0 = time.perf_counter()
        ensure_dpi_awareness()
        win_info: WindowInfo | None = None

        with self._hide_hud_if_needed(hide_hud):
            with mss.mss() as sct:
                monitors = [
                    MonitorInfo(i, int(m["left"]), int(m["top"]), int(m["width"]), int(m["height"]))
                    for i, m in enumerate(sct.monitors)
                ]
                if mode == "window":
                    win_info = get_active_window_info()
                    if win_info is None or win_info.width <= 0 or win_info.height <= 0:
                        raise RuntimeError("No valid active window found to capture.")
                    virt = monitors[0]
                    left = max(virt.left, win_info.left)
                    top = max(virt.top, win_info.top)
                    right = min(virt.right, win_info.right)
                    bottom = min(virt.bottom, win_info.bottom)
                    grab_rect = {
                        "left": left,
                        "top": top,
                        "width": max(1, right - left),
                        "height": max(1, bottom - top),
                    }
                elif mode == "region" and region is not None:
                    rl, rt, rw, rh = [int(v) for v in region]
                    if rw <= 0 or rh <= 0:
                        raise ValueError("Region width and height must be positive.")
                    grab_rect = {"left": rl, "top": rt, "width": rw, "height": rh}
                else:
                    idx = monitor if 0 <= monitor < len(sct.monitors) else 1 if len(sct.monitors) > 1 else 0
                    m = sct.monitors[idx]
                    grab_rect = {
                        "left": int(m["left"]),
                        "top": int(m["top"]),
                        "width": int(m["width"]),
                        "height": int(m["height"]),
                    }
                    monitor = idx

                raw = sct.grab(grab_rect)
                # mss returns BGRA
                bgra = np.asarray(raw, dtype=np.uint8)
                bgr = np.ascontiguousarray(bgra[:, :, :3])

        raw_h, raw_w = bgr.shape[:2]
        mw = max_width if max_width is not None else getattr(self.cfg, "screenshot_max_width", 0)
        mh = max_height if max_height is not None else getattr(self.cfg, "screenshot_max_height", 0)
        scale_x, scale_y = 1.0, 1.0
        if mw and mh and (raw_w > mw or raw_h > mh):
            ratio = min(mw / raw_w, mh / raw_h)
            new_w = max(1, int(round(raw_w * ratio)))
            new_h = max(1, int(round(raw_h * ratio)))
            bgr = cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
            scale_x = new_w / raw_w
            scale_y = new_h / raw_h

        saved = ""
        if save_path:
            out_path = Path(save_path).expanduser().resolve()
            out_path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(bgr[:, :, ::-1]).save(str(out_path))
            saved = str(out_path)

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return CaptureResult(
            image=bgr,
            origin_x=int(grab_rect["left"]),
            origin_y=int(grab_rect["top"]),
            raw_width=raw_w,
            raw_height=raw_h,
            scale_x=scale_x,
            scale_y=scale_y,
            monitor_index=monitor,
            window_title=win_info.title if win_info else "",
            window_hwnd=win_info.hwnd if win_info else 0,
            frame_hash=compute_frame_hash(bgr),
            latency_ms=latency_ms,
            saved_path=saved,
            monitors=monitors,
        )
