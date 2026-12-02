"""Offline screen capture using MSS with Windows DPI awareness and coordinate mapping."""
from __future__ import annotations

import ctypes
import hashlib
import logging
import platform
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

log = logging.getLogger("jarvis.vision.screen")

_DPI_INITIALIZED = False
_DPI_LOCK = threading.Lock()


def ensure_dpi_awareness() -> None:
    """Enable Per-Monitor DPI awareness on Windows so physical coordinates match MSS/UIA."""
    global _DPI_INITIALIZED
    if _DPI_INITIALIZED or platform.system() != "Windows":
        _DPI_INITIALIZED = True
        return
    with _DPI_LOCK:
        if _DPI_INITIALIZED:
            return
        try:
            user32 = ctypes.windll.user32
            # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = -4
            if hasattr(user32, "SetProcessDpiAwarenessContext"):
                user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
            else:
                ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            try:
                ctypes.windll.user32.SetProcessDPIAware()
            except Exception:
                pass
        _DPI_INITIALIZED = True


def exclude_window_from_capture(hwnd: int) -> bool:
    """Use Windows 10/11 SetWindowDisplayAffinity(WDA_EXCLUDEFROMCAPTURE) so HUD is invisible to MSS."""
    if platform.system() != "Windows" or not hwnd:
        return False
    try:
        WDA_EXCLUDEFROMCAPTURE = 0x00000011
        res = ctypes.windll.user32.SetWindowDisplayAffinity(ctypes.c_void_p(hwnd), WDA_EXCLUDEFROMCAPTURE)
        return bool(res)
    except Exception:
        return False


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
class CapturedImage:
    """In-memory screenshot with physical screen mapping metadata."""
    bgr: np.ndarray
    left: int                  # physical screen X of image (0, 0)
    top: int                   # physical screen Y of image (0, 0)
    orig_width: int            # physical width captured
    orig_height: int           # physical height captured
    width: int                 # stored image width (may be resized)
    height: int                # stored image height (may be resized)
    monitor_index: int = 1
    window_title: str = ""
    timestamp: float = field(default_factory=time.monotonic)
    image_hash: str = ""
    capture_ms: float = 0.0

    @property
    def scale_x(self) -> float:
        return self.orig_width / self.width if self.width else 1.0

    @property
    def scale_y(self) -> float:
        return self.orig_height / self.height if self.height else 1.0

    def image_to_screen(self, ix: float, iy: float) -> tuple[int, int]:
        """Convert (x, y) in this image's pixel space to physical screen coordinates."""
        sx = int(round(self.left + ix * self.scale_x))
        sy = int(round(self.top + iy * self.scale_y))
        return sx, sy

    def bbox_to_screen(self, ix: int, iy: int, iw: int, ih: int) -> tuple[int, int, int, int]:
        """Convert image-space (x, y, w, h) to physical screen (left, top, width, height)."""
        sx, sy = self.image_to_screen(ix, iy)
        sw = max(1, int(round(iw * self.scale_x)))
        sh = max(1, int(round(ih * self.scale_y)))
        return sx, sy, sw, sh

    def screen_to_image(self, sx: float, sy: float) -> tuple[int, int]:
        """Convert physical screen coordinates to image-space pixel coordinates."""
        ix = int(round((sx - self.left) / self.scale_x))
        iy = int(round((sy - self.top) / self.scale_y))
        return ix, iy

    def crop_screen_region(self, sx: int, sy: int, sw: int, sh: int) -> "CapturedImage":
        """Crop a physical-screen region from this capture without re-capturing."""
        ix1, iy1 = self.screen_to_image(sx, sy)
        ix2, iy2 = self.screen_to_image(sx + sw, sy + sh)
        ix1 = max(0, min(self.width, ix1))
        iy1 = max(0, min(self.height, iy1))
        ix2 = max(ix1 + 1, min(self.width, ix2))
        iy2 = max(iy1 + 1, min(self.height, iy2))
        cropped = self.bgr[iy1:iy2, ix1:ix2].copy()
        ch, cw = cropped.shape[:2]
        real_left, real_top = self.image_to_screen(ix1, iy1)
        real_right, real_bottom = self.image_to_screen(ix2, iy2)
        return CapturedImage(
            bgr=cropped,
            left=real_left,
            top=real_top,
            orig_width=max(1, real_right - real_left),
            orig_height=max(1, real_bottom - real_top),
            width=cw,
            height=ch,
            monitor_index=self.monitor_index,
            window_title=self.window_title,
            image_hash=_fast_hash(cropped),
        )


def _fast_hash(bgr: np.ndarray) -> str:
    """Fast perceptual/structural hash of downsampled grayscale pixels for cache invalidation."""
    h, w = bgr.shape[:2]
    step_y = max(1, h // 32)
    step_x = max(1, w // 32)
    sample = bgr[::step_y, ::step_x]
    return hashlib.blake2b(sample.tobytes(), digest_size=12).hexdigest()


class ScreenCapture:
    """On-demand MSS screen capture with short-lived caching and coordinate conversion."""

    def __init__(self, cfg=None):
        self.cfg = cfg
        self._lock = threading.Lock()
        self._cache: dict[str, CapturedImage] = {}
        self._hud_hwnd: int | None = None
        self._hud_toggle_cb: Callable[[bool], None] | None = None

    def register_hud(self, hwnd: int | None = None, toggle_cb: Callable[[bool], None] | None = None) -> None:
        self._hud_hwnd = hwnd
        self._hud_toggle_cb = toggle_cb
        if hwnd:
            exclude_window_from_capture(hwnd)

    def monitors(self) -> list[MonitorInfo]:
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

    def virtual_bounds(self) -> MonitorInfo:
        mons = self.monitors()
        return mons[0] if mons else MonitorInfo(0, 0, 0, 1920, 1080)

    def validate_point(self, x: int, y: int) -> bool:
        """Return True if physical screen point (x, y) lies on any connected monitor."""
        mons = self.monitors()
        if len(mons) <= 1:
            return mons[0].contains(x, y) if mons else False
        return any(m.contains(x, y) for m in mons[1:])

    def _active_window_rect(self) -> tuple[tuple[int, int, int, int] | None, str]:
        if platform.system() != "Windows":
            return None, ""
        ensure_dpi_awareness()
        try:
            import win32gui
            hwnd = win32gui.GetForegroundWindow()
            if not hwnd:
                return None, ""
            if self._hud_hwnd and hwnd == self._hud_hwnd:
                return None, win32gui.GetWindowText(hwnd) or ""
            title = win32gui.GetWindowText(hwnd) or ""
            l, t, r, b = win32gui.GetWindowRect(hwnd)
            w, h = r - l, b - t
            if w <= 10 or h <= 10:
                return None, title
            vb = self.virtual_bounds()
            cl = max(vb.left, l)
            ct = max(vb.top, t)
            cr = min(vb.right, r)
            cb = min(vb.bottom, b)
            if cr <= cl or cb <= ct:
                return None, title
            return (cl, ct, cr - cl, cb - ct), title
        except Exception as e:
            log.debug("active window rect lookup failed: %s", e)
            return None, ""

    def invalidate_cache(self) -> None:
        with self._lock:
            self._cache.clear()

    def capture(
        self,
        mode: str = "full",
        monitor: int = 1,
        region: tuple[int, int, int, int] | None = None,
        use_cache: bool = True,
        resize: bool = True,
    ) -> CapturedImage:
        """Capture screen on demand.

        mode: 'full' (single monitor or 0 for all monitors), 'active_window', 'region'.
        region: (left, top, width, height) in physical screen coordinates.
        """
        ensure_dpi_awareness()
        ttl = getattr(self.cfg, "vision_cache_ttl_s", 1.5) if self.cfg else 1.5
        cache_key = f"{mode}:{monitor}:{region}:{resize}"
        if use_cache and ttl > 0:
            with self._lock:
                cached = self._cache.get(cache_key)
                if cached and (time.monotonic() - cached.timestamp) <= ttl:
                    return cached

        t0 = time.perf_counter()
        import mss
        import cv2

        window_title = ""
        with mss.mss() as sct:
            if mode == "region" and region is not None:
                l, t, w, h = (int(v) for v in region)
                grab_box = {"left": l, "top": t, "width": max(1, w), "height": max(1, h)}
                mon_idx = monitor
            elif mode == "active_window":
                rect, window_title = self._active_window_rect()
                if rect is not None:
                    l, t, w, h = rect
                    grab_box = {"left": l, "top": t, "width": w, "height": h}
                    mon_idx = monitor
                else:
                    idx = monitor if 0 <= monitor < len(sct.monitors) else 1
                    grab_box = sct.monitors[idx]
                    mon_idx = idx
            else:
                idx = monitor if 0 <= monitor < len(sct.monitors) else (1 if len(sct.monitors) > 1 else 0)
                grab_box = sct.monitors[idx]
                mon_idx = idx

            raw = sct.grab(grab_box)
            # BGRA -> BGR
            bgr = np.asarray(raw)[:, :, :3].copy()

        orig_h, orig_w = bgr.shape[:2]
        if resize and self.cfg:
            max_w = getattr(self.cfg, "screenshot_max_width", 1920)
            max_h = getattr(self.cfg, "screenshot_max_height", 1080)
            if orig_w > max_w or orig_h > max_h:
                scale = min(max_w / orig_w, max_h / orig_h)
                new_w = max(1, int(orig_w * scale))
                new_h = max(1, int(orig_h * scale))
                bgr = cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)

        h, w = bgr.shape[:2]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        img = CapturedImage(
            bgr=bgr,
            left=int(grab_box["left"]),
            top=int(grab_box["top"]),
            orig_width=orig_w,
            orig_height=orig_h,
            width=w,
            height=h,
            monitor_index=mon_idx,
            window_title=window_title,
            image_hash=_fast_hash(bgr),
            capture_ms=round(elapsed_ms, 2),
        )
        with self._lock:
            self._cache[cache_key] = img
        return img

    def save(self, img: CapturedImage, path: str | Path | None = None) -> Path:
        """Save a CapturedImage locally (only called when explicitly requested)."""
        from PIL import Image
        import cv2

        if path is None:
            desktop = Path.home() / "Desktop"
            base_dir = desktop if desktop.is_dir() else Path(getattr(self.cfg, "data_dir", "."))
            ts = time.strftime("%Y%m%d_%H%M%S")
            out = base_dir / f"jarvis_screenshot_{ts}.png"
        else:
            out = Path(path).expanduser()
            if out.is_dir():
                ts = time.strftime("%Y%m%d_%H%M%S")
                out = out / f"jarvis_screenshot_{ts}.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        rgb = cv2.cvtColor(img.bgr, cv2.COLOR_BGR2RGB)
        Image.fromarray(rgb).save(out, format="PNG")
        return out
