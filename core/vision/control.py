"""Smart visual computer control with validation, confirmation, and post-action verification."""
from __future__ import annotations

import logging
import math
import threading
import time
from dataclasses import dataclass

from .locator import LocateResult, VisualLocator, VisualMatch
from .screen import ScreenCapture
from .uia import UIAutomationEngine

log = logging.getLogger("jarvis.vision.control")

_DESTRUCTIVE_KEYWORDS = {
    "delete", "remove", "erase", "format", "uninstall", "shutdown", "restart",
    "reset", "clear all", "empty trash", "permanently", "overwrite", "discard",
    "pay", "purchase", "buy now", "checkout", "send", "submit", "confirm payment",
}


def is_destructive_target(target: str, action: str = "") -> bool:
    combined = f"{action} {target}".lower()
    return any(kw in combined for kw in _DESTRUCTIVE_KEYWORDS)


@dataclass
class ActionResult:
    ok: bool
    action: str
    target: str
    method: str = ""
    coordinates: tuple[int, int] | None = None
    verified: bool = False
    verification_detail: str = ""
    latency_ms: float = 0.0
    needs_disambiguation: bool = False
    candidates: list[dict] | None = None
    error: str = ""

    def to_dict(self) -> dict:
        out: dict = {
            "ok": self.ok,
            "action": self.action,
            "target": self.target,
            "method": self.method,
            "coordinates": list(self.coordinates) if self.coordinates else None,
            "verified": self.verified,
            "verification_detail": self.verification_detail,
            "latency_ms": self.latency_ms,
        }
        if self.needs_disambiguation and self.candidates:
            out["needs_disambiguation"] = True
            out["candidates"] = self.candidates
        if self.error:
            out["error"] = self.error
        return out


class VisualController:
    """Executes verified desktop interactions using UIA first, then validated coordinates."""

    def __init__(
        self,
        screen: ScreenCapture,
        uia: UIAutomationEngine,
        locator: VisualLocator,
        cfg=None,
    ):
        self.screen = screen
        self.uia = uia
        self.locator = locator
        self.cfg = cfg
        self._emergency_stop = threading.Event()

    def trigger_emergency_stop(self) -> None:
        self._emergency_stop.set()

    def clear_emergency_stop(self) -> None:
        self._emergency_stop.clear()

    def is_stopped(self) -> bool:
        return self._emergency_stop.is_set()

    def validate_coordinates(
        self,
        x: int | float,
        y: int | float,
        expected_window: str | None = None,
    ) -> tuple[bool, str, tuple[int, int] | None]:
        """Validate coordinates are finite, inside screen/monitor bounds, and within expected window."""
        if self._emergency_stop.is_set():
            return False, "Emergency stop is active.", None
        try:
            fx, fy = float(x), float(y)
        except (TypeError, ValueError):
            return False, "Coordinates are not numeric.", None
        if not (math.isfinite(fx) and math.isfinite(fy)):
            return False, "Coordinates must be finite.", None
        ix, iy = int(round(fx)), int(round(fy))
        if not self.screen.validate_point(ix, iy):
            return False, f"Coordinates ({ix}, {iy}) are outside connected monitor bounds.", None

        if expected_window:
            active = self.uia.get_active_window()
            if active and expected_window.lower() not in active.title.lower():
                return False, f"Active window '{active.title}' does not match expected '{expected_window}'.", None
            if active:
                l, t, r, b = active.rect
                if not (l <= ix <= r and t <= iy <= b):
                    return False, f"Coordinates ({ix}, {iy}) fall outside window '{active.title}'.", None
        return True, "ok", (ix, iy)

    @staticmethod
    def _pyautogui():
        import pyautogui
        pyautogui.FAILSAFE = True
        return pyautogui

    def _verify_change(self, before_hash: str, before_win: str) -> tuple[bool, str]:
        """Verify an action had an observable effect via UIA active window or fresh screenshot diff."""
        time.sleep(0.18)
        self.screen.invalidate_cache()
        after_win_info = self.uia.get_active_window()
        after_win = after_win_info.title if after_win_info else ""
        if after_win != before_win:
            return True, f"Active window changed to '{after_win}'."
        after_img = self.screen.capture(mode="full", use_cache=False)
        if after_img.image_hash != before_hash:
            return True, "Screen content updated after action."
        return False, "No observable screen or window change detected after action."

    def click_target(
        self,
        query: str = "",
        action: str = "click",
        control_type: str | None = None,
        window_title: str | None = None,
        index: int | None = None,
        x: int | None = None,
        y: int | None = None,
        confirm_gate=None,
    ) -> ActionResult:
        """Locate and click/double_click/right_click/hover/toggle/select a target with verification."""
        t0 = time.perf_counter()
        if self._emergency_stop.is_set():
            return ActionResult(ok=False, action=action, target=query, error="Emergency stop is active.")

        match: VisualMatch | None = None
        if x is not None and y is not None and not query:
            ok_c, msg_c, pt = self.validate_coordinates(x, y, window_title)
            if not ok_c or pt is None:
                return ActionResult(ok=False, action=action, target=f"({x},{y})", error=msg_c)
            match = VisualMatch(name=f"({pt[0]},{pt[1]})", bbox=(pt[0], pt[1], 1, 1), center=pt,
                                confidence=1.0, method="coordinates", window_title=window_title or "")
        else:
            res: LocateResult = self.locator.locate(
                query, control_type=control_type, window_title=window_title, index=index
            )
            if not res.found or not res.primary:
                return ActionResult(
                    ok=False, action=action, target=query, method=res.method,
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    error=res.message,
                )
            if res.ambiguous:
                return ActionResult(
                    ok=False, action=action, target=query, method=res.method,
                    needs_disambiguation=True,
                    candidates=[m.to_dict() for m in res.matches[:5]],
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    error=res.message,
                )
            match = res.primary

        if not match.is_visible:
            return ActionResult(ok=False, action=action, target=match.name, method=match.method,
                                error=f"Target '{match.name}' is not visible.")
        if not match.is_enabled:
            return ActionResult(ok=False, action=action, target=match.name, method=match.method,
                                error=f"Target '{match.name}' is disabled.")

        ok_c, msg_c, pt = self.validate_coordinates(match.center[0], match.center[1], window_title)
        if not ok_c or pt is None:
            return ActionResult(ok=False, action=action, target=match.name, method=match.method, error=msg_c)

        if confirm_gate and is_destructive_target(match.name, action):
            if not confirm_gate.request(f"{action.title()} '{match.name}'?", f"Window: {match.window_title or 'active'}"):
                return ActionResult(ok=False, action=action, target=match.name, method=match.method,
                                    coordinates=pt, error="User declined destructive action.")

        before_img = self.screen.capture(mode="full", use_cache=True)
        before_win_info = self.uia.get_active_window()
        before_win = before_win_info.title if before_win_info else ""

        used_method = match.method
        native_ok = False
        if match.uia_element is not None and action in ("click", "toggle", "select", "focus"):
            native_ok, _detail = self.uia.interact(match.uia_element, action)
            if native_ok:
                used_method = "uia_native"

        if not native_ok:
            try:
                pg = self._pyautogui()
                cx, cy = pt
                if action == "double_click":
                    pg.doubleClick(cx, cy)
                elif action == "right_click":
                    pg.rightClick(cx, cy)
                elif action == "hover":
                    pg.moveTo(cx, cy, duration=0.15)
                else:
                    pg.click(cx, cy)
            except Exception as e:
                return ActionResult(
                    ok=False, action=action, target=match.name, method=used_method,
                    coordinates=pt, latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    error=f"Input execution failed: {e}",
                )

        if action == "hover":
            verified, vdetail = True, f"Cursor moved to {pt}."
        else:
            verified, vdetail = self._verify_change(before_img.image_hash, before_win)

        elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
        return ActionResult(
            ok=True if (verified or native_ok) else False,
            action=action,
            target=match.name,
            method=used_method,
            coordinates=pt,
            verified=verified or native_ok,
            verification_detail=vdetail if not native_ok else f"Native UIA executed; {vdetail}",
            latency_ms=elapsed,
            error="" if (verified or native_ok) else "Action executed but could not be verified.",
        )

    def type_into_target(
        self,
        target: str,
        text: str,
        window_title: str | None = None,
        press_enter: bool = False,
        index: int | None = None,
        confirm_gate=None,
    ) -> ActionResult:
        """Locate an input field, focus it, type text, and verify."""
        t0 = time.perf_counter()
        if self._emergency_stop.is_set():
            return ActionResult(ok=False, action="type", target=target, error="Emergency stop is active.")
        if not text:
            return ActionResult(ok=False, action="type", target=target, error="No text provided to type.")
        if len(text) > 500:
            return ActionResult(ok=False, action="type", target=target, error="Text exceeds 500 character safety limit.")

        res = self.locator.locate(target, control_type="input", window_title=window_title, index=index)
        if not res.found or not res.primary:
            # Fallback without control_type filter in case it's a custom web/electron input
            res = self.locator.locate(target, control_type=None, window_title=window_title, index=index)
        if not res.found or not res.primary:
            return ActionResult(
                ok=False, action="type", target=target, method=res.method,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                error=res.message,
            )
        if res.ambiguous:
            return ActionResult(
                ok=False, action="type", target=target, method=res.method,
                needs_disambiguation=True,
                candidates=[m.to_dict() for m in res.matches[:5]],
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                error=res.message,
            )

        match = res.primary
        if match.uia_element and match.uia_element.is_password:
            return ActionResult(ok=False, action="type", target=match.name,
                                error="Refusing to type into a password field automatically.")
        if not match.is_visible or not match.is_enabled:
            return ActionResult(ok=False, action="type", target=match.name,
                                error=f"Input '{match.name}' is not visible or enabled.")

        ok_c, msg_c, pt = self.validate_coordinates(match.center[0], match.center[1], window_title)
        if not ok_c or pt is None:
            return ActionResult(ok=False, action="type", target=match.name, error=msg_c)

        if confirm_gate and press_enter and is_destructive_target(match.name, "submit"):
            if not confirm_gate.request(f"Type and submit in '{match.name}'?", text[:60]):
                return ActionResult(ok=False, action="type", target=match.name, error="User declined.")

        before_img = self.screen.capture(mode="full", use_cache=True)
        before_win_info = self.uia.get_active_window()
        before_win = before_win_info.title if before_win_info else ""

        used_method = match.method
        native_ok = False
        if match.uia_element is not None and not press_enter:
            native_ok, _ = self.uia.interact(match.uia_element, "type", text=text)
            if native_ok:
                used_method = "uia_native"

        if not native_ok:
            try:
                pg = self._pyautogui()
                pg.click(pt[0], pt[1])
                time.sleep(0.1)
                pg.write(text, interval=0.01)
                if press_enter:
                    pg.press("enter")
            except Exception as e:
                return ActionResult(
                    ok=False, action="type", target=match.name, method=used_method,
                    coordinates=pt, error=f"Typing failed: {e}",
                )

        verified, vdetail = self._verify_change(before_img.image_hash, before_win)
        elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
        return ActionResult(
            ok=True if (verified or native_ok) else False,
            action="type",
            target=match.name,
            method=used_method,
            coordinates=pt,
            verified=verified or native_ok,
            verification_detail=vdetail,
            latency_ms=elapsed,
            error="" if (verified or native_ok) else "Typed text but could not verify change.",
        )

    def scroll_window(self, direction: str = "down", amount: int = 3) -> ActionResult:
        """Scroll within the currently active window."""
        t0 = time.perf_counter()
        if self._emergency_stop.is_set():
            return ActionResult(ok=False, action="scroll", target="active_window", error="Emergency stop is active.")
        active = self.uia.get_active_window()
        if active:
            cx = (active.rect[0] + active.rect[2]) // 2
            cy = (active.rect[1] + active.rect[3]) // 2
        else:
            vb = self.screen.virtual_bounds()
            cx, cy = vb.left + vb.width // 2, vb.top + vb.height // 2

        ok_c, msg_c, pt = self.validate_coordinates(cx, cy)
        if not ok_c or pt is None:
            return ActionResult(ok=False, action="scroll", target="active_window", error=msg_c)

        clicks = max(1, min(20, int(amount))) * 120
        if direction.lower() in ("down", "d"):
            clicks = -clicks
        before_img = self.screen.capture(mode="active_window", use_cache=False)
        try:
            pg = self._pyautogui()
            pg.moveTo(pt[0], pt[1])
            pg.scroll(clicks)
        except Exception as e:
            return ActionResult(ok=False, action="scroll", target="active_window", error=f"Scroll failed: {e}")

        time.sleep(0.15)
        after_img = self.screen.capture(mode="active_window", use_cache=False)
        changed = after_img.image_hash != before_img.image_hash
        return ActionResult(
            ok=True,
            action="scroll",
            target=active.title if active else "active_window",
            method="pyautogui",
            coordinates=pt,
            verified=changed,
            verification_detail="Window scrolled (content updated)." if changed else "Scroll sent (at boundary or static).",
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )
