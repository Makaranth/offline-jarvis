"""Windows UI Automation engine via pywinauto (semantic UI detection + native interaction)."""
from __future__ import annotations

import difflib
import logging
import platform
import time
from dataclasses import dataclass, field
from typing import Any

from .screen import ensure_dpi_awareness

log = logging.getLogger("jarvis.vision.uia")

INTERACTIVE_TYPES = {
    "Button", "Edit", "MenuItem", "Menu", "CheckBox", "RadioButton",
    "ComboBox", "TabItem", "Tab", "ListItem", "Hyperlink", "TreeItem",
    "Slider", "SplitButton", "MenuBar", "Document", "Text",
}

CONTROL_TYPE_ALIASES = {
    "button": {"Button", "SplitButton"},
    "text": {"Edit", "Document", "Text"},
    "input": {"Edit", "Document"},
    "textbox": {"Edit", "Document"},
    "search": {"Edit"},
    "menu": {"Menu", "MenuItem", "MenuBar"},
    "menuitem": {"MenuItem"},
    "checkbox": {"CheckBox"},
    "dropdown": {"ComboBox"},
    "combobox": {"ComboBox"},
    "tab": {"TabItem", "Tab"},
    "dialog": {"Window", "Pane"},
    "link": {"Hyperlink"},
    "list": {"ListItem"},
}


def _com_init() -> bool:
    if platform.system() != "Windows":
        return False
    try:
        import comtypes
        comtypes.CoInitialize()
        return True
    except Exception:
        return False


def _com_uninit(did_init: bool) -> None:
    if did_init:
        try:
            import comtypes
            comtypes.CoUninitialize()
        except Exception:
            pass


@dataclass
class UIElement:
    name: str
    control_type: str
    rect: tuple[int, int, int, int]
    bbox: tuple[int, int, int, int]
    center: tuple[int, int]
    is_enabled: bool
    is_visible: bool
    window_title: str = ""
    automation_id: str = ""
    supported_patterns: list[str] = field(default_factory=list)
    is_password: bool = False
    value: str = ""
    _wrapper: Any = field(default=None, repr=False, compare=False)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "control_type": self.control_type,
            "bbox": list(self.bbox),
            "center": list(self.center),
            "is_enabled": self.is_enabled,
            "is_visible": self.is_visible,
            "window_title": self.window_title,
            "automation_id": self.automation_id,
            "supported_patterns": self.supported_patterns,
        }


@dataclass
class WindowInfo:
    title: str
    hwnd: int
    process_name: str
    rect: tuple[int, int, int, int]
    bbox: tuple[int, int, int, int]
    is_dialog: bool = False


class UIAutomationEngine:
    """Lazy-loaded Windows UI Automation wrapper using pywinauto."""

    def __init__(self, cfg=None):
        self.cfg = cfg

    @staticmethod
    def is_available() -> bool:
        if platform.system() != "Windows":
            return False
        try:
            import pywinauto  # noqa: F401
            return True
        except ImportError:
            return False

    def get_active_window(self) -> WindowInfo | None:
        if not self.is_available():
            return None
        ensure_dpi_awareness()
        try:
            import win32gui
            import win32process
            import psutil

            hwnd = win32gui.GetForegroundWindow()
            if not hwnd:
                return None
            title = win32gui.GetWindowText(hwnd) or ""
            l, t, r, b = win32gui.GetWindowRect(hwnd)
            _, pid = win32process.GetWindowThreadProcessId(hwnd)
            proc_name = ""
            try:
                proc_name = psutil.Process(pid).name()
            except Exception:
                pass
            return WindowInfo(
                title=title,
                hwnd=int(hwnd),
                process_name=proc_name,
                rect=(l, t, r, b),
                bbox=(l, t, max(0, r - l), max(0, b - t)),
            )
        except Exception as e:
            log.debug("get_active_window failed: %s", e)
            return None

    def _wrap_to_element(self, w: Any, win_title: str) -> UIElement | None:
        try:
            ei = w.element_info
            ctype = str(getattr(ei, "control_type", "") or "")
            name = str(getattr(ei, "name", "") or "").strip()
            auto_id = str(getattr(ei, "automation_id", "") or "").strip()
            rect_obj = w.rectangle()
            l, t, r, b = int(rect_obj.left), int(rect_obj.top), int(rect_obj.right), int(rect_obj.bottom)
            bw, bh = r - l, b - t
            if bw <= 0 or bh <= 0:
                return None
            enabled = bool(w.is_enabled())
            visible = bool(w.is_visible())

            patterns: list[str] = []
            is_pwd = False
            val = ""
            try:
                iface = w.iface_invoke
                if iface:
                    patterns.append("Invoke")
            except Exception:
                pass
            try:
                if hasattr(w, "get_toggle_state"):
                    w.get_toggle_state()
                    patterns.append("Toggle")
            except Exception:
                pass
            try:
                if hasattr(w, "iface_value") and w.iface_value:
                    patterns.append("Value")
                    if not bool(getattr(ei.element, "CurrentIsPassword", False)):
                        val = str(w.iface_value.CurrentValue or "")[:200]
                    else:
                        is_pwd = True
            except Exception:
                pass
            try:
                if hasattr(w, "iface_selection_item") and w.iface_selection_item:
                    patterns.append("Select")
            except Exception:
                pass
            try:
                if hasattr(w, "iface_expand_collapse") and w.iface_expand_collapse:
                    patterns.append("ExpandCollapse")
            except Exception:
                pass

            return UIElement(
                name=name,
                control_type=ctype,
                rect=(l, t, r, b),
                bbox=(l, t, bw, bh),
                center=(l + bw // 2, t + bh // 2),
                is_enabled=enabled,
                is_visible=visible,
                window_title=win_title,
                automation_id=auto_id,
                supported_patterns=patterns,
                is_password=is_pwd,
                value=val,
                _wrapper=w,
            )
        except Exception:
            return None

    def list_elements(
        self,
        window_title: str | None = None,
        control_type: str | None = None,
        interactive_only: bool = True,
        max_elements: int = 80,
        include_invisible: bool = False,
    ) -> tuple[list[UIElement], str, float]:
        if not self.is_available():
            return [], "", 0.0
        ensure_dpi_awareness()
        t0 = time.perf_counter()
        did_init = _com_init()
        try:
            from pywinauto import Desktop

            desk = Desktop(backend="uia")
            target_win = None
            resolved_title = ""

            if window_title:
                q = window_title.lower()
                for win in desk.windows():
                    wt = (win.window_text() or "").strip()
                    if wt and q in wt.lower():
                        target_win = win
                        resolved_title = wt
                        break
            if target_win is None:
                active = self.get_active_window()
                if active and active.hwnd:
                    try:
                        target_win = desk.window(handle=active.hwnd)
                        resolved_title = active.title
                    except Exception:
                        pass
            if target_win is None:
                return [], "", round((time.perf_counter() - t0) * 1000.0, 2)

            allowed_types: set[str] | None = None
            if control_type:
                key = control_type.strip().lower()
                allowed_types = CONTROL_TYPE_ALIASES.get(key, {control_type})

            elements: list[UIElement] = []
            try:
                descendants = target_win.descendants()
            except Exception:
                descendants = []

            for w in descendants:
                if len(elements) >= max_elements:
                    break
                try:
                    ctype = str(getattr(w.element_info, "control_type", "") or "")
                    if allowed_types and ctype not in allowed_types:
                        continue
                    if interactive_only and not allowed_types and ctype not in INTERACTIVE_TYPES:
                        continue
                    el = self._wrap_to_element(w, resolved_title)
                    if el is None:
                        continue
                    if not include_invisible and not el.is_visible:
                        continue
                    if not el.name and not el.automation_id and el.control_type not in ("Edit", "ComboBox", "Document"):
                        continue
                    elements.append(el)
                except Exception:
                    continue

            elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
            return elements, resolved_title, elapsed
        except Exception as e:
            log.debug("list_elements failed: %s", e)
            return [], "", round((time.perf_counter() - t0) * 1000.0, 2)
        finally:
            _com_uninit(did_init)

    def find_elements(
        self,
        query: str,
        control_type: str | None = None,
        window_title: str | None = None,
        fuzzy_threshold: float = 0.72,
    ) -> tuple[list[tuple[UIElement, float]], str, float]:
        elements, win_title, elapsed = self.list_elements(
            window_title=window_title,
            control_type=control_type,
            interactive_only=(control_type is None),
            max_elements=150,
        )
        q = query.strip().lower()
        if not q:
            return [(el, 1.0) for el in elements], win_title, elapsed

        scored: list[tuple[UIElement, float]] = []
        for el in elements:
            name_l = el.name.lower()
            aid_l = el.automation_id.lower()
            score = 0.0
            if name_l == q or (aid_l and aid_l == q):
                score = 1.0
            elif q in name_l and name_l:
                score = 0.90
            elif aid_l and q in aid_l:
                score = 0.85
            elif name_l:
                ratio = difflib.SequenceMatcher(None, q, name_l).ratio()
                if ratio >= fuzzy_threshold:
                    score = round(ratio, 3)
            if score > 0:
                scored.append((el, score))

        scored.sort(key=lambda pair: (pair[1], pair[0].is_enabled), reverse=True)
        return scored, win_title, elapsed

    def extract_window_text(self, window_title: str | None = None, max_chars: int = 4000) -> tuple[str, str]:
        if not self.is_available():
            return "", ""
        ensure_dpi_awareness()
        did_init = _com_init()
        try:
            from pywinauto import Desktop
            desk = Desktop(backend="uia")
            target_win = None
            resolved_title = ""
            if window_title:
                for win in desk.windows():
                    wt = (win.window_text() or "").strip()
                    if wt and window_title.lower() in wt.lower():
                        target_win = win
                        resolved_title = wt
                        break
            if target_win is None:
                active = self.get_active_window()
                if active and active.hwnd:
                    target_win = desk.window(handle=active.hwnd)
                    resolved_title = active.title
            if target_win is None:
                return "", ""

            chunks: list[str] = []
            seen: set[str] = set()
            for w in target_win.descendants():
                try:
                    ei = w.element_info
                    if getattr(ei.element, "CurrentIsPassword", False):
                        continue
                    ctype = str(getattr(ei, "control_type", "") or "")
                    if ctype in ("Document", "Edit", "Text"):
                        txt = ""
                        try:
                            if hasattr(w, "iface_text") and w.iface_text:
                                txt = w.iface_text.DocumentRange.GetText(max_chars) or ""
                        except Exception:
                            pass
                        if not txt:
                            try:
                                if hasattr(w, "iface_value") and w.iface_value:
                                    txt = w.iface_value.CurrentValue or ""
                            except Exception:
                                pass
                        if not txt:
                            txt = str(getattr(ei, "name", "") or "")
                        txt = txt.strip()
                        if txt and txt not in seen:
                            seen.add(txt)
                            chunks.append(txt)
                            if sum(len(c) for c in chunks) >= max_chars:
                                break
                except Exception:
                    continue
            return "\n".join(chunks)[:max_chars], resolved_title
        except Exception as e:
            log.debug("extract_window_text failed: %s", e)
            return "", ""
        finally:
            _com_uninit(did_init)

    def interact(self, element: UIElement, action: str, text: str = "") -> tuple[bool, str]:
        w = element._wrapper
        if w is None:
            return False, "No live UIA wrapper for element."
        did_init = _com_init()
        try:
            act = action.lower()
            if act == "focus":
                w.set_focus()
                return True, "Focused via UIA set_focus()."
            if act == "click":
                if "Invoke" in element.supported_patterns:
                    w.invoke()
                    return True, "Clicked via UIA invoke()."
                if "Toggle" in element.supported_patterns:
                    w.toggle()
                    return True, "Toggled via UIA toggle()."
                if "Select" in element.supported_patterns:
                    w.select()
                    return True, "Selected via UIA select()."
                if "ExpandCollapse" in element.supported_patterns:
                    w.expand()
                    return True, "Expanded via UIA expand()."
                return False, "No native invoke/toggle/select pattern available."
            if act == "toggle":
                if "Toggle" in element.supported_patterns:
                    w.toggle()
                    return True, "Toggled via UIA toggle()."
                return False, "Element does not support Toggle."
            if act == "select":
                if "Select" in element.supported_patterns:
                    w.select()
                    return True, "Selected via UIA select()."
                if "ExpandCollapse" in element.supported_patterns:
                    w.expand()
                    return True, "Expanded via UIA expand()."
                return False, "Element does not support Select."
            if act == "type":
                w.set_focus()
                if "Value" in element.supported_patterns and hasattr(w, "set_edit_text"):
                    w.set_edit_text(text)
                    return True, "Set text via UIA set_edit_text()."
                return False, "Element does not support Value pattern."
            return False, f"Unsupported native action '{action}'."
        except Exception as e:
            return False, f"UIA {action} failed: {e}"
        finally:
            _com_uninit(did_init)
