"""Conservative exact command routing; unmatched requests go to the LLM."""
import re
import uuid
from .llm import ToolCall

APPS = {
    "chrome": "chrome", "google chrome": "chrome", "edge": "edge", "microsoft edge": "edge",
    "firefox": "firefox", "notepad": "notepad", "calculator": "calculator", "paint": "paint",
    "file explorer": "file explorer", "task manager": "task manager", "vs code": "vscode",
    "visual studio code": "vscode", "vscode": "vscode", "browser": "browser",
    "terminal": "terminal", "word": "word", "excel": "excel", "powerpoint": "powerpoint",
}

_NEGATIVE_PREFIX = re.compile(r"^(?:don't|do not|never|stop|cancel)\b")


def route(text):
    s = text.lower().strip().rstrip(".?!").strip()
    s = re.sub(r"^jarvis[, ]+", "", s)
    s = re.sub(r"^please +", "", s)
    s = re.sub(r" +please$", "", s)
    if _NEGATIVE_PREFIX.match(s):
        return None

    def call(name, args=None):
        return ToolCall("local_" + uuid.uuid4().hex, name, args or {})

    # --- Existing core commands ---
    if s in {"what time is it", "what is the time", "what's the time", "tell me the time", "current time",
             "what is the date", "what's the date", "what is today's date", "tell me the date"}:
        return call("get_time")
    if s in {"system status", "check system status", "show system status", "check battery level", "what is my battery level"}:
        return call("system_status")
    if s in {"what is the volume", "current volume", "check volume"}:
        return call("set_volume")
    m = re.fullmatch(r"(?:open|launch|start) (.+)", s)
    if m and m[1] in APPS:
        return call("open_app", {"name": APPS[m[1]]})
    m = re.fullmatch(r"(?:set |change )?(?:the )?volume to (\d{1,3})(?: ?(?:%|percent))?", s)
    if m and int(m[1]) <= 100:
        return call("set_volume", {"level": int(m[1])})
    m = re.fullmatch(r"(increase|decrease|raise|lower) (?:the )?volume by (\d{1,3})(?: ?(?:%|percent))?", s)
    if m and int(m[2]) <= 100:
        return call("set_volume", {"change": int(m[2]) * (1 if m[1] in {"increase", "raise"} else -1)})

    # --- Phase 3: Deterministic Vision & Computer Interaction routes ---
    if s in {"take a screenshot", "capture the screen", "capture screen", "screenshot"}:
        return call("capture_screen", {"mode": "full", "save": False})
    if s in {"capture my current window", "capture current window", "screenshot current window", "screenshot my current window"}:
        return call("capture_screen", {"mode": "active_window", "save": False})
    if s in {"save a screenshot to my desktop", "save screenshot to desktop", "save a screenshot", "save screenshot"}:
        return call("capture_screen", {"mode": "full", "save": True})

    if s in {"read my screen", "read the screen", "read the text in the current window", "read current window", "read that", "read it"}:
        return call("read_screen", {"mode": "active_window"})
    m = re.fullmatch(r"read (?:what(?:'s| is) in |the )?(notepad|terminal|chrome|edge|firefox|vs ?code|word)", s)
    if m:
        return call("read_screen", {"mode": "active_window", "window_title": m[1].replace("vs code", "visual studio code")})
    m = re.fullmatch(r"find (?:the )?(?:word|text) ([a-z0-9 _.-]{1,40})", s)
    if m and " and " not in m[1]:
        return call("read_screen", {"query": m[1].strip(), "mode": "full"})

    if s in {"tell me what is currently on my screen", "what is on my screen", "what's on my screen", "describe my screen"}:
        return call("describe_screen", {"mode": "full"})

    if s in {"scroll down", "scroll down please"}:
        return call("click_element", {"action": "scroll", "direction": "down", "amount": 4})
    if s in {"scroll up", "scroll up please"}:
        return call("click_element", {"action": "scroll", "direction": "up", "amount": 4})

    m = re.fullmatch(r"click (?:the )?([a-z0-9 _.-]{1,40}) (button|tab|menu|checkbox)", s)
    if m and " and " not in m[1]:
        return call("click_element", {"query": m[1].strip(), "control_type": m[2]})

    if s in {"tell me which buttons are available", "list buttons", "what buttons are available", "list ui elements"}:
        return call("list_ui_elements", {"control_type": "button"})

    if s in {"what is this error", "explain the error on my screen", "read the terminal error",
             "tell me what this error says", "why is my code not running"}:
        return call("screen_debug", {"question": s})

    if s in {"open the camera", "open camera", "start camera"}:
        return call("camera_control", {"action": "open"})
    if s in {"close the camera", "close camera", "stop camera"}:
        return call("camera_control", {"action": "close"})
    if s in {"take a photo", "take photo", "capture a photo"}:
        return call("camera_capture", {"mode": "photo"})
    if s in {"describe what the camera sees", "what does the camera see"}:
        return call("camera_describe", {})
    if s in {"read the text in front of the camera", "read camera text"}:
        return call("camera_capture", {"mode": "ocr"})

    return None
