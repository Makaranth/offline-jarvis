"""Headless console UI (also used for --no-ui / --no-audio testing)."""
from __future__ import annotations

import threading

_PREFIX = {"user": "you  > ", "assistant": "bot  > ", "tool": "tool > ", "tool_result": "      = ",
           "log": "info > ", "error": "ERR  > ", "confirm": "CONFIRM > "}


class ConsoleUI:
    def __init__(self, show_state: bool = False):
        self._lock = threading.Lock()
        self.show_state = show_state

    def post(self, kind: str, payload=None) -> None:
        if kind == "state":
            if not self.show_state:
                return
            text = f"[{payload}]"
        elif kind in ("viseme", "confirm_done"):
            return
        elif kind == "confirm":
            text = f"{payload[0]} ({payload[1]}) -- say or type yes/no"
        else:
            text = str(payload)
        with self._lock:
            print(_PREFIX.get(kind, "      ") + text, flush=True)
