"""Confirm gate (destructive ops), undo stack (reversible ops), loop guard, yes/no parsing."""
from __future__ import annotations

import asyncio
import collections
import json
import logging
import re
import threading
from typing import Callable

log = logging.getLogger("jarvis.safety")


def normalize(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s']", " ", text.lower()).split())


_YES = {"yes", "yeah", "yep", "yup", "sure", "confirm", "confirmed", "ok", "okay", "affirmative",
        "correct", "proceed", "do it", "go ahead", "please do", "haan", "ha", "हाँ", "हां", "ஆம்", "ஆமா"}
_NO = {"no", "nope", "nah", "cancel", "negative", "abort", "stop", "don't", "dont", "do not",
       "never mind", "nevermind", "nahi", "नहीं", "இல்லை", "வேண்டாம்"}


def parse_yes_no(text: str) -> bool | None:
    """True / False for a short yes/no answer, None if it isn't one."""
    n = normalize(text)
    if not n or len(n.split()) > 4:
        return None
    for phrases, value in ((_NO, False), (_YES, True)):
        for p in phrases:
            if n == p or n.startswith(p + " "):
                return value
    return None


class ConfirmGate:
    """Destructive tools call request(); it blocks (worker thread) until the user says yes/no by
    voice or presses a button, or until the timeout (= denied)."""

    def __init__(self, timeout: float = 30.0):
        self.timeout = timeout
        self.pending: tuple[str, str] | None = None
        self.on_request: Callable[[str, str], None] | None = None
        self.on_resolve: Callable[[bool, bool], None] | None = None
        self._ev: threading.Event | None = None
        self._result = False
        self._serial = threading.Lock()

    def request(self, title: str, detail: str = "", timeout: float | None = None) -> bool:
        with self._serial:                         # one question at a time
            ev = threading.Event()
            self._ev, self._result = ev, False
            self.pending = (title, detail)
            try:
                if self.on_request:
                    self.on_request(title, detail)
            except Exception:
                log.exception("confirm on_request failed")
            answered = ev.wait(timeout or self.timeout)
            approved = self._result if answered else False
            self.pending = None
            try:
                if self.on_resolve:
                    self.on_resolve(approved, not answered)
            except Exception:
                log.exception("confirm on_resolve failed")
            return approved

    async def arequest(self, title: str, detail: str = "", timeout: float | None = None) -> bool:
        return await asyncio.get_running_loop().run_in_executor(None, self.request, title, detail, timeout)

    def resolve(self, approved: bool) -> None:
        if self.pending and self._ev:
            self._result = bool(approved)
            self._ev.set()


class UndoStack:
    def __init__(self, maxlen: int = 20):
        self._items: collections.deque = collections.deque(maxlen=maxlen)
        self._lock = threading.Lock()

    def push(self, label: str, fn: Callable[[], object]) -> None:
        with self._lock:
            self._items.append((label, fn))

    def undo(self) -> str:
        with self._lock:
            if not self._items:
                return "There is nothing to undo."
            label, fn = self._items.pop()
        try:
            fn()
            return f"Undone: {label}."
        except Exception as e:
            return f"I couldn't undo '{label}': {e}"

    def __len__(self) -> int:
        return len(self._items)

    def labels(self) -> list[str]:
        return [l for l, _ in self._items]


class LoopGuard:
    """Per user turn: cap tool rounds and return cached results for identical (name, args) repeats."""

    def __init__(self, max_rounds: int = 4):
        self.max_rounds = max_rounds
        self._cache: dict[str, str] = {}

    def begin_turn(self) -> None:
        self._cache.clear()

    @staticmethod
    def _key(name: str, args: dict) -> str:
        try:
            return name + json.dumps(args, sort_keys=True, default=str)
        except TypeError:
            return name + repr(args)

    def check(self, round_no: int, name: str, args: dict) -> tuple[str, str | None]:
        if round_no > self.max_rounds:
            return "limit", None
        k = self._key(name, args)
        if k in self._cache:
            return "duplicate", self._cache[k]
        return "ok", None

    def store(self, name: str, args: dict, result: str) -> None:
        self._cache[self._key(name, args)] = result
