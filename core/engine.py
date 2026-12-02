"""Engine interface: the AssistantApp only ever talks to this."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import AsyncIterator, Callable

from .events import Event


class Engine(ABC):
    @abstractmethod
    async def start(self) -> None: ...

    @abstractmethod
    async def stop(self) -> None: ...

    @abstractmethod
    def receive(self) -> AsyncIterator[Event]:
        """Async generator of normalized events."""

    @abstractmethod
    async def send_tool_response(self, call_id: str, name: str, result: str) -> None:
        """Record a tool result; once all calls of the round are answered the
        next LLM round is spawned as a background task (never blocks receive())."""

    @abstractmethod
    async def send_text(self, text: str) -> None: ...

    @abstractmethod
    async def speak(self, text: str, lang: str | None = None) -> None: ...

    # Optional / thread-safe controls --------------------------------------
    def set_ptt(self, active: bool) -> None: ...
    def interrupt(self, full: bool = False) -> None: ...
    def set_mode(self, mode: str) -> None: ...
    def set_intercept(self, fn: Callable[[str], bool] | None) -> None: ...
    async def summarize_session(self) -> str: return ""
    def get_levels(self) -> tuple[float, float]: return (0.0, 0.0)
