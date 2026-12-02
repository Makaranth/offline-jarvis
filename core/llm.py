"""OpenAI-compatible chat client for a local server (Ollama / llama.cpp / vLLM / LM Studio)."""
from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass, field

import httpx


class LLMError(Exception):
    pass


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict


@dataclass
class LLMReply:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)


_THINK_RE = re.compile(r"<think>.*?</think>", re.S)
_THINK_OPEN_RE = re.compile(r"<think>.*$", re.S)
_THINK_CLOSE_RE = re.compile(r"^.*?</think>", re.S)
_TC_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)


def _parse_args(raw) -> dict:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            val = json.loads(raw)
            return val if isinstance(val, dict) else {}
        except json.JSONDecodeError:
            return {}
    return {}


def _text_tool_calls(text: str, known: set[str]) -> tuple[str, list[ToolCall]]:
    """Small models sometimes emit tool calls as text (<tool_call>{...}</tool_call> or bare JSON)."""
    calls: list[ToolCall] = []
    objs = []
    for m in _TC_RE.finditer(text):
        try:
            objs.append(json.loads(m.group(1)))
        except json.JSONDecodeError:
            pass
    cleaned = _TC_RE.sub("", text).strip()
    if not objs and cleaned.startswith("{") and cleaned.endswith("}"):
        try:
            objs.append(json.loads(cleaned))
            cleaned = ""
        except json.JSONDecodeError:
            pass
    for o in objs:
        if isinstance(o, dict) and o.get("name") in known:
            args = _parse_args(o.get("arguments", o.get("parameters", {})))
            calls.append(ToolCall(f"call_{uuid.uuid4().hex[:8]}", o["name"], args))
    return cleaned, calls


class LLMClient:
    def __init__(self, cfg):
        self.cfg = cfg
        self._client: httpx.AsyncClient | None = None

    def _ensure(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                base_url=self.cfg.llm_base_url.rstrip("/") + "/",
                timeout=httpx.Timeout(self.cfg.llm_timeout, connect=5.0),
                headers={"Authorization": f"Bearer {self.cfg.llm_api_key}"},
            )
        return self._client

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def chat(self, messages: list[dict], tools: list[dict] | None = None) -> LLMReply:
        payload = {"model": self.cfg.llm_model, "messages": messages,
                   "temperature": self.cfg.llm_temperature, "stream": False, "max_tokens": self.cfg.llm_max_tokens}
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        try:
            r = await self._ensure().post("chat/completions", json=payload)
        except httpx.ConnectError:
            raise LLMError("I can't reach the local language model. Is the server running?")
        except httpx.TimeoutException:
            raise LLMError("The language model took too long to answer.")
        except httpx.HTTPError as e:
            raise LLMError(f"Language model connection problem: {e}")
        if r.status_code != 200:
            raise LLMError(f"Language model server error {r.status_code}: {r.text[:200]}")
        try:
            msg = r.json()["choices"][0]["message"]
        except Exception:
            raise LLMError("The language model returned an unexpected response.")

        text = msg.get("content") or ""
        text = _THINK_RE.sub("", text)
        text = _THINK_OPEN_RE.sub("", text)
        text = _THINK_CLOSE_RE.sub("", text).strip()

        calls: list[ToolCall] = []
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function") or {}
            if not fn.get("name"):
                continue
            calls.append(ToolCall(tc.get("id") or f"call_{uuid.uuid4().hex[:8]}",
                                  fn["name"], _parse_args(fn.get("arguments"))))
        if not calls and tools:
            known = {t["function"]["name"] for t in tools}
            text, calls = _text_tool_calls(text, known)
        text = _TC_RE.sub("", text).strip()
        return LLMReply(text=text, tool_calls=calls)
