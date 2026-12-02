"""AssistantApp: consumes normalized Engine events and runs the tool pipeline:
   tool_call -> LoopGuard -> ConfirmGate (inside destructive tools) -> registry dispatch -> UndoStack."""
from __future__ import annotations

import asyncio
import json
import logging
import platform
from datetime import datetime
from pathlib import Path

from . import events as ev
from .pipeline_engine import PipelineEngine
from .registry import ToolRegistry
from .safety import ConfirmGate, LoopGuard, UndoStack, normalize, parse_yes_no
from .viseme import analyze
from .vision import VisionService

log = logging.getLogger("jarvis.app")

_STOP_WORDS = {"stop", "stop talking", "be quiet", "quiet", "shut up", "enough", "cancel", "never mind", "nevermind"}
_UNDO_WORDS = {"undo", "undo that", "undo it", "undo last", "undo the last thing", "undo the last action"}


class NullUI:
    def post(self, kind: str, payload=None) -> None:
        pass


class AssistantApp:
    def __init__(self, cfg, registry: ToolRegistry, memory, engine_factory=PipelineEngine):
        self.cfg, self.registry, self.memory = cfg, registry, memory
        self.ui = NullUI()
        self.confirm_gate = ConfirmGate(cfg.confirm_timeout)
        self.undo_stack = UndoStack()
        self.loop_guard = LoopGuard(cfg.max_tool_rounds)
        self._schemas = registry.budget(cfg.max_tools, cfg.max_tool_chars)
        self._capabilities = registry.capabilities_text(self._schemas)
        self._loop: asyncio.AbstractEventLoop | None = None
        self._tool_lock: asyncio.Lock | None = None
        self._tool_tasks: set[asyncio.Task] = set()
        self._had_turns = False
        self.vision = VisionService(
            cfg,
            status_cb=lambda s: self.ui.post("vision_status", s),
            overlay_cb=lambda boxes: self.ui.post("vision_overlay", boxes),
        )
        self.context = {
            "confirm_gate": self.confirm_gate,
            "undo_stack": self.undo_stack,
            "memory": memory,
            "registry": registry,
            "config": cfg,
            "speak": self.speak_threadsafe,
            "vision": self.vision,
        }
        self.confirm_gate.on_request = self._on_confirm_request
        self.confirm_gate.on_resolve = self._on_confirm_resolve
        self.engine = engine_factory(cfg, tools_fn=self.tool_schemas, system_fn=self.build_system_prompt)

    # ---- providers handed to the engine -------------------------------------
    def tool_schemas(self, query: str = "") -> list[dict]:
        if query:
            return self.registry.budget_for_query(query, self.cfg.max_tools, self.cfg.max_tool_chars)
        return self._schemas

    def build_system_prompt(self, lang: str) -> str:
        try:
            tpl = Path(self.cfg.prompt_path).read_text(encoding="utf-8")
        except OSError:
            tpl = "You are {assistant_name}, a concise offline voice assistant.\n{capabilities}\n{memory}"
        out = (tpl.replace("{assistant_name}", self.cfg.assistant_name)
                  .replace("{datetime}", datetime.now().strftime("%A, %d %B %Y, %I:%M %p"))
                  .replace("{os}", platform.system())
                  .replace("{language}", lang or self.cfg.default_language)
                  .replace("{capabilities}", self._capabilities)
                  .replace("{memory}", self.memory.format_for_prompt() or "(nothing saved yet)"))
        if self.cfg.llm_no_think:
            out += "\n/no_think"
        return out

    # ---- lifecycle -----------------------------------------------------------
    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    def attach_ui(self, ui) -> None:
        self.ui = ui

    async def run(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._tool_lock = asyncio.Lock()
        self.engine.set_intercept(self._intercept)
        await self.engine.start()
        self.ui.post("log", f"{self.cfg.assistant_name} online | mode={self.engine.mode} | "
                            f"model={self.cfg.llm_model} | tools={len(self._schemas)}/{len(self.registry.names())}")
        for err in self.registry.errors:
            self.ui.post("error", f"Skipped broken tool file: {err}")
        async for event in self.engine.receive():
            try:
                self._dispatch(event)
            except Exception:
                log.exception("event dispatch failed")

    async def shutdown(self) -> None:
        if self._had_turns:
            try:
                summary = await asyncio.wait_for(self.engine.summarize_session(), 25)
                if summary:
                    self.memory.add_summary(summary)
            except Exception as e:
                log.info("session summary skipped: %s", e)
        await self.engine.stop()

    def shutdown_sync(self, timeout: float = 40.0) -> None:
        if self._loop and self._loop.is_running():
            try:
                asyncio.run_coroutine_threadsafe(self.shutdown(), self._loop).result(timeout)
            except Exception:
                pass

    # ---- thread-safe facade for UIs -----------------------------------------
    def submit_text(self, text: str) -> None:
        if self._loop:
            asyncio.run_coroutine_threadsafe(self.engine.send_text(text), self._loop)

    def ptt(self, active: bool) -> None:
        self.engine.set_ptt(active)

    def confirm(self, approved: bool) -> None:
        self.confirm_gate.resolve(approved)

    def stop_speaking(self) -> None:
        self.engine.interrupt(full=True)

    def emergency_stop(self) -> None:
        self.vision.control.trigger_emergency_stop()
        self.vision.camera.stop_preview()
        self.engine.interrupt(full=True)
        self.ui.post("vision_status", "EMERGENCY STOP")
        self.ui.post("log", "Emergency stop triggered: visual control halted.")

    def set_mode(self, mode: str) -> None:
        self.engine.set_mode(mode)

    def speak_threadsafe(self, text: str) -> None:
        if self._loop:
            asyncio.run_coroutine_threadsafe(self.engine.speak(text), self._loop)

    # ---- event dispatch --------------------------------------------------------
    def _dispatch(self, e: ev.Event) -> None:
        d = e.data
        if e.type == ev.INPUT_TRANSCRIPT:
            if not d.get("intercepted"):
                self.vision.control.clear_emergency_stop()
                self.loop_guard.begin_turn()
                self._had_turns = True
            self.ui.post("user", d.get("text", ""))
        elif e.type == ev.OUTPUT_TRANSCRIPT:
            self.ui.post("assistant", d.get("text", ""))
        elif e.type == ev.TOOL_CALL:
            t = asyncio.create_task(self._run_tool(d))
            self._tool_tasks.add(t)
            t.add_done_callback(self._tool_tasks.discard)
        elif e.type == ev.AUDIO_CHUNK:
            self.ui.post("viseme", analyze(d["pcm"], d.get("sr", 24000)))
        elif e.type == ev.STATE:
            self.ui.post("state", d.get("state"))
            if d.get("state") != "speaking":
                self.ui.post("viseme", (0.0, "rest"))
        elif e.type == ev.ERROR:
            self.ui.post("error", d.get("text", ""))
        elif e.type == ev.LOG:
            self.ui.post("log", d.get("text", ""))

    async def _run_tool(self, call: dict) -> None:
        cid, name, args, rnd = call["id"], call["name"], call.get("args") or {}, call.get("round", 1)
        async with self._tool_lock:                     # serialize: makes the duplicate cache race-free
            verdict, cached = self.loop_guard.check(rnd, name, args)
            if verdict == "limit":
                result = "Tool-call limit reached for this request. Answer the user now with what you have."
            elif verdict == "duplicate":
                result = f"(same call already made this turn; reusing result) {cached}"
            else:
                self.ui.post("tool", f"{name}({json.dumps(args, ensure_ascii=False)})")
                result = await self.registry.execute(name, args, self.context, self.cfg.tool_timeout)
                self.loop_guard.store(name, args, result)
                self.ui.post("tool_result", result[:300])
        await self.engine.send_tool_response(cid, name, result)

    # ---- voice interception (confirm answers, stop, undo) -----------------------
    def _intercept(self, text: str) -> bool:
        if self.confirm_gate.pending:
            answer = parse_yes_no(text)
            if answer is None:                          # something else: deny and treat as new request
                self.confirm_gate.resolve(False)
                return False
            self.confirm_gate.resolve(answer)
            return True
        n = normalize(text)
        if n in _STOP_WORDS:
            self.vision.control.trigger_emergency_stop()
            self.engine.interrupt(full=True)
            return True
        if n in _UNDO_WORDS:
            msg = self.undo_stack.undo()
            asyncio.get_running_loop().create_task(self.engine.speak(msg))
            return True
        return False

    def _on_confirm_request(self, title: str, detail: str) -> None:     # worker thread
        self.ui.post("confirm", (title, detail))
        self.speak_threadsafe(f"{title} Say yes or no.")

    def _on_confirm_resolve(self, approved: bool, timed_out: bool) -> None:
        self.ui.post("confirm_done", approved)
        self.ui.post("log", "Confirmed." if approved else ("Confirmation timed out." if timed_out else "Declined."))
