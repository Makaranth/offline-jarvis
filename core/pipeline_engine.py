"""PipelineEngine: mic -> EchoGuard/Wake/PTT -> VAD -> STT -> LLM <-> tools -> TTS -> speaker."""
from __future__ import annotations

import asyncio
import difflib
import functools
import json
import logging
import re
import time
import uuid
from typing import AsyncIterator, Callable

import numpy as np

from .audio import AdaptiveVAD, AudioPlayer, EchoGuard, MicCapture, rms
from .engine import Engine
from .events import (AUDIO_CHUNK, ERROR, INPUT_TRANSCRIPT, LOG, OUTPUT_TRANSCRIPT, STATE,
                     TOOL_CALL, TURN_COMPLETE, Event)
from .llm import LLMClient, LLMError
from .stt import SpeechToText
from .tts import TextToSpeech, clean_for_speech, split_sentences

log = logging.getLogger("jarvis.engine")

_FILLERS = {"hey", "ok", "okay", "hi", "hello", "yo"}


class WakeGate:
    """Local wake-word gate: fuzzy-matches the first words of a (cheaply) transcribed utterance."""

    def __init__(self, words: list[str], timeout_s: float):
        self.words = [w.lower().strip() for w in words if w.strip()]
        self.timeout_s = timeout_s
        self.awake = False
        self.last = time.monotonic()

    def touch(self) -> None:
        self.last = time.monotonic()

    def wake(self) -> None:
        self.awake = True
        self.touch()

    def sleep(self) -> None:
        self.awake = False

    def expired(self) -> bool:
        return self.awake and (time.monotonic() - self.last) > self.timeout_s

    def match(self, text: str) -> str | None:
        """If the text starts with the wake word return the remainder, else None."""
        spans = [(m.group().lower(), m.end()) for m in re.finditer(r"[\w']+", text)]
        if not spans:
            return None
        for phrase in self.words:
            n = len(phrase.split())
            for off in (0, 1):
                if off == 1 and spans[0][0] not in _FILLERS:
                    continue
                seg = spans[off: off + n]
                if len(seg) < n:
                    continue
                cand = " ".join(w for w, _ in seg)
                if difflib.SequenceMatcher(None, cand, phrase).ratio() >= 0.8:
                    return text[seg[-1][1]:].lstrip(" ,.!?:;-")
        return None


class PipelineEngine(Engine):
    def __init__(self, cfg, tools_fn: Callable[[], list[dict]], system_fn: Callable[[str], str]):
        self.cfg = cfg
        self.tools_fn = tools_fn
        self.system_fn = system_fn
        self.llm = LLMClient(cfg)
        self.stt = SpeechToText(cfg)
        self.tts = TextToSpeech(cfg)
        self.guard = EchoGuard(cfg.echo_tail_ms)
        self.vad = AdaptiveVAD(cfg.frame_ms, cfg.vad_margin, cfg.vad_min_abs, cfg.vad_end_silence_ms,
                               cfg.vad_min_speech_ms, cfg.vad_max_turn_s)
        self.player: AudioPlayer | None = None
        self.mic: MicCapture | None = None
        self.mode = cfg.input_mode
        self._wake = WakeGate(cfg.wake_words, cfg.wake_timeout_s)
        self.history: list[dict] = []
        self.last_lang = cfg.default_language
        # turn state
        self._turn_id = 0
        self._round = 0
        self._direct = False
        self._pending: set[str] = set()
        self._call_order: list[tuple[str, str]] = []
        self._results: dict[str, str] = {}
        self._gen_task: asyncio.Task | None = None
        self._intercept: Callable[[str], bool] | None = None
        # tts state
        self._tts_gen = 0
        self._tts_busy = False
        # mic state
        self._ptt = False
        self._ptt_active = False
        self._ptt_buf: list[np.ndarray] = []
        self._transcribing = False
        self._in_level = 0.0
        self._state = ""
        self._tasks: list[asyncio.Task] = []
        self._loop: asyncio.AbstractEventLoop | None = None

    # ====================================================================
    # Engine interface
    # ====================================================================
    async def start(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._events: asyncio.Queue = asyncio.Queue()
        self._frames: asyncio.Queue = asyncio.Queue(maxsize=400)
        self._utts: asyncio.Queue = asyncio.Queue(maxsize=4)
        self._tts_q: asyncio.Queue = asyncio.Queue()
        if self.mode == "wake":
            self._wake.sleep()
        self._tasks.append(asyncio.create_task(self._tts_worker()))
        if self.cfg.audio_enabled:
            sr_out = self.cfg.sample_rate_out
            self.player = AudioPlayer(sr_out, self.guard, on_chunk=self._on_player_chunk,
                                      on_state=self._on_player_state)
            self.player.start()
            fs = int(self.cfg.sample_rate_in * self.cfg.frame_ms / 1000)
            self.mic = MicCapture(self.cfg.sample_rate_in, fs, self._push_frame)
            try:
                self.mic.start()
            except Exception as e:
                self._emit(ERROR, text=f"Microphone unavailable: {e}")
            self._tasks += [asyncio.create_task(self._mic_loop()),
                            asyncio.create_task(self._stt_worker()),
                            asyncio.create_task(self._sleep_watchdog()),
                            asyncio.create_task(self._warm_stt())]
        self._refresh_state(force=True)

    async def stop(self) -> None:
        for t in self._tasks:
            t.cancel()
        self._cancel_generation()
        if self.mic:
            self.mic.stop()
        if self.player:
            self.player.clear(); self.player.stop()
        await self.llm.aclose()
        self._events.put_nowait(None)

    async def receive(self) -> AsyncIterator[Event]:
        while True:
            ev = await self._events.get()
            if ev is None:
                return
            yield ev

    async def send_text(self, text: str) -> None:
        text = (text or "").strip()
        if not text:
            return
        if self.mode == "wake":
            self._wake.wake()
        await self.submit_user_text(text, self.cfg.default_language)

    async def send_tool_response(self, call_id: str, name: str, result: str) -> None:
        if call_id not in self._pending:
            return                                   # stale: that turn was cancelled/interrupted
        self._pending.discard(call_id)
        self._results[call_id] = result
        if self._pending:
            return
        if self._direct:
            self._direct = False
            # Keep ordinary user/assistant history for local-only turns.
            if self.history and self.history[-1].get("tool_calls"):
                self.history.pop()
            self.history.append({"role": "assistant", "content": result})
            self._call_order, self._results = [], {}
            await self.speak(result, self.last_lang)
            self._emit(TURN_COMPLETE, ok=not result.startswith("Error:"))
            return
        for cid, cname in self._call_order:          # append results in call order
            self.history.append({"role": "tool", "tool_call_id": cid, "name": cname,
                                 "content": self._results.get(cid, "")})
        self._call_order, self._results = [], {}
        self._spawn_generation()                     # background task - never blocks receive()

    async def speak(self, text: str, lang: str | None = None) -> None:
        text = (text or "").strip()
        if not text:
            return
        self._emit(OUTPUT_TRANSCRIPT, text=text)
        if not self.cfg.audio_enabled:
            return
        self.guard.hold = True
        self._tts_q.put_nowait((text, lang or self.last_lang, self._tts_gen))
        self._refresh_state()

    # ---- thread-safe controls ---------------------------------------------
    def set_ptt(self, active: bool) -> None:
        self._ptt = bool(active)
        if active and self._loop:
            self.interrupt()

    def interrupt(self, full: bool = False) -> None:
        if self._loop:
            self._loop.call_soon_threadsafe(self._interrupt_sync, full)

    def set_mode(self, mode: str) -> None:
        if mode not in ("vad", "ptt", "wake") or not self._loop:
            return
        def _apply():
            self.mode = mode
            if mode == "wake":
                self._wake.sleep()
            self._emit(LOG, text=f"Input mode: {mode}")
            self._refresh_state()
        self._loop.call_soon_threadsafe(_apply)

    def set_intercept(self, fn) -> None:
        self._intercept = fn

    def get_levels(self) -> tuple[float, float]:
        return self._in_level, (self.player.level if self.player else 0.0)

    async def summarize_session(self) -> str:
        if sum(1 for m in self.history if m["role"] == "user") < 2:
            return ""
        convo = "\n".join(f"{m['role']}: {m['content']}" for m in self.history
                          if m["role"] in ("user", "assistant") and m.get("content"))[-6000:]
        reply = await self.llm.chat([
            {"role": "system", "content": "Summarize this conversation in at most two short sentences: "
                                          "durable facts about the user and what was done. No preamble."},
            {"role": "user", "content": convo}])
        return reply.text.strip()[:400]

    # ====================================================================
    # events / state
    # ====================================================================
    def _emit(self, type_: str, **data) -> None:
        self._events.put_nowait(Event(type_, data))

    def _emit_ts(self, type_: str, **data) -> None:
        if self._loop:
            self._loop.call_soon_threadsafe(functools.partial(self._emit, type_, **data))

    def _compute_state(self) -> str:
        if self.player and (self.guard.playing or self.guard.hold):
            return "speaking"
        asleep = self.mode == "wake" and not self._wake.awake
        busy = (self._gen_task is not None and not self._gen_task.done()) or bool(self._pending)
        if busy or (self._transcribing and not asleep):
            return "thinking"
        return "sleeping" if asleep else "listening"

    def _refresh_state(self, force: bool = False) -> None:
        s = self._compute_state()
        if s != self._state or force:
            self._state = s
            self._emit(STATE, state=s)

    # ---- player callbacks (player thread) ------------------------------
    def _on_player_chunk(self, chunk: np.ndarray) -> None:
        self._emit_ts(AUDIO_CHUNK, pcm=chunk, sr=self.cfg.sample_rate_out)

    def _on_player_state(self, state: str) -> None:
        if self._loop:
            self._loop.call_soon_threadsafe(self._after_player_state)

    def _after_player_state(self) -> None:
        self._release_hold_if_idle()
        if self.mode == "wake":
            self._wake.touch()
        self._refresh_state()

    def _release_hold_if_idle(self) -> None:
        if self._tts_q.qsize() == 0 and not self._tts_busy and (self.player is None or self.player.idle()):
            self.guard.hold = False

    # ====================================================================
    # microphone -> utterances
    # ====================================================================
    def _push_frame(self, frame: np.ndarray) -> None:       # audio thread
        if self._loop:
            self._loop.call_soon_threadsafe(self._enqueue_frame, frame)

    def _enqueue_frame(self, frame: np.ndarray) -> None:
        try:
            self._frames.put_nowait(frame)
        except asyncio.QueueFull:
            pass

    async def _warm_stt(self) -> None:
        try:
            await asyncio.get_running_loop().run_in_executor(None, self.stt.load)
            self._emit(LOG, text="Speech recognition ready.")
        except Exception as e:
            self._emit(ERROR, text=f"Could not load Whisper: {e}")

    async def _mic_loop(self) -> None:
        barge_run = 0
        max_ptt = int(30000 / self.cfg.frame_ms)
        while True:
            frame = await self._frames.get()
            level = rms(frame)
            self._in_level = 0.7 * self._in_level + 0.3 * level

            if self._ptt:                                   # push-to-talk overrides everything
                if not self._ptt_active:
                    self._ptt_active, self._ptt_buf = True, []
                    self.vad.reset()
                if len(self._ptt_buf) < max_ptt:
                    self._ptt_buf.append(frame)
                continue
            if self._ptt_active:
                self._ptt_active = False
                buf, self._ptt_buf = self._ptt_buf, []
                if len(buf) * self.cfg.frame_ms >= self.cfg.vad_min_speech_ms:
                    self._submit_audio(np.concatenate(buf), force=True)
            if self.mode == "ptt":
                continue

            if self.guard.blocked():                        # echo guard: never hear ourselves
                self.vad.reset()
                if (self.cfg.barge_in_voice and self.guard.playing
                        and level > max(self.vad.noise_floor * 8, 2500.0)):
                    barge_run += 1
                    if barge_run >= 5:
                        barge_run = 0
                        self._interrupt_sync(False)
                else:
                    barge_run = 0
                continue
            barge_run = 0
            utt = self.vad.process(frame)
            if utt is not None:
                self._submit_audio(utt)

    def _submit_audio(self, pcm: np.ndarray, force: bool = False) -> None:
        if (not force and self.mode == "wake" and not self._wake.awake
                and len(pcm) / self.cfg.sample_rate_in > self.cfg.wake_max_utt_s):
            return
        if self._utts.full():
            try:
                self._utts.get_nowait()
            except asyncio.QueueEmpty:
                pass
        self._utts.put_nowait((pcm, force))

    async def _stt_worker(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            pcm, force = await self._utts.get()
            self._transcribing = True
            self._refresh_state()
            try:
                text, lang = await loop.run_in_executor(None, self.stt.transcribe, pcm)
                if text:
                    await self._handle_transcript(text, lang, force)
            except asyncio.CancelledError:
                raise
            except Exception as e:
                self._emit(ERROR, text=f"Speech recognition failed: {e}")
            finally:
                self._transcribing = False
                self._refresh_state()

    async def _sleep_watchdog(self) -> None:
        while True:
            await asyncio.sleep(2.0)
            if self.mode == "wake" and self._wake.expired() and self._compute_state() == "listening":
                self._wake.sleep()
                self._emit(LOG, text=f"Sleeping after {int(self.cfg.wake_timeout_s)}s of inactivity.")
                self._refresh_state()

    # ====================================================================
    # transcript -> turn
    # ====================================================================
    async def _handle_transcript(self, text: str, lang: str, force: bool = False) -> None:
        text = text.strip()
        if not text:
            return
        if self.mode == "wake":
            rest = self._wake.match(text)
            if not self._wake.awake and not force:
                if rest is None:
                    return                                  # not for us
                self._wake.wake()
                self._emit(LOG, text="Wake word detected.")
                self._refresh_state()
                if len(rest.strip()) < 2:
                    await self.speak("Yes?", lang)
                    return
                text = rest
            else:
                self._wake.wake()
                if rest is not None:
                    if len(rest.strip()) < 2:
                        await self.speak("Yes?", lang)
                        return
                    text = rest
        await self.submit_user_text(text, lang)

    async def submit_user_text(self, text: str, lang: str) -> None:
        self.last_lang = lang or self.cfg.default_language
        try:
            if self._intercept and self._intercept(text):
                self._emit(INPUT_TRANSCRIPT, text=text, language=self.last_lang, intercepted=True)
                return
        except Exception:
            log.exception("intercept failed")
        await self._begin_turn(text)

    async def _begin_turn(self, text: str) -> None:
        self._interrupt_sync(full=True)                     # barge-in: stop speech + old generation
        self._turn_id += 1
        self._round = 0
        self._direct = False
        self._sanitize_history()
        self.history.append({"role": "user", "content": text})
        self._trim_history()
        self._emit(INPUT_TRANSCRIPT, text=text, language=self.last_lang)
        self._spawn_generation()

    # ---- history -----------------------------------------------------------
    def _sanitize_history(self) -> None:
        """Drop a trailing assistant tool_calls message whose results never arrived."""
        h = self.history
        for i in range(len(h) - 1, -1, -1):
            m = h[i]
            if m["role"] == "assistant" and m.get("tool_calls"):
                ids = {tc["id"] for tc in m["tool_calls"]}
                done = {x["tool_call_id"] for x in h[i + 1:] if x["role"] == "tool"}
                if not ids <= done:
                    del h[i:]
                break

    def _trim_history(self) -> None:
        h = self.history

        def size() -> int:
            n = 0
            for m in h:
                n += len(m.get("content") or "")
                for tc in m.get("tool_calls", []):
                    n += len(tc["function"]["arguments"])
            return n

        while size() > self.cfg.history_chars and sum(1 for m in h if m["role"] == "user") > 1:
            del h[0]
            while h and h[0]["role"] != "user":
                del h[0]

    # ---- generation ----------------------------------------------------------
    def _spawn_generation(self) -> None:
        self._gen_task = asyncio.create_task(self._generate(self._turn_id))
        self._gen_task.add_done_callback(lambda _t: self._refresh_state())
        self._refresh_state()

    def _cancel_generation(self) -> None:
        t = self._gen_task
        if t and not t.done() and t is not asyncio.current_task():
            t.cancel()
        self._pending.clear()
        self._call_order, self._results = [], {}

    async def _generate(self, turn_id: int) -> None:
        try:
            last_user = next((m.get("content", "") for m in reversed(self.history) if m.get("role") == "user"), "")
            if self._round >= self.cfg.max_tool_rounds:
                schemas = None
            else:
                try:
                    schemas = self.tools_fn(last_user)
                except TypeError:
                    schemas = self.tools_fn()
            messages = [{"role": "system", "content": self.system_fn(self.last_lang)}] + self.history
            from .router import route
            from .llm import LLMReply
            direct = route(self.history[-1]["content"]) if self.cfg.fast_router and self._round == 0 and schemas else None
            if direct and direct.name in {x["function"]["name"] for x in schemas}:
                self._direct = True
                reply = LLMReply(tool_calls=[direct])
            else:
                reply = await self.llm.chat(messages, schemas)
        except asyncio.CancelledError:
            raise
        except LLMError as e:
            if turn_id == self._turn_id:
                self._emit(ERROR, text=str(e))
                await self.speak(str(e))
                self._emit(TURN_COMPLETE, ok=False)
            return
        except Exception as e:
            log.exception("generation failed")
            if turn_id == self._turn_id:
                self._emit(ERROR, text=f"Unexpected error: {e}")
                self._emit(TURN_COMPLETE, ok=False)
            return
        if turn_id != self._turn_id:
            return

        if reply.tool_calls and schemas:
            calls = reply.tool_calls[:4]
            self._round += 1
            self.history.append({
                "role": "assistant", "content": reply.text or "",
                "tool_calls": [{"id": c.id, "type": "function",
                                "function": {"name": c.name, "arguments": json.dumps(c.arguments)}}
                               for c in calls]})
            self._pending = {c.id for c in calls}
            self._call_order = [(c.id, c.name) for c in calls]
            self._results = {}
            for c in calls:
                self._emit(TOOL_CALL, id=c.id, name=c.name, args=c.arguments,
                           round=self._round, turn_id=turn_id)
            return

        text = reply.text or "I could not determine the result of that request."
        self.history.append({"role": "assistant", "content": text})
        await self.speak(text, self.last_lang)
        if self.cfg.audio_enabled:
            await self._tts_q.join()
            while self.player and not self.player.idle():
                await asyncio.sleep(0.05)
        self._emit(TURN_COMPLETE, ok=True)

    # ====================================================================
    # TTS pipeline
    # ====================================================================
    async def _tts_worker(self) -> None:
        loop = asyncio.get_running_loop()
        chunk_n = int(self.cfg.sample_rate_out * self.cfg.chunk_ms / 1000)
        while True:
            text, lang, gen = await self._tts_q.get()
            self._tts_busy = True
            try:
                if gen != self._tts_gen:
                    continue
                for sent in split_sentences(clean_for_speech(text)):
                    if gen != self._tts_gen:
                        break
                    pcm = await loop.run_in_executor(None, self.tts.synthesize, sent, lang)
                    if gen != self._tts_gen:
                        break
                    for i in range(0, len(pcm), chunk_n):          # ~50 ms slices => 50 ms barge-in
                        self.player.enqueue(pcm[i:i + chunk_n])
            except asyncio.CancelledError:
                raise
            except Exception as e:
                self._emit(ERROR, text=f"TTS failed: {e}")
            finally:
                self._tts_busy = False
                self._tts_q.task_done()
                self._release_hold_if_idle()
                self._refresh_state()

    def _interrupt_sync(self, full: bool = False) -> None:
        self._tts_gen += 1
        try:
            while True:
                self._tts_q.get_nowait(); self._tts_q.task_done()
        except asyncio.QueueEmpty:
            pass
        if self.player:
            self.player.clear()
        self.guard.hold = False
        if full:
            self._turn_id += 1                               # invalidates in-flight generation/tool results
            self._cancel_generation()
            self._sanitize_history()
        self._refresh_state()
