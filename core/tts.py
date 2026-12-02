"""Local TTS: Piper neural voices (per detected language) with an OS TTS fallback.
Everything is converted to 24 kHz mono int16 and sliced into ~50 ms chunks by the engine."""
from __future__ import annotations

import logging
import os
import re
import tempfile
import threading
import wave
from pathlib import Path

import numpy as np

from .audio import resample_int16

log = logging.getLogger("jarvis.tts")

_SENT_RE = re.compile(r"(?<=[.!?\u0964])\s+")


def clean_for_speech(text: str) -> str:
    text = re.sub(r"```.*?```", " ", text, flags=re.S)
    text = re.sub(r"https?://\S+", " link ", text)
    text = re.sub(r"[*_`#>~|]+", "", text)
    text = re.sub(r"[\U00010000-\U0010ffff]", "", text)       # emoji
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def split_sentences(text: str) -> list[str]:
    parts = [p.strip() for p in _SENT_RE.split(text) if p.strip()]
    out, buf = [], ""
    for p in parts:                       # merge very short fragments ("Ok.") into the next one
        buf = f"{buf} {p}".strip()
        if len(buf) >= 25:
            out.append(buf); buf = ""
    if buf:
        out.append(buf)
    return out


class TextToSpeech:
    def __init__(self, cfg):
        self.cfg = cfg
        self._voices: dict[str, object] = {}
        self._warned: set[str] = set()
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    def synthesize(self, text: str, lang: str) -> np.ndarray:
        """Blocking. Returns int16 PCM at cfg.sample_rate_out (empty array on failure)."""
        pcm, sr = None, None
        backend = self.cfg.tts_backend
        path = self._voice_path(lang)
        if backend in ("auto", "piper") and path:
            try:
                pcm, sr = self._piper(path, text)
            except Exception as e:
                self._warn_once(f"piper:{path}", f"Piper failed ({e}); falling back to OS TTS")
        if pcm is None and backend in ("auto", "os"):
            try:
                pcm, sr = self._os_tts(text, lang)
            except Exception as e:
                self._warn_once("os", f"OS TTS failed ({e}); replies will be text-only")
        if pcm is None or pcm.size == 0:
            return np.zeros(0, dtype=np.int16)
        return resample_int16(pcm, sr, self.cfg.sample_rate_out)

    # ------------------------------------------------------------------
    def _warn_once(self, key: str, msg: str) -> None:
        if key not in self._warned:
            self._warned.add(key)
            log.warning(msg)

    def _voice_path(self, lang: str) -> str | None:
        base = (lang or self.cfg.default_language).split("-")[0].lower()
        name = self.cfg.piper_voices.get(base) or self.cfg.piper_voices.get(self.cfg.default_language)
        if not name:
            return None
        p = Path(name)
        if not p.is_absolute():
            p = Path(self.cfg.piper_dir) / name
        if p.exists():
            return str(p)
        self._warn_once(f"missing:{p}", f"Piper voice not found: {p} (run scripts/download_models.py)")
        return None

    def _piper(self, path: str, text: str):
        with self._lock:
            voice = self._voices.get(path)
            if voice is None:
                from piper import PiperVoice
                voice = PiperVoice.load(path)
                self._voices[path] = voice
            chunks = []
            if hasattr(voice, "synthesize_stream_raw"):             # piper-tts 1.2.x
                for b in voice.synthesize_stream_raw(text):
                    chunks.append(np.frombuffer(b, dtype=np.int16))
            else:                                                    # piper-tts >= 1.3
                for ch in voice.synthesize(text):
                    chunks.append(np.frombuffer(ch.audio_int16_bytes, dtype=np.int16))
            sr = int(voice.config.sample_rate)
        return (np.concatenate(chunks) if chunks else np.zeros(0, np.int16)), sr

    def _os_tts(self, text: str, lang: str):
        import pyttsx3
        try:                                        # Windows SAPI needs COM per thread
            import pythoncom
            pythoncom.CoInitialize()
        except Exception:
            pass
        fd, tmp = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        try:
            eng = pyttsx3.init()
            self._pick_os_voice(eng, lang)
            eng.setProperty("rate", self.cfg.os_tts_rate)
            eng.save_to_file(text, tmp)
            eng.runAndWait()
            try:
                eng.stop()
            except Exception:
                pass
            with wave.open(tmp, "rb") as w:
                sr, ch, sw = w.getframerate(), w.getnchannels(), w.getsampwidth()
                raw = w.readframes(w.getnframes())
            if sw != 2:
                raise RuntimeError(f"unsupported sample width {sw}")
            pcm = np.frombuffer(raw, dtype=np.int16)
            if ch > 1:
                pcm = pcm.reshape(-1, ch)[:, 0]
            return pcm.copy(), sr
        finally:
            try:
                os.remove(tmp)
            except OSError:
                pass

    @staticmethod
    def _pick_os_voice(eng, lang: str) -> None:
        base = (lang or "en").split("-")[0].lower()
        try:
            for v in eng.getProperty("voices"):
                langs = [(l.decode(errors="ignore") if isinstance(l, bytes) else str(l)).lower()
                         for l in (getattr(v, "languages", None) or [])]
                if base in str(v.id).lower() or any(base in l for l in langs):
                    eng.setProperty("voice", v.id)
                    return
        except Exception:
            pass
