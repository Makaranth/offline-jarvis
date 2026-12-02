"""Local speech-to-text with faster-whisper. Takes raw 16 kHz PCM, no ffmpeg / temp files."""
from __future__ import annotations

import logging
import threading

import numpy as np

log = logging.getLogger("jarvis.stt")


class SpeechToText:
    def __init__(self, cfg):
        self.cfg = cfg
        self._model = None
        self._lock = threading.Lock()

    def load(self) -> None:
        with self._lock:
            if self._model is not None:
                return
            from faster_whisper import WhisperModel
            log.info("Loading faster-whisper '%s' (%s/%s)...", self.cfg.stt_model,
                     self.cfg.stt_device, self.cfg.stt_compute)
            try:
                self._model = WhisperModel(self.cfg.stt_model, device=self.cfg.stt_device,
                                           compute_type=self.cfg.stt_compute, download_root=self.cfg.stt_model_dir)
            except (RuntimeError, ValueError, OSError):
                if self.cfg.stt_device == "cpu":
                    raise
                log.warning("GPU speech recognition unavailable; using CPU INT8")
                self._model = WhisperModel(self.cfg.stt_model, device="cpu", compute_type="int8", download_root=self.cfg.stt_model_dir)

    def transcribe(self, pcm_int16: np.ndarray, language: str | None = None) -> tuple[str, str]:
        """Blocking - always call from a worker thread. Returns (text, detected_language)."""
        self.load()
        audio = pcm_int16.astype(np.float32) / 32768.0
        segments, info = self._model.transcribe(
            audio,
            language=language or self.cfg.stt_language,
            beam_size=self.cfg.stt_beam,
            vad_filter=False,                    # our own VAD already segmented the audio
            condition_on_previous_text=False,
            temperature=0.0,
        )
        parts = []
        for seg in segments:
            # drop typical Whisper hallucinations on near-silence
            if seg.no_speech_prob > 0.6 and seg.avg_logprob < -1.0:
                continue
            parts.append(seg.text.strip())
        return " ".join(p for p in parts if p).strip(), (info.language or self.cfg.default_language)
