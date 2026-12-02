"""Audio primitives: RMS, adaptive VAD, echo guard, mic capture, playback, resampling."""
from __future__ import annotations

import collections
import logging
import queue
import threading
import time
from math import gcd

import numpy as np

log = logging.getLogger("jarvis.audio")


def rms(frame: np.ndarray) -> float:
    if frame.size == 0:
        return 0.0
    x = frame.astype(np.float32)
    return float(np.sqrt(np.mean(x * x)))


def resample_int16(pcm: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out or pcm.size == 0:
        return pcm
    try:
        from scipy.signal import resample_poly
        g = gcd(sr_in, sr_out)
        out = resample_poly(pcm.astype(np.float32), sr_out // g, sr_in // g)
    except Exception:
        n = int(len(pcm) * sr_out / sr_in)
        out = np.interp(np.linspace(0, len(pcm) - 1, n), np.arange(len(pcm)), pcm.astype(np.float32))
    return np.clip(out, -32768, 32767).astype(np.int16)


class EchoGuard:
    """Mutes the mic while TTS is playing (plus a tail margin) so we never hear ourselves."""

    def __init__(self, tail_ms: int = 250):
        self.tail = tail_ms / 1000.0
        self.playing = False   # set by the player thread
        self.hold = False      # set by the engine while TTS work is queued/synthesizing
        self._until = 0.0

    def mark_playing(self, on: bool) -> None:
        self.playing = on
        if not on:
            self._until = time.monotonic() + self.tail

    def blocked(self) -> bool:
        return self.playing or self.hold or time.monotonic() < self._until


class AdaptiveVAD:
    """Energy VAD with a rolling noise floor.

    * speech starts when RMS > max(noise_floor * margin, min_abs) for `start_frames` frames
    * turn ends after `end_silence_ms` of silence (hysteresis on the stay-threshold)
    * bursts with < `min_speech_ms` of voiced audio (clicks) are discarded
    * turns are capped at `max_turn_s`
    """

    def __init__(self, frame_ms=20, margin=3.0, min_abs=350.0, end_silence_ms=700,
                 min_speech_ms=250, max_turn_s=30.0, preroll_ms=300, start_frames=3):
        self.frame_ms = frame_ms
        self.margin = margin
        self.min_abs = min_abs
        self.end_silence_ms = end_silence_ms
        self.min_speech_ms = min_speech_ms
        self.max_frames = int(max_turn_s * 1000 / frame_ms)
        self.preroll_frames = max(1, preroll_ms // frame_ms)
        self.start_frames = start_frames
        self.noise_floor = 100.0
        self.reset()

    def reset(self) -> None:
        self.speaking = False
        self._buf: list[np.ndarray] = []
        self._pre = collections.deque(maxlen=self.preroll_frames)
        self._voiced = 0
        self._silence = 0
        self._start_run = 0

    @property
    def start_threshold(self) -> float:
        return max(self.noise_floor * self.margin, self.min_abs)

    @property
    def stay_threshold(self) -> float:
        return self.start_threshold * 0.6

    def process(self, frame: np.ndarray):
        """Feed one frame. Returns a complete utterance (int16 array) or None."""
        level = rms(frame)
        if not self.speaking:
            self._pre.append(frame)
            if level > self.start_threshold:
                self._start_run += 1
                if self._start_run >= self.start_frames:
                    self.speaking = True
                    self._buf = list(self._pre)
                    self._voiced = self._start_run
                    self._silence = 0
                return None
            self._start_run = 0
            alpha = 0.1 if level < self.noise_floor else 0.02   # drop fast, rise slowly
            self.noise_floor = max(5.0, self.noise_floor + alpha * (level - self.noise_floor))
            return None

        self._buf.append(frame)
        if level > self.stay_threshold:
            self._voiced += 1
            self._silence = 0
        else:
            self._silence += 1
        if self._silence * self.frame_ms >= self.end_silence_ms or len(self._buf) >= self.max_frames:
            return self._finish()
        return None

    def _finish(self):
        voiced_ms = self._voiced * self.frame_ms
        buf = self._buf
        trim = max(0, self._silence - 10)          # keep ~200 ms of trailing silence
        if trim:
            buf = buf[: len(buf) - trim]
        self.reset()
        if voiced_ms < self.min_speech_ms:
            return None                             # click / cough
        return np.concatenate(buf)


class MicCapture:
    def __init__(self, sr: int, frame_samples: int, push):
        self.sr, self.frame_samples, self.push = sr, frame_samples, push
        self.stream = None

    def start(self) -> None:
        import sounddevice as sd
        self.stream = sd.InputStream(samplerate=self.sr, channels=1, dtype="int16",
                                     blocksize=self.frame_samples, callback=self._cb)
        self.stream.start()

    def _cb(self, indata, frames, t, status) -> None:
        self.push(indata[:, 0].copy())

    def stop(self) -> None:
        if self.stream is not None:
            try:
                self.stream.stop(); self.stream.close()
            except Exception:
                pass


class AudioPlayer:
    """Plays ~50 ms int16 chunks on a dedicated thread. clear() drops queued audio and
    stops playback within one chunk (barge-in)."""

    def __init__(self, sr: int, guard: EchoGuard, on_chunk=None, on_state=None):
        self.sr, self.guard, self.on_chunk, self.on_state = sr, guard, on_chunk, on_state
        self._q: queue.Queue = queue.Queue()
        self._gen = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.level = 0.0

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="audio-out", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def enqueue(self, chunk: np.ndarray) -> None:
        self._q.put((self._gen, chunk))

    def clear(self) -> None:
        self._gen += 1
        try:
            while True:
                self._q.get_nowait(); self._q.task_done()
        except queue.Empty:
            pass

    def idle(self) -> bool:
        return self._q.unfinished_tasks == 0

    def _run(self) -> None:
        stream = None
        try:
            import sounddevice as sd
            stream = sd.OutputStream(samplerate=self.sr, channels=1, dtype="int16", latency="low")
            stream.start()
        except Exception as e:  # no audio device: keep draining so the pipeline never stalls
            log.error("Audio output unavailable: %s", e)
        speaking = False
        while not self._stop.is_set():
            try:
                gen, chunk = self._q.get(timeout=0.1)
            except queue.Empty:
                if speaking:
                    speaking = False
                    self.level = 0.0
                    self.guard.mark_playing(False)
                    if self.on_state:
                        self.on_state("idle")
                continue
            try:
                if gen != self._gen:
                    continue
                if not speaking:
                    speaking = True
                    self.guard.mark_playing(True)
                    if self.on_state:
                        self.on_state("speaking")
                self.level = rms(chunk)
                if self.on_chunk:
                    self.on_chunk(chunk)
                if stream is not None:
                    try:
                        stream.write(chunk.reshape(-1, 1))
                    except Exception as e:
                        log.warning("playback write failed: %s", e)
                else:
                    time.sleep(len(chunk) / self.sr)
            finally:
                self._q.task_done()
        if stream is not None:
            try:
                stream.stop(); stream.close()
            except Exception:
                pass
