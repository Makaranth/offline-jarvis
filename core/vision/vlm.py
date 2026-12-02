"""Optional local multimodal vision model (Ollama) with VRAM resource management."""
from __future__ import annotations

import base64
import json
import logging
import threading
import time
from dataclasses import dataclass

import httpx
import numpy as np

log = logging.getLogger("jarvis.vision.vlm")


@dataclass
class VLMResponse:
    ok: bool
    text: str = ""
    data: dict | None = None
    model: str = ""
    latency_ms: float = 0.0
    error: str = ""


class ModelResourceManager:
    """Tracks local Ollama model availability and manages VRAM unloading between Qwen3 and VLM."""

    def __init__(self, cfg=None):
        self.cfg = cfg
        self._lock = threading.Lock()
        self._available_models: set[str] | None = None
        self._last_check: float = 0.0
        self._check_ttl_s: float = 10.0

    def base_url(self) -> str:
        url = getattr(self.cfg, "ollama_base_url", "http://127.0.0.1:11434") if self.cfg else "http://127.0.0.1:11434"
        return url.rstrip("/")

    def list_local_models(self, force: bool = False) -> set[str]:
        with self._lock:
            if not force and self._available_models is not None and (time.monotonic() - self._last_check) < self._check_ttl_s:
                return set(self._available_models)
        try:
            r = httpx.get(f"{self.base_url()}/api/tags", timeout=3.0)
            if r.status_code == 200:
                models = {m.get("name", "") for m in r.json().get("models", []) if m.get("name")}
                with self._lock:
                    self._available_models = models
                    self._last_check = time.monotonic()
                return models
        except Exception as e:
            log.debug("Ollama /api/tags check failed: %s", e)
        with self._lock:
            self._available_models = set()
            self._last_check = time.monotonic()
        return set()

    def has_model(self, model_name: str, force: bool = False) -> bool:
        if not model_name:
            return False
        models = self.list_local_models(force=force)
        if model_name in models:
            return True
        base = model_name.split(":")[0]
        return any(m == model_name or m.startswith(base + ":") for m in models)

    def unload_model(self, model_name: str) -> bool:
        if not model_name:
            return False
        try:
            r = httpx.post(
                f"{self.base_url()}/api/generate",
                json={"model": model_name, "keep_alive": 0, "prompt": "", "stream": False},
                timeout=5.0,
            )
            return r.status_code == 200
        except Exception:
            return False


class LocalVisionModel:
    """Secondary specialized local VLM via Ollama (never replaces Qwen3:4b)."""

    def __init__(self, cfg=None, resource_mgr: ModelResourceManager | None = None):
        self.cfg = cfg
        self.mgr = resource_mgr or ModelResourceManager(cfg)

    def model_name(self) -> str:
        return getattr(self.cfg, "vlm_model", "qwen2.5vl:3b") if self.cfg else "qwen2.5vl:3b"

    def is_enabled(self) -> bool:
        return bool(getattr(self.cfg, "vlm_enabled", True)) if self.cfg else True

    def is_available(self, force: bool = False) -> bool:
        if not self.is_enabled():
            return False
        return self.mgr.has_model(self.model_name(), force=force)

    def _encode_image(self, bgr: np.ndarray) -> tuple[str, int, int]:
        import cv2

        h, w = bgr.shape[:2]
        max_dim = int(getattr(self.cfg, "vlm_max_image_dim", 1024) if self.cfg else 1024)
        if max(h, w) > max_dim:
            scale = max_dim / max(h, w)
            nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
            bgr = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)
        else:
            nw, nh = w, h
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ok:
            raise ValueError("Failed to encode image as JPEG")
        return base64.b64encode(buf.tobytes()).decode("ascii"), nw, nh

    def analyze(
        self,
        bgr: np.ndarray,
        prompt: str,
        expect_json: bool = False,
    ) -> VLMResponse:
        model = self.model_name()
        if not self.is_enabled():
            return VLMResponse(ok=False, model=model, error="Local vision model is disabled in configuration.")
        if not self.mgr.has_model(model):
            return VLMResponse(
                ok=False,
                model=model,
                error=f"Local vision model '{model}' is not available in Ollama. Run 'ollama pull {model}' during setup.",
            )

        t0 = time.perf_counter()
        try:
            img_b64, _nw, _nh = self._encode_image(bgr)
        except Exception as e:
            return VLMResponse(ok=False, model=model, error=f"Image encoding failed: {e}")

        timeout = float(getattr(self.cfg, "vlm_timeout", 45.0) if self.cfg else 45.0)
        ctx_len = int(getattr(self.cfg, "vlm_context_length", 4096) if self.cfg else 4096)
        keep_alive = getattr(self.cfg, "vlm_keep_alive", "2m") if self.cfg else "2m"

        payload: dict = {
            "model": model,
            "messages": [{"role": "user", "content": prompt, "images": [img_b64]}],
            "stream": False,
            "keep_alive": keep_alive,
            "options": {"num_ctx": ctx_len, "temperature": 0.1},
        }
        if expect_json:
            payload["format"] = "json"

        try:
            r = httpx.post(
                f"{self.mgr.base_url()}/api/chat",
                json=payload,
                timeout=httpx.Timeout(timeout, connect=5.0),
            )
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            if r.status_code != 200:
                return VLMResponse(
                    ok=False,
                    model=model,
                    latency_ms=elapsed_ms,
                    error=f"Ollama VLM error {r.status_code}: {r.text[:200]}",
                )
            body = r.json()
            text = (body.get("message") or {}).get("content", "").strip()
            parsed = None
            if expect_json:
                try:
                    parsed = json.loads(text)
                except json.JSONDecodeError:
                    return VLMResponse(
                        ok=False,
                        text=text,
                        model=model,
                        latency_ms=elapsed_ms,
                        error="Vision model returned invalid JSON.",
                    )
            return VLMResponse(ok=True, text=text, data=parsed, model=model, latency_ms=elapsed_ms)
        except httpx.TimeoutException:
            return VLMResponse(ok=False, model=model, error=f"Vision model timed out after {timeout}s.")
        except httpx.ConnectError:
            return VLMResponse(ok=False, model=model, error="Cannot reach local Ollama server.")
        except Exception as e:
            return VLMResponse(ok=False, model=model, error=f"Vision model error: {e}")
        finally:
            if getattr(self.cfg, "vlm_unload_after_use", True):
                self.mgr.unload_model(model)
