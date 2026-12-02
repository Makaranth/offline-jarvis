"""Central configuration. Override any field in config.json or via CLI flags."""
from __future__ import annotations

import json
from dataclasses import dataclass, field, fields
from pathlib import Path

ROOT = Path(__file__).resolve().parent


@dataclass
class Config:
    # --- identity / modes -------------------------------------------------
    assistant_name: str = "Jarvis"
    input_mode: str = "vad"            # vad (hands-free) | ptt (push-to-talk) | wake (wake word)
    audio_enabled: bool = True         # False = text-only (for testing without a mic/speaker)
    default_language: str = "en"
    wake_words: list = field(default_factory=lambda: ["jarvis"])
    wake_timeout_s: float = 120.0      # auto-sleep after this much inactivity
    wake_max_utt_s: float = 6.0        # while asleep, ignore utterances longer than this

    # --- audio ------------------------------------------------------------
    sample_rate_in: int = 16000
    sample_rate_out: int = 24000
    frame_ms: int = 20
    chunk_ms: int = 50                 # playback slice size (= barge-in latency)
    echo_tail_ms: int = 250
    barge_in_voice: bool = False       # voice barge-in while speaking (use headphones!)
    vad_margin: float = 3.0
    vad_min_abs: float = 350.0
    vad_end_silence_ms: int = 450
    vad_min_speech_ms: int = 250
    vad_max_turn_s: float = 30.0

    # --- STT (faster-whisper) --------------------------------------------
    stt_model: str = "small"           # tiny | base | small | medium | large-v3 ...
    stt_device: str = "auto"           # auto | cpu | cuda
    stt_compute: str = "int8"          # int8 (CPU) | float16 (CUDA) | int8_float16
    stt_language: str | None = "en"    # None = auto-detect per utterance
    stt_beam: int = 1
    stt_model_dir: str | None = None

    # --- LLM (OpenAI-compatible, local) ----------------------------------
    llm_base_url: str = "http://127.0.0.1:11434/v1"
    llm_model: str = "qwen3:4b"
    llm_api_key: str = "local"
    llm_temperature: float = 0.0
    llm_timeout: float = 120.0
    llm_no_think: bool = True          # append /no_think (Qwen3) to the system prompt
    history_chars: int = 6000
    fast_router: bool = True
    llm_max_tokens: int = 1536

    # --- tools -------------------------------------------------------------
    max_tool_rounds: int = 4
    max_tools: int = 24
    max_tool_chars: int = 16000
    tool_timeout: float = 60.0
    confirm_timeout: float = 30.0

    # --- TTS ---------------------------------------------------------------
    tts_backend: str = "auto"          # auto | piper | os
    piper_dir: str = str(ROOT / "models" / "piper")
    piper_voices: dict = field(default_factory=lambda: {
        "en": "en_US-lessac-medium.onnx",
        "hi": "hi_IN-pratham-medium.onnx",
    })
    os_tts_rate: int = 185

    # --- paths -------------------------------------------------------------
    data_dir: str = str(ROOT / "data")
    memory_path: str = str(ROOT / "memory" / "long_term.json")
    prompt_path: str = str(ROOT / "prompt.txt")
    actions_dir: str = str(ROOT / "actions")
    plugins_dir: str = str(ROOT / "plugins")

    # --- Phase 3: Offline Vision & Desktop Interaction ---------------------
    vision_enabled: bool = True
    ocr_enabled: bool = True
    uia_enabled: bool = True
    vlm_enabled: bool = True
    vlm_model: str = "qwen2.5vl:3b"
    ollama_base_url: str = "http://127.0.0.1:11434"
    ocr_cmd_path: str = ""             # empty = auto-detect Tesseract on Windows
    ocr_lang: str = "eng"
    ocr_confidence_threshold: int = 45
    ocr_cache_ttl_s: float = 2.0
    screenshot_max_width: int = 1920
    screenshot_max_height: int = 1080
    vlm_timeout: float = 45.0
    vlm_num_ctx: int = 4096
    vlm_max_image_dim: int = 1024
    vlm_keep_alive: str = "2m"
    vlm_unload_after_use: bool = True
    camera_index: int = 0
    hud_debug_overlay: bool = False
    vision_debug: bool = False

    # --- Phase 3: offline vision & computer interaction --------------------
    vision_enabled: bool = True
    ocr_enabled: bool = True
    uia_enabled: bool = True
    vlm_enabled: bool = True
    vlm_model: str = "qwen2.5vl:3b"
    ollama_base_url: str = "http://127.0.0.1:11434"
    ocr_cmd_path: str = ""
    ocr_lang: str = "eng"
    ocr_confidence_threshold: float = 40.0
    screenshot_max_width: int = 1920
    screenshot_max_height: int = 1080
    vlm_timeout: float = 45.0
    vlm_context_length: int = 4096
    vlm_max_image_dim: int = 1024
    vlm_keep_alive: str = "2m"
    llm_keep_alive: str = "10m"
    vlm_unload_after_use: bool = True
    camera_index: int = 0
    vision_cache_ttl_s: float = 1.5
    vision_debug_logging: bool = False
    hud_debug_overlay: bool = False
    emergency_stop_hotkey: str = "<Control-Shift-Escape>"


def load_config(path: str | None = None, overrides: dict | None = None) -> Config:
    cfg = Config()
    p = Path(path) if path else ROOT / "config.json"
    data = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    valid = {f.name for f in fields(Config)}
    for k, v in {**data, **(overrides or {})}.items():
        if k in valid and v is not None:
            setattr(cfg, k, v)
    Path(cfg.data_dir).mkdir(parents=True, exist_ok=True)
    return cfg
