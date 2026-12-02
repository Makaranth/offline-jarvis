#!/usr/bin/env python3
"""Offline readiness checker: verifies all Phase 1-3 models and dependencies without internet."""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import load_config  # noqa: E402
from core.vision.service import VisionService  # noqa: E402


def check_pkg(name: str) -> tuple[bool, str]:
    try:
        mod = importlib.import_module(name)
        ver = getattr(mod, "__version__", "installed")
        return True, str(ver)
    except Exception as e:
        return False, str(e)


def main() -> int:
    cfg = load_config()
    print(f"Python: {sys.version.split()[0]} ({sys.executable})")
    print(f"STT:    model={cfg.stt_model} device={cfg.stt_device} compute={cfg.stt_compute}")
    print(f"LLM:    {cfg.llm_model} @ {cfg.llm_base_url}")
    print(f"VLM:    {cfg.vlm_model} @ {cfg.ollama_base_url} (enabled={cfg.vlm_enabled})")

    print("\n--- Python Packages ---")
    pkgs = ["numpy", "httpx", "sounddevice", "faster_whisper", "piper", "mss", "PIL", "cv2", "pytesseract", "pyautogui", "pywinauto"]
    all_core_ok = True
    for p in pkgs:
        ok, info = check_pkg(p)
        mark = "OK" if ok else "MISSING"
        print(f"  [{mark}] {p}: {info}")
        if not ok and p in ("numpy", "httpx", "mss", "PIL", "cv2"):
            all_core_ok = False

    print("\n--- Piper Voices ---")
    piper_dir = Path(cfg.piper_dir)
    for lang, fname in cfg.piper_voices.items():
        exists = (piper_dir / fname).is_file()
        print(f"  [{'OK' if exists else 'MISSING'}] {lang}: {piper_dir / fname}")

    print("\n--- Vision & Ollama Readiness ---")
    vs = VisionService(cfg)
    summary = vs.readiness_summary()
    print(f"  [{'OK' if summary['ocr_available'] else 'MISSING'}] Tesseract OCR: {summary['ocr_path'] or 'not found'}")
    print(f"  [{'OK' if summary['uia_available'] else 'MISSING'}] Windows UI Automation (pywinauto)")

    models = vs.model_mgr.list_local_models(force=True)
    if models:
        print(f"  [OK] Ollama reachable; local models: {', '.join(sorted(models))}")
        print(f"  [{'OK' if vs.model_mgr.has_model(cfg.llm_model) else 'MISSING'}] Primary brain: {cfg.llm_model}")
        print(f"  [{'OK' if summary['vlm_available'] else 'OPTIONAL/MISSING'}] Local VLM: {cfg.vlm_model}")
    else:
        print("  [WARN] Ollama server not reachable at", cfg.ollama_base_url)

    cams = vs.camera.detect_cameras(max_index=1)
    print(f"  [{'OK' if cams else 'NONE'}] Local webcams detected: {cams}")

    print("\nReadiness check finished.")
    return 0 if all_core_ok else 1


if __name__ == "__main__":
    sys.exit(main())
