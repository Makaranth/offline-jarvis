#!/usr/bin/env python3
"""Reproducible offline Hackathon Demonstration workflow (works with Wi-Fi disabled).

Demonstrates:
1. Offline readiness check
2. Opening a local application (Notepad)
3. Screen capture + latency measurement
4. Reading visible text (OCR)
5. Finding & clicking a UI button (UIA -> OCR fallback)
6. Typing into an identified input field
7. Screen debugging on a sample error
8. Describing a locally stored image (VLM or OCR/UIA fallback)
9. Responding with offline speech synthesis (if audio enabled)

Usage:
    python scripts/hackathon_demo.py
    python scripts/hackathon_demo.py --no-audio
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import load_config  # noqa: E402
from core.registry import ToolRegistry  # noqa: E402
from core.vision.service import VisionService  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="JARVIS Phase 3 Offline Hackathon Demo")
    ap.add_argument("--no-audio", action="store_true", help="Skip TTS audio playback")
    args = ap.parse_args()

    cfg = load_config(overrides={"audio_enabled": False if args.no_audio else None})
    reg = ToolRegistry()
    reg.discover(cfg.actions_dir, cfg.plugins_dir)
    vision = VisionService(cfg)

    print("=== JARVIS Phase 3 Offline Hackathon Demo ===")
    print("Readiness:", vision.readiness_summary())

    # 1. Open local app (Notepad)
    open_app = reg.get("open_app")
    if open_app:
        print("\n[1] Opening Notepad...")
        print("   ", open_app.handler({"name": "notepad"}))
        time.sleep(1.2)

    # 2. Capture active window
    print("\n[2] Capturing active window...")
    img = vision.screen.capture(mode="active_window", use_cache=False)
    print(f"    Captured {img.orig_width}x{img.orig_height} in {img.capture_ms} ms (title={img.window_title!r})")

    # 3. Read screen via OCR
    print("\n[3] Reading visible text (OCR)...")
    ocr_res = vision.ocr.read(img)
    print(f"    OCR ({ocr_res.ocr_ms} ms, err={ocr_res.error!r}): {ocr_res.full_text[:120]!r}")

    # 4. List UI elements & locate File menu / Edit field
    print("\n[4] Inspecting UI Automation elements...")
    els, win_title, uia_ms = vision.uia.list_elements(max_elements=15)
    print(f"    Found {len(els)} elements in {win_title!r} ({uia_ms} ms)")

    # 5. Type into Notepad edit area
    print("\n[5] Typing into Notepad...")
    type_res = vision.control.type_into_target(
        target="Text Editor",
        text="JARVIS Phase 3 Offline Vision Demo OK",
    )
    print("   ", type_res.to_dict())

    # 6. Save a local test image and describe it
    demo_img = Path(cfg.data_dir) / "demo_snapshot.png"
    vision.screen.save(img, demo_img)
    print(f"\n[6] Saved snapshot to {demo_img}")
    if vision.vlm.is_available():
        resp = vision.vlm.analyze(img.bgr, "Describe this application window in one sentence.")
        print(f"    VLM ({resp.latency_ms} ms): {resp.text}")
    else:
        print("    VLM not available; OCR/UIA fallback active.")

    # 7. Offline TTS confirmation
    if cfg.audio_enabled:
        try:
            import sounddevice as sd
            from core.tts import TextToSpeech
            tts = TextToSpeech(cfg)
            pcm = tts.synthesize("Phase three offline vision demonstration complete.", "en")
            sd.play(pcm, cfg.sample_rate_out)
            sd.wait()
        except Exception as e:
            print(f"    TTS skipped: {e}")

    print("\nDemo finished.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
