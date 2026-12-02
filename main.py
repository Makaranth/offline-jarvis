#!/usr/bin/env python3
"""Offline Jarvis entry point.

    python main.py                    # HUD, hands-free VAD
    python main.py --mode wake        # wake word ("jarvis"), auto-sleep after 120 s
    python main.py --mode ptt         # push-to-talk (hold SPACE or the button)
    python main.py --no-ui            # console only
    python main.py --no-audio         # text-only (type commands; no mic/speaker/Whisper/Piper needed)
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import sys
import threading

from config import load_config
from core.app import AssistantApp
from core.memory import LongTermMemory
from core.registry import ToolRegistry


def parse_args():
    p = argparse.ArgumentParser(description="Offline voice assistant")
    p.add_argument("--config", help="path to a config.json")
    p.add_argument("--mode", choices=["vad", "ptt", "wake"])
    p.add_argument("--model", help="local LLM model name (default from config)")
    p.add_argument("--llm-url", help="OpenAI-compatible base URL, e.g. http://127.0.0.1:11434/v1")
    p.add_argument("--stt-model", help="faster-whisper model size (tiny/base/small/medium/...)")
    p.add_argument("--no-ui", action="store_true", help="console instead of the tkinter HUD")
    p.add_argument("--no-audio", action="store_true", help="text-only mode (no mic/speaker)")
    p.add_argument("-v", "--verbose", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(name)s %(levelname)s: %(message)s")
    cfg = load_config(args.config, {
        "input_mode": args.mode, "llm_model": args.model, "llm_base_url": args.llm_url,
        "stt_model": args.stt_model, "audio_enabled": False if args.no_audio else None})

    registry = ToolRegistry()
    registry.discover(cfg.actions_dir, cfg.plugins_dir)
    logging.info("Loaded %d tools: %s", len(registry.names()), ", ".join(registry.names()))
    memory = LongTermMemory(cfg.memory_path)
    app = AssistantApp(cfg, registry, memory)

    loop = asyncio.new_event_loop()
    app.bind_loop(loop)
    use_hud = not (args.no_ui or args.no_audio)
    if use_hud:
        try:
            from ui.hud import HUD
            hud = HUD(app, cfg)
        except Exception as e:                               # no display / no tkinter
            logging.warning("HUD unavailable (%s) - falling back to console", e)
            use_hud = False
    if use_hud:
        app.attach_ui(hud)
        threading.Thread(target=loop.run_forever, daemon=True, name="asyncio").start()
        asyncio.run_coroutine_threadsafe(app.run(), loop)
        hud.run()
        return 0

    # ---- console mode -------------------------------------------------------------
    from ui.console import ConsoleUI
    app.attach_ui(ConsoleUI(show_state=False))

    def stdin_reader():
        print("Type a command (or 'yes'/'no' to confirm, 'quit' to exit).", flush=True)
        for line in sys.stdin:
            line = line.strip()
            if line.lower() in ("quit", "exit"):
                break
            if line:
                app.submit_text(line)
        loop.call_soon_threadsafe(lambda: asyncio.ensure_future(_shutdown()))

    async def _shutdown():
        await app.shutdown()

    threading.Thread(target=stdin_reader, daemon=True, name="stdin").start()
    try:
        loop.run_until_complete(app.run())
    except KeyboardInterrupt:
        loop.run_until_complete(app.shutdown())
    return 0


if __name__ == "__main__":
    sys.exit(main())
