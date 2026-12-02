#!/usr/bin/env python3
"""One-time setup script for Phase 3 offline vision dependencies and local Ollama models.

Internet is only used here during initial setup. Normal JARVIS runtime is 100% offline.
Usage:
    python scripts/setup_vision.py
    python scripts/setup_vision.py --skip-vlm
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(cmd: list[str]) -> int:
    print(">", " ".join(cmd))
    return subprocess.call(cmd)


def main() -> int:
    ap = argparse.ArgumentParser(description="Setup Phase 3 offline vision dependencies & models")
    ap.add_argument("--vlm-model", default="qwen2.5vl:3b", help="Optional local Ollama vision model")
    ap.add_argument("--llm-model", default="qwen3:4b", help="Primary Ollama brain model")
    ap.add_argument("--skip-vlm", action="store_true", help="Skip pulling the optional local VLM")
    ap.add_argument("--install-tesseract", action="store_true", help="Attempt winget install of Tesseract-OCR on Windows")
    args = ap.parse_args()

    print("=== 1. Installing Python dependencies ===")
    rc = run([sys.executable, "-m", "pip", "install", "-r", str(ROOT / "requirements.txt")])
    if rc != 0:
        print("Warning: pip install returned non-zero exit code.")

    print("\n=== 2. Checking Tesseract OCR ===")
    sys.path.insert(0, str(ROOT))
    from core.vision.ocr import find_tesseract_cmd
    tess = find_tesseract_cmd()
    if tess:
        print(f"  Found Tesseract OCR: {tess}")
    elif args.install_tesseract and shutil.which("winget"):
        run(["winget", "install", "--id", "UB-Mannheim.TesseractOCR", "-e", "--source", "winget"])
    else:
        print("  Tesseract OCR not found. Install it on Windows with:")
        print("    winget install --id UB-Mannheim.TesseractOCR -e")

    print("\n=== 3. Checking Ollama models ===")
    if shutil.which("ollama"):
        run(["ollama", "pull", args.llm_model])
        if not args.skip_vlm:
            run(["ollama", "pull", args.vlm_model])
    else:
        print("  'ollama' CLI not found on PATH. Install Ollama and pull:", args.llm_model, args.vlm_model)

    print("\nSetup complete. Run 'python scripts/check_readiness.py' to verify offline readiness.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
