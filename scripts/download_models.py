#!/usr/bin/env python3
"""Fetch the offline models once (afterwards the assistant needs no internet).

    python scripts/download_models.py                 # whisper 'small' + English & Hindi Piper voices
    python scripts/download_models.py --whisper base --voices en_US-lessac-medium
"""
import argparse
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HF = "https://huggingface.co/rhasspy/piper-voices/resolve/main"


def voice_url(name: str) -> str:
    # e.g. en_US-lessac-medium -> en/en_US/lessac/medium/en_US-lessac-medium.onnx
    locale, speaker, quality = name.split("-")
    return f"{HF}/{locale.split('_')[0]}/{locale}/{speaker}/{quality}/{name}.onnx"


def fetch(url: str, dest: Path) -> None:
    if dest.exists():
        print(f"  have {dest.name}")
        return
    print(f"  downloading {dest.name} ...")
    dest.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(url, dest)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--whisper", default="small", help="faster-whisper model size")
    ap.add_argument("--voices", nargs="*", default=["en_US-lessac-medium", "hi_IN-pratham-medium"])
    ap.add_argument("--skip-whisper", action="store_true")
    a = ap.parse_args()

    if not a.skip_whisper:
        print(f"Whisper '{a.whisper}':")
        from faster_whisper import WhisperModel
        WhisperModel(a.whisper, device="cpu", compute_type="int8")
        print("  ready")
    for v in a.voices:
        print(f"Piper voice {v}:")
        base = ROOT / "models" / "piper" / v
        url = voice_url(v)
        try:
            fetch(url, base.with_suffix(".onnx"))
            fetch(url + ".json", Path(str(base) + ".onnx.json"))
        except Exception as e:
            print(f"  FAILED ({e}). Browse https://huggingface.co/rhasspy/piper-voices to pick a valid voice name.")
    print("\nDone. Also run:  ollama pull qwen3:4b")
    return 0


if __name__ == "__main__":
    sys.exit(main())
