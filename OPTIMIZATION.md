# Offline Jarvis optimized

Run `pip install -r requirements.txt`, `ollama pull qwen3:4b`, then `python main.py`.
For text-only testing use `python main.py --no-audio`. For push-to-talk use `python main.py --mode ptt`.

Direct routing handles exact common app launches, time/date, volume and system status without any model request. Other commands use the existing LLM and tool registry. Destructive operations still require confirmation. Set `fast_router` to false in config.json to disable direct routing.

Defaults: English STT, 450 ms endpoint silence, 6000-character history, temperature 0, 512 output tokens, larger tool budget. For multilingual speech set stt_language to an empty string (auto detection). For slower or interrupted speech restore vad_end_silence_ms to 700. Try qwen3:8b via `python main.py --model qwen3:8b` after pulling it; it may be slower and use more RAM/VRAM. GPU Whisper is optional; CPU INT8 avoids competing for GPU memory. Model loading fallback is provided, but CUDA runtime failures during transcription may require setting stt_device to cpu explicitly.

Tests: `python tests/smoke_test.py`. These use a fake LLM server and no audio hardware. Actual Windows operations, Ollama inference and microphone latency require testing on the target PC. First-time model downloads require internet. The original project is not the full Mark LVI tool collection.
