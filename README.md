# Offline Jarvis

A 100 % offline desktop voice assistant. The local LLM is only the **routing brain**; every real
action lives in plain Python modules and is invoked through function/tool calling.

```
mic -> EchoGuard / WakeWord / PTT -> adaptive VAD -> faster-whisper (STT)
    -> PipelineEngine -> local LLM (127.0.0.1)  <->  LoopGuard -> ConfirmGate -> tools -> UndoStack
    -> Piper TTS (24 kHz, 50 ms chunks) -> speaker  (+ lip-sync HUD)
```

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
ollama pull qwen3:4b                                    # any tool-calling model works
python scripts/download_models.py                       # Whisper + Piper voices (one-time)
python main.py                                          # HUD, hands-free
```
Python 3.10+. Test the whole tool loop with **no mic/speaker/Whisper/Piper**: `python main.py --no-audio`.

| Flag | Meaning |
|---|---|
| `--mode vad` (default) | hands-free adaptive VAD; turn ends after ~700 ms silence |
| `--mode ptt` | hold **Space** (or the HUD button) to talk |
| `--mode wake` | say "Jarvis ..." - sleeps again after 120 s idle (set `wake_words` in config) |
| `--no-ui` | console instead of the tkinter HUD |
| `--no-audio` | text-only (type into the console/HUD) |
| `--model`, `--llm-url`, `--stt-model` | override the LLM model/server and Whisper size |

Any field in `config.py` can be overridden in a `config.json` next to `main.py`.
Other servers: llama.cpp / vLLM / LM Studio -> `--llm-url http://127.0.0.1:8080/v1 --model <name>`.

## Voice commands handled locally (never sent to the LLM)
"yes / no" while a confirmation is pending - "stop" / "be quiet" (cuts speech + generation) - "undo".
`Esc` or the Stop button also interrupts; pressing push-to-talk barges in instantly.

## Adding a tool (drop-in, no registration code)
Create `actions/my_tool.py` (or `plugins/...`):

```python
def handler(parameters, confirm_gate, undo_stack):       # declare only what you need
    ...
    return "Result string the LLM will see"

TOOL = {"name": "my_tool", "description": "...", "brief": "short form for tight budgets",
        "tier": "core",                                  # "core" is exposed first, "extra" if budget allows
        "parameters": {"type": "object", "properties": {"x": {"type": "string"}}, "required": ["x"]},
        "handler": handler}
```
Handler parameters are injected **by name**: `parameters` (the LLM's arguments dict), `context`
(everything), or any of `confirm_gate`, `undo_stack`, `memory`, `registry`, `config`, `speak`.
Sync handlers run in a worker thread (so `confirm_gate.request()` may block); `async def` is fine too.
Broken files are logged and skipped - they never crash startup.

* **Destructive?** `if not confirm_gate.request("Delete X?", "details"): return "declined"` (see `actions/delete_file.py`).
* **Reversible?** `undo_stack.push("label", lambda: ...)` (see `write_note.py`, `set_volume.py`).

## Design notes
* **Tool budget** - small models degrade with many verbose tools. `ToolRegistry.budget(max_tools, max_chars)` keeps core tools first, swaps in `brief` descriptions (and strips property docs) when tight, then drops extras. Defaults: 10 tools / 6000 chars.
* **Loop guard** - max 4 tool rounds per user turn (the LLM is then called *without* tools to force an answer) and identical `(tool, args)` repeats return the cached result.
* **Non-blocking dispatch** - `send_tool_response()` just records the result; when all calls of a round are answered the next LLM generation is spawned as a background task, so `receive()` never deadlocks.
* **Echo guard** - mic is gated while TTS plays plus a 250 ms tail. Voice barge-in during speech is off by default (speakers feed the mic); enable `barge_in_voice` only with headphones. PTT, Stop and Esc always work.
* **Wake word** - fully local: short utterances are transcribed by Whisper and fuzzy-matched to the wake word (no extra model, any language Whisper knows).
* **Language** - Whisper's detected language picks the Piper voice (`piper_voices` map; missing voice -> OS TTS) and is passed to the LLM prompt.
* **Memory** - `memory/long_term.json` (atomic writes): facts via `save_memory`/`recall_memory`, plus a 2-sentence session summary written on exit. Injected into `prompt.txt` with the auto-discovered `{capabilities}`.

## Tips
* Ollama: set `OLLAMA_KEEP_ALIVE=30m` and `OLLAMA_CONTEXT_LENGTH=8192` (the 24 k-char history needs more than the 4 k default).
* Qwen3: `llm_no_think` (on by default) appends `/no_think` for snappy replies; `<think>` blocks are stripped regardless.
* CPU-only? `--stt-model base` is a good speed/accuracy trade-off; with CUDA use `stt_compute: "float16"`.
* Noisy room? raise `vad_min_abs` / `vad_margin` in config.json.

## Tests
- `python tests/smoke_test.py` - runs the real engine + app against a scripted fake LLM server (no hardware):
  VAD behaviour, registry/budget, tool round trip, loop guard, confirm gate, undo.
- `pytest tests/test_vision_phase3.py` - runs Phase 3 offline vision unit & integration tests (coordinate conversion, OCR parsing/matching, duplicate handling, scoped tool budgeting, routing, UIA fallback, VLM timeout/unavailable, confirmation, verification).
- `tests/WINDOWS_MANUAL_CHECKLIST.md` - manual Windows hardware checklist (microphone, webcam, live UIA, multi-monitor DPI, Tesseract, Ollama VLM).

## Phase 3: Offline Vision & Intelligent Computer Interaction (Windows 11)

### 1. Windows Installation (one-time, while online)
```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
winget install --id UB-Mannheim.TesseractOCR -e
ollama pull qwen3:4b
ollama pull qwen2.5vl:3b          # optional local vision model
python scripts/download_models.py --whisper base
python scripts/setup_vision.py
```
> **Note on Whisper**: `config.json` keeps `stt_device: "cpu"` and `stt_compute: "int8"` to avoid `cublas64_12.dll` issues on Windows.
> **Python version**: Tested on Python 3.11+ and 3.14.3. If any native dependency fails on another Python version, use a Python 3.11 virtual environment.

### 2. Offline Readiness & Startup (Wi-Fi disabled)
```powershell
.\.venv\Scripts\activate
python scripts/check_readiness.py
ollama serve                      # if Ollama is not already running as a service
python main.py                    # HUD + voice + offline vision
python main.py --no-audio         # text-only mode
```

### 3. Hackathon Demonstration
```powershell
python scripts/hackathon_demo.py
```
See `scripts/hackathon_demo.py` for the reproducible offline demo (opens Notepad, captures screen, runs OCR, inspects UIA elements, types text, saves/describes snapshot, speaks confirmation via Piper TTS).

### 4. Phase 3 Configuration (`config.json`)
Key fields: `vision_enabled`, `ocr_enabled`, `uia_enabled`, `vlm_enabled`, `vlm_model` (`qwen2.5vl:3b`), `ollama_base_url`, `ocr_cmd_path`, `ocr_lang`, `ocr_confidence_threshold`, `screenshot_max_width`, `screenshot_max_height`, `vlm_timeout`, `vlm_keep_alive`, `vlm_unload_after_use`, `camera_index`, `hud_debug_overlay`.

### 5. Troubleshooting
- **Tesseract not found**: Install via `winget install --id UB-Mannheim.TesseractOCR -e` or set `ocr_cmd_path` in `config.json` to `C:\Program Files\Tesseract-OCR\tesseract.exe`.
- **VLM slow or VRAM tight (RTX 4050 6 GB)**: Keep `vlm_unload_after_use: true` and `vlm_max_image_dim: 1024` so `qwen2.5vl:3b` unloads after inference and leaves VRAM free for `qwen3:4b`.
- **Emergency stop**: Press `Ctrl+Shift+Esc`, `Esc`, or say `"stop"` to immediately halt visual control and speech.

## Layout
```
main.py  config.py  prompt.txt  requirements.txt
core/   events engine(ABC) pipeline_engine app registry safety memory llm stt tts audio viseme
core/vision/   screen ocr uia vlm locator control camera debugger service
actions/*.py   plugins/*.py   memory/long_term.json   ui/hud.py console.py
scripts/download_models.py setup_vision.py check_readiness.py hackathon_demo.py
tests/smoke_test.py test_vision_phase3.py WINDOWS_MANUAL_CHECKLIST.md
```
