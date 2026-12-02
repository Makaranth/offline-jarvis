# Windows Manual Integration Test Checklist (Hardware-Dependent)

Run these checks on the target Windows 11 laptop (i5 13th gen, RTX 4050, 16 GB RAM) with **Wi-Fi disabled** after running `python scripts/setup_vision.py` and `python scripts/check_readiness.py`.

## 1. Offline Readiness & Startup
- [ ] Disable Wi-Fi / unplug Ethernet.
- [ ] Run `python scripts/check_readiness.py` and verify Whisper (`cpu`, `int8`), Piper voices, MSS, OpenCV, `pywinauto`, Tesseract OCR, and Ollama (`qwen3:4b`, optional `qwen2.5vl:3b`) are detected.
- [ ] Launch `python main.py` and confirm HUD opens with `OFFLINE MODE` badge.

## 2. Screen Capture & Multi-Monitor DPI
- [ ] Say/type: `"take a screenshot"` — verify latency < 200 ms and HUD is excluded from capture.
- [ ] Say/type: `"capture my current window"` — verify only foreground window bounds are captured.
- [ ] Say/type: `"save a screenshot to my desktop"` — verify PNG is saved to Desktop and readable.
- [ ] Test with Windows Display Scaling at 125% / 150% and verify bounding boxes align with physical screen.

## 3. Offline OCR & Dark Mode
- [ ] Open a dark-mode terminal or VS Code window.
- [ ] Say/type: `"read my screen"` — verify dark-mode inversion extracts readable text.
- [ ] Say/type: `"find the word File"` — verify bounding box coordinates match the visible text.

## 4. Windows UI Automation & Hybrid Targeting
- [ ] Open Notepad or Settings.
- [ ] Say/type: `"tell me which buttons are available"` — verify UIA lists real buttons.
- [ ] Say/type: `"click the File menu"` — verify native UIA interaction opens the menu.
- [ ] Say/type: `"find the search box and type Python"` — verify focus, typing, and post-action verification.

## 5. Intelligent Screen Debugging
- [ ] Run a failing Python snippet in terminal (e.g. `python -c "1/0"`).
- [ ] Say/type: `"what is this error"` — verify JARVIS extracts the traceback, explains `ZeroDivisionError`, and suggests a fix without modifying files.

## 6. Local Multimodal Vision Model (Optional)
- [ ] Say/type: `"describe what is currently on my screen"` — verify `qwen2.5vl:3b` describes the screen and unloads cleanly after inference.
- [ ] Stop Ollama or remove `qwen2.5vl:3b`, restart JARVIS, and confirm non-VLM features still work.

## 7. Offline Camera Vision
- [ ] Confirm webcam LED is OFF at startup.
- [ ] Say/type: `"take a photo"` — verify camera turns on, saves frame, and turns off immediately.
- [ ] Say/type: `"describe what the camera sees"` — verify description + resource release.

## 8. Safety & Emergency Stop
- [ ] Trigger a destructive UI target (e.g. `"click Delete"`) — verify confirmation banner & voice prompt appear.
- [ ] Press `Ctrl+Shift+Esc` (or `Esc` / `"stop"`) — verify visual control and speech halt immediately.
