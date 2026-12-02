"""Automated test suite for Phase 3: Offline Vision & Intelligent Computer Interaction."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import Config  # noqa: E402
from core.registry import ToolRegistry  # noqa: E402
from core.router import route  # noqa: E402
from core.safety import ConfirmGate  # noqa: E402
from core.vision.control import VisualController, is_destructive_target  # noqa: E402
from core.vision.debugger import redact_secrets  # noqa: E402
from core.vision.locator import VisualLocator  # noqa: E402
from core.vision.ocr import OCREngine, OCRResult, OCRWord  # noqa: E402
from core.vision.screen import CapturedImage, MonitorInfo, ScreenCapture  # noqa: E402
from core.vision.uia import UIElement  # noqa: E402
from core.vision.vlm import LocalVisionModel, ModelResourceManager  # noqa: E402


# 1. Screen coordinate conversion & cropping
def test_screen_coordinate_conversion():
    bgr = np.zeros((540, 960, 3), dtype=np.uint8)
    cap = CapturedImage(
        bgr=bgr, left=1920, top=0,
        orig_width=1920, orig_height=1080,
        width=960, height=540,
    )
    sx, sy = cap.image_to_screen(480, 270)
    assert (sx, sy) == (1920 + 960, 540)
    ix, iy = cap.screen_to_image(1920 + 960, 540)
    assert (ix, iy) == (480, 270)
    bx, by, bw, bh = cap.bbox_to_screen(100, 50, 40, 20)
    assert (bx, by, bw, bh) == (2120, 100, 80, 40)

    cropped = cap.crop_screen_region(2120, 100, 200, 100)
    assert cropped.left == 2120 and cropped.top == 100
    assert cropped.width == 100 and cropped.height == 50


# 2. OCR result parsing
def test_ocr_result_parsing():
    cfg = Config()
    ocr = OCREngine(cfg)
    cap = CapturedImage(bgr=np.zeros((1080, 1920, 3), dtype=np.uint8),
                        left=0, top=0, orig_width=1920, orig_height=1080, width=1920, height=1080)
    fake_tsv = {
        "text": ["", "Save", "Changes", "noise"],
        "conf": ["-1", "95", "88", "15"],
        "left": [0, 100, 160, 10],
        "top": [0, 200, 200, 10],
        "width": [0, 50, 80, 20],
        "height": [0, 20, 20, 10],
        "block_num": [0, 1, 1, 2],
        "par_num": [0, 1, 1, 1],
        "line_num": [0, 1, 1, 1],
    }
    words, lines, full = ocr.parse_tsv_data(fake_tsv, cap, scale_up=1.0, conf_threshold=40.0)
    assert len(words) == 2
    assert words[0].text == "Save"
    assert words[0].center == (125, 210)
    assert lines == ["Save Changes"]
    assert full == "Save Changes"


# 3. Text matching (case-insensitive & fuzzy) & 4. Duplicate element handling
def test_ocr_text_matching_and_duplicates():
    ocr = OCREngine(Config())
    res = OCRResult(
        full_text="Settings\nOpen Settings",
        words=[
            OCRWord("Settings", (100, 100, 60, 20), (130, 110), 94.0, 1, 1, 1),
            OCRWord("Open", (100, 200, 40, 20), (120, 210), 91.0, 2, 1, 1),
            OCRWord("Sett1ngs", (145, 200, 60, 20), (175, 210), 82.0, 2, 1, 1),  # minor OCR typo
        ],
    )
    matches = ocr.find_text(res, "settings", case_sensitive=False, fuzzy=True)
    assert len(matches) == 2
    assert matches[0].match_score == 1.0
    assert matches[1].text == "Sett1ngs"
    assert ocr.find_text(res, "settings", case_sensitive=True, fuzzy=False) == []


# 5. Tool registration & scoped budgeting
def test_tool_registration_and_scoped_budget():
    reg = ToolRegistry()
    reg.discover(ROOT / "actions", ROOT / "plugins")
    expected = {
        "capture_screen", "read_screen", "describe_screen", "find_element",
        "click_element", "type_into_element", "list_ui_elements", "inspect_window",
        "screen_debug", "camera_capture", "camera_describe", "camera_control",
    }
    assert expected <= set(reg.names())

    time_schemas = {s["function"]["name"] for s in reg.budget_for_query("what time is it", max_tools=24, max_chars=24000)}
    assert "camera_capture" not in time_schemas
    assert "click_element" not in time_schemas

    cam_schemas = {s["function"]["name"] for s in reg.budget_for_query("describe what the camera sees", max_tools=24, max_chars=24000)}
    assert "camera_describe" in cam_schemas


# 6. Intent routing (Phase 3 + regression)
def test_intent_routing_phase3_and_regression():
    assert route("take a screenshot").name == "capture_screen"
    assert route("capture my current window").arguments == {"mode": "active_window", "save": False}
    assert route("save a screenshot to my desktop").arguments == {"mode": "full", "save": True}
    assert route("read my screen").name == "read_screen"
    assert route("find the word Settings").arguments == {"query": "Settings".lower(), "mode": "full"}
    assert route("tell me what is currently on my screen").name == "describe_screen"
    assert route("click the Save button").arguments == {"query": "save", "control_type": "button"}
    assert route("scroll down").arguments == {"action": "scroll", "direction": "down", "amount": 4}
    assert route("what is this error").name == "screen_debug"
    assert route("open the camera").arguments == {"action": "open"}
    assert route("close the camera").arguments == {"action": "close"}
    assert route("describe what the camera sees").name == "camera_describe"
    # Regression guards
    assert route("don't take a screenshot") is None
    assert route("open Chrome and Firefox") is None
    assert route("delete my files") is None


# 7. Invalid coordinate rejection
def test_invalid_coordinate_rejection():
    screen = MagicMock(spec=ScreenCapture)
    screen.validate_point.side_effect = lambda x, y: (0 <= x < 1920 and 0 <= y < 1080)
    uia = MagicMock()
    uia.get_active_window.return_value = None
    locator = MagicMock()
    ctrl = VisualController(screen, uia, locator, Config())

    ok, msg, _ = ctrl.validate_coordinates(float("nan"), 100)
    assert not ok and "finite" in msg.lower()
    ok, msg, _ = ctrl.validate_coordinates(5000, 100)
    assert not ok and "outside" in msg.lower()
    ok, _, pt = ctrl.validate_coordinates(500, 300)
    assert ok and pt == (500, 300)


# 8. UI Automation fallback (UIA -> OCR) & Duplicate ambiguity
def test_uia_fallback_and_duplicate_ambiguity():
    cfg = Config(vlm_enabled=False)
    screen = MagicMock(spec=ScreenCapture)
    cap = CapturedImage(bgr=np.zeros((200, 200, 3), dtype=np.uint8),
                        left=0, top=0, orig_width=200, orig_height=200, width=200, height=200)
    screen.capture.return_value = cap

    uia = MagicMock()
    uia.is_available.return_value = True
    # UIA finds nothing -> must fall back to OCR
    uia.find_elements.return_value = ([], "Notepad", 12.0)

    ocr = OCREngine(cfg)
    ocr.is_available = lambda: True
    ocr.read = MagicMock(return_value=OCRResult(
        full_text="Save Save",
        words=[
            OCRWord("Save", (10, 10, 40, 20), (30, 20), 95.0, 1, 1, 1),
            OCRWord("Save", (80, 10, 40, 20), (100, 20), 94.0, 1, 1, 2),
        ],
    ))
    vlm = MagicMock(spec=LocalVisionModel)
    vlm.is_available.return_value = False

    loc = VisualLocator(screen, ocr, uia, vlm, cfg)
    res = loc.locate("Save")
    assert res.found and res.method == "ocr"
    assert res.ambiguous is True
    assert len(res.matches) == 2

    # Selecting explicit index resolves ambiguity
    res2 = loc.locate("Save", index=1)
    assert res2.found and not res2.ambiguous and res2.primary.center == (100, 20)


# 9. Vision model unavailable & 12. Timeout handling
def test_vlm_unavailable_and_timeout_handling(monkeypatch):
    cfg = Config(vlm_enabled=True, vlm_model="qwen2.5vl:3b", vlm_timeout=0.5, vlm_unload_after_use=False)
    mgr = ModelResourceManager(cfg)
    mgr.has_model = lambda name, force=False: False
    vlm = LocalVisionModel(cfg, mgr)
    bgr = np.zeros((64, 64, 3), dtype=np.uint8)
    resp = vlm.analyze(bgr, "Describe")
    assert not resp.ok and "not available" in resp.error.lower()

    # Simulate timeout when model IS present
    mgr.has_model = lambda name, force=False: True
    import httpx
    monkeypatch.setattr(httpx, "post", lambda *a, **kw: (_ for _ in ()).throw(httpx.TimeoutException("timed out")))
    resp2 = vlm.analyze(bgr, "Describe")
    assert not resp2.ok and "timed out" in resp2.error.lower()


# 10. Action confirmation & 11. Action verification
def test_action_confirmation_and_verification():
    assert is_destructive_target("Delete File", "click") is True
    assert is_destructive_target("Settings", "click") is False

    screen = MagicMock(spec=ScreenCapture)
    screen.validate_point.return_value = True
    img_before = CapturedImage(bgr=np.zeros((100, 100, 3), dtype=np.uint8),
                               left=0, top=0, orig_width=100, orig_height=100, width=100, height=100, image_hash="aaa")
    img_after = CapturedImage(bgr=np.ones((100, 100, 3), dtype=np.uint8),
                              left=0, top=0, orig_width=100, orig_height=100, width=100, height=100, image_hash="bbb")
    screen.capture.side_effect = [img_before, img_after]

    uia = MagicMock()
    uia.get_active_window.return_value = None
    el = UIElement(name="Delete All", control_type="Button", rect=(10, 10, 90, 40),
                   bbox=(10, 10, 80, 30), center=(50, 25), is_enabled=True, is_visible=True,
                   window_title="Test", supported_patterns=["Invoke"], _wrapper=object())
    uia.interact.return_value = (True, "Clicked via UIA invoke().")

    locator = MagicMock()
    from core.vision.locator import LocateResult, VisualMatch
    locator.locate.return_value = LocateResult(
        found=True, target="Delete All", method="uia",
        matches=[VisualMatch("Delete All", (10, 10, 80, 30), (50, 25), 1.0, "uia", "Test", "Button", True, True, 0, el)],
    )

    ctrl = VisualController(screen, uia, locator, Config())
    gate = ConfirmGate(timeout=1.0)
    gate.request = MagicMock(return_value=False)  # User declines
    declined = ctrl.click_target("Delete All", confirm_gate=gate)
    assert not declined.ok and "declined" in declined.error.lower()

    gate.request = MagicMock(return_value=True)   # User confirms
    approved = ctrl.click_target("Delete All", confirm_gate=gate)
    assert approved.ok and approved.verified and approved.method == "uia_native"


# 13. Offline operation & secret redaction
def test_secret_redaction_and_offline_endpoints():
    cfg = Config()
    assert "127.0.0.1" in cfg.llm_base_url or "localhost" in cfg.llm_base_url
    assert "127.0.0.1" in cfg.ollama_base_url or "localhost" in cfg.ollama_base_url
    redacted = redact_secrets("OPENAI_API_KEY=sk-1234567890abcdef1234567890 password=mysecretpass")
    assert "sk-1234567890abcdef1234567890" not in redacted
    assert "mysecretpass" not in redacted
