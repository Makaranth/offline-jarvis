"""Tool: camera_capture — take a photo with the local webcam or read text in front of the camera."""
from __future__ import annotations


def handler(parameters, vision):
    mode = str(parameters.get("mode", "photo")).strip().lower()
    cam_idx = parameters.get("camera_index")
    save_path = parameters.get("save_path")

    vision.emit_status("Camera active")
    try:
        if mode == "ocr":
            return vision.camera.read_text(camera_index=cam_idx)
        ok, frame, msg = vision.camera.capture_frame(camera_index=cam_idx)
        if not ok or frame is None:
            return {"ok": False, "error": msg}
        saved = vision.camera.save_frame(frame, save_path)
        return {"ok": True, "saved_path": str(saved), "shape": list(frame.shape[:2])}
    finally:
        vision.emit_status("")


TOOL = {
    "name": "camera_capture",
    "description": "Capture a photo from the local webcam and save it, or read visible text in front of the camera using offline OCR.",
    "brief": "Take a webcam photo or OCR what the camera sees.",
    "tier": "extra",
    "group": "vision_camera",
    "parameters": {
        "type": "object",
        "properties": {
            "mode": {"type": "string", "enum": ["photo", "ocr"]},
            "camera_index": {"type": "integer"},
            "save_path": {"type": "string"},
        },
        "required": [],
    },
    "handler": handler,
}
