"""Tool: camera_describe — capture a single webcam frame and describe it via local VLM (with OCR fallback)."""
from __future__ import annotations


def handler(parameters, vision):
    prompt = str(parameters.get("question", "") or "Describe what is visible in front of the camera concisely.").strip()
    cam_idx = parameters.get("camera_index")
    vision.emit_status("Camera active")
    try:
        return vision.camera.describe(prompt=prompt, camera_index=cam_idx)
    finally:
        vision.emit_status("")


TOOL = {
    "name": "camera_describe",
    "description": "Capture a frame from the local webcam and describe what the camera sees using the local vision model.",
    "brief": "Describe what the webcam sees offline.",
    "tier": "extra",
    "group": "vision_camera",
    "parameters": {
        "type": "object",
        "properties": {
            "question": {"type": "string"},
            "camera_index": {"type": "integer"},
        },
        "required": [],
    },
    "handler": handler,
}
