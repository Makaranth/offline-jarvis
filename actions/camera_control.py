"""Tool: camera_control — open preview, close camera, or list available cameras."""
from __future__ import annotations


def handler(parameters, vision):
    action = str(parameters.get("action", "detect")).strip().lower()
    cam_idx = parameters.get("camera_index")
    if action == "open":
        ok, msg = vision.camera.start_preview(camera_index=cam_idx)
        if ok:
            vision.emit_status("Camera active")
        return {"ok": ok, "message": msg}
    if action == "close":
        msg = vision.camera.stop_preview()
        vision.emit_status("")
        return {"ok": True, "message": msg}
    cams = vision.camera.detect_cameras()
    return {"ok": True, "available_cameras": cams}


TOOL = {
    "name": "camera_control",
    "description": "Open webcam preview, close the camera, or detect available local cameras.",
    "brief": "Open, close, or detect local webcams.",
    "tier": "extra",
    "group": "vision_camera",
    "parameters": {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ["open", "close", "detect"]},
            "camera_index": {"type": "integer"},
        },
        "required": ["action"],
    },
    "handler": handler,
}
