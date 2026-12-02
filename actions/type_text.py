import time


def handler(parameters):
    text = str(parameters.get("text", ""))
    if not text:
        return "Error: no text to type."
    if len(text) > 500:
        return "Error: text is too long to type (max 500 characters)."
    try:
        import pyautogui
    except ImportError:
        return "Error: install pyautogui to type text."
    time.sleep(0.6)                      # let focus return to the target window
    pyautogui.write(text, interval=0.01)
    return f"Typed {len(text)} characters into the active window."


TOOL = {
    "name": "type_text",
    "description": "Type text with the keyboard into whichever window is currently focused.",
    "brief": "Type text into the active window.",
    "tier": "extra",
    "parameters": {"type": "object",
                   "properties": {"text": {"type": "string", "description": "Text to type"}},
                   "required": ["text"]},
    "handler": handler,
}
