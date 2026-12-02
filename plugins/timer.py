"""Example plugin: spoken countdown timer. Plugins use exactly the same TOOL contract as actions."""
import threading

_timers: list = []


def handler(parameters, undo_stack, speak):
    seconds = int(parameters.get("seconds", 0))
    label = str(parameters.get("label", "")).strip() or "your timer"
    if not 1 <= seconds <= 86400:
        return "Error: seconds must be between 1 and 86400."

    def fire():
        speak(f"Time's up: {label}.")

    t = threading.Timer(seconds, fire)
    t.daemon = True
    t.start()
    _timers.append(t)
    undo_stack.push(f"timer '{label}'", t.cancel)
    mins, secs = divmod(seconds, 60)
    span = (f"{mins} minute{'s' if mins != 1 else ''} " if mins else "") + (f"{secs} seconds" if secs else "")
    return f"Timer '{label}' set for {span.strip()}."


TOOL = {
    "name": "set_timer",
    "description": "Set a countdown timer that speaks an alert when it finishes.",
    "brief": "Set a spoken countdown timer.",
    "tier": "extra",
    "parameters": {"type": "object",
                   "properties": {"seconds": {"type": "integer", "description": "Duration in seconds"},
                                  "label": {"type": "string", "description": "What the timer is for"}},
                   "required": ["seconds"]},
    "handler": handler,
}
