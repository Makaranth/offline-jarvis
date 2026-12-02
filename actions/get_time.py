from datetime import datetime


def handler(parameters):
    now = datetime.now()
    return now.strftime("It is %I:%M %p on %A, %d %B %Y.")


TOOL = {
    "name": "get_time",
    "description": "Get the current local time and date.",
    "brief": "Current time and date.",
    "tier": "core",
    "parameters": {"type": "object", "properties": {}},
    "handler": handler,
}
