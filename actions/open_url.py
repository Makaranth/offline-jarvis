import re
import webbrowser


def handler(parameters):
    url = str(parameters.get("url", "")).strip()
    if not re.match(r"^https?://[^\s]+$", url):
        return "Error: only http(s) links can be opened."
    webbrowser.open_new_tab(url)
    return "Opened the link in the browser."


TOOL = {
    "name": "open_url",
    "description": "Open a web address (http or https) in the default browser.",
    "brief": "Open a URL in the browser.",
    "tier": "extra",
    "parameters": {"type": "object",
                   "properties": {"url": {"type": "string", "description": "Full URL starting with http(s)://"}},
                   "required": ["url"]},
    "handler": handler,
}
