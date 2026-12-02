import re
import time
from pathlib import Path


def handler(parameters, undo_stack, config):
    title = str(parameters.get("title", "note")).strip() or "note"
    content = str(parameters.get("content", "")).strip()
    if not content:
        return "Error: nothing to write."
    slug = re.sub(r"[^\w\-]+", "_", title.lower()).strip("_")[:50] or "note"
    notes = Path(config.data_dir) / "notes"
    notes.mkdir(parents=True, exist_ok=True)
    path = notes / f"{slug}.txt"
    prev = path.stat().st_size if path.exists() else None
    with path.open("a", encoding="utf-8") as f:
        f.write(f"[{time.strftime('%Y-%m-%d %H:%M')}] {content}\n")

    def undo():
        if prev is None:
            path.unlink(missing_ok=True)
        else:
            with path.open("r+b") as f:
                f.truncate(prev)

    undo_stack.push(f"note '{title}'", undo)
    return f"Saved to note '{title}'."


TOOL = {
    "name": "write_note",
    "description": "Append text to a named note (a text file in the assistant's notes folder).",
    "brief": "Write or append to a note.",
    "tier": "extra",
    "parameters": {"type": "object",
                   "properties": {"title": {"type": "string", "description": "Note name, e.g. 'shopping'"},
                                  "content": {"type": "string", "description": "Text to add"}},
                   "required": ["title", "content"]},
    "handler": handler,
}
