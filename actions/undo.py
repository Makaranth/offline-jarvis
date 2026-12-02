def handler(undo_stack):
    return undo_stack.undo()


TOOL = {
    "name": "undo",
    "description": "Undo the most recent reversible action (e.g. a deleted file, a written note, a volume change).",
    "brief": "Undo the last reversible action.",
    "tier": "core",
    "parameters": {"type": "object", "properties": {}},
    "handler": handler,
}
