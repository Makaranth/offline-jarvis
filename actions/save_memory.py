def handler(parameters, memory):
    return memory.save_fact(str(parameters.get("key", "")), str(parameters.get("value", "")))


TOOL = {
    "name": "save_memory",
    "description": "Save a lasting fact or preference about the user (name, favourite things, routines, "
                   "people, settings) so it is remembered in future sessions.",
    "brief": "Remember a fact about the user.",
    "tier": "core",
    "parameters": {"type": "object",
                   "properties": {"key": {"type": "string", "description": "Short label, e.g. 'favorite_color'"},
                                  "value": {"type": "string", "description": "The fact to remember"}},
                   "required": ["key", "value"]},
    "handler": handler,
}
