def handler(parameters, memory):
    return memory.recall(str(parameters.get("query", "")))


TOOL = {
    "name": "recall_memory",
    "description": "Look up what is stored in long-term memory about the user. "
                   "Use a keyword, or 'all' to list everything.",
    "brief": "Look up saved memory.",
    "tier": "core",
    "parameters": {"type": "object",
                   "properties": {"query": {"type": "string", "description": "Keyword to search for, or 'all'"}},
                   "required": ["query"]},
    "handler": handler,
}
