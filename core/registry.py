"""Auto-discovery + validation of actions/*.py and plugins/*.py, tool budgeting and execution."""
from __future__ import annotations

import asyncio
import functools
import importlib.util
import inspect
import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

log = logging.getLogger("jarvis.registry")

NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")
MAX_RESULT_CHARS = 2000


@dataclass
class Tool:
    name: str
    description: str
    brief: str
    tier: str
    parameters: dict
    handler: Callable
    source: str = ""
    group: str = "general"


def normalize_schema(node: Any) -> Any:
    """Force standard lowercase JSON-Schema type names ('STRING' -> 'string')."""
    if isinstance(node, dict):
        out = {}
        for k, v in node.items():
            if k == "type" and isinstance(v, str):
                out[k] = v.lower()
            elif k == "type" and isinstance(v, list):
                out[k] = [x.lower() if isinstance(x, str) else x for x in v]
            else:
                out[k] = normalize_schema(v)
        return out
    if isinstance(node, list):
        return [normalize_schema(x) for x in node]
    return node


def _compact(schema: Any) -> Any:
    """Drop per-property descriptions to shrink a schema."""
    if isinstance(schema, dict):
        return {k: _compact(v) for k, v in schema.items() if k != "description"}
    if isinstance(schema, list):
        return [_compact(x) for x in schema]
    return schema


def _default_brief(description: str) -> str:
    first = re.split(r"(?<=[.!?])\s", description.strip(), maxsplit=1)[0]
    return first[:90]


def validate_tool(obj: Any, source: str) -> Tool:
    if not isinstance(obj, dict):
        raise ValueError("TOOL must be a dict")
    name = obj.get("name")
    if not isinstance(name, str) or not NAME_RE.match(name):
        raise ValueError(f"invalid tool name: {name!r}")
    desc = obj.get("description")
    if not isinstance(desc, str) or not desc.strip():
        raise ValueError("missing description")
    handler = obj.get("handler")
    if not callable(handler):
        raise ValueError("handler must be callable")
    params = normalize_schema(obj.get("parameters") or {"type": "object", "properties": {}})
    if params.get("type") != "object":
        raise ValueError("parameters.type must be 'object'")
    props = params.setdefault("properties", {})
    if not isinstance(props, dict):
        raise ValueError("parameters.properties must be an object")
    req = params.setdefault("required", [])
    if not isinstance(req, list) or any(r not in props for r in req):
        raise ValueError("parameters.required must list declared properties")
    tier = obj.get("tier", "extra")
    if tier not in ("core", "extra"):
        raise ValueError("tier must be 'core' or 'extra'")
    group = str(obj.get("group", "general") or "general").strip().lower()
    brief = obj.get("brief") or _default_brief(desc)
    return Tool(name, desc.strip(), str(brief), tier, params, handler, source, group)


def _to_text(res: Any) -> str:
    if res is None:
        text = "OK"
    elif isinstance(res, str):
        text = res
    elif isinstance(res, (dict, list)):
        try:
            text = json.dumps(res, ensure_ascii=False)
        except TypeError:
            text = str(res)
    else:
        text = str(res)
    return text if len(text) <= MAX_RESULT_CHARS else text[:MAX_RESULT_CHARS] + " ...[truncated]"


class ToolRegistry:
    def __init__(self):
        self._tools: dict[str, Tool] = {}
        self.errors: list[str] = []

    # ---- discovery ------------------------------------------------------
    def discover(self, *dirs: str | Path) -> None:
        for d in dirs:
            d = Path(d)
            if not d.is_dir():
                continue
            for path in sorted(d.glob("*.py")):
                if path.name.startswith("_"):
                    continue
                self._load_file(path, d.name)

    def _load_file(self, path: Path, group: str) -> None:
        try:
            spec = importlib.util.spec_from_file_location(f"jarvis_{group}_{path.stem}", path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            tool = validate_tool(getattr(mod, "TOOL", None), str(path))
            self.register(tool)
        except Exception as e:   # a broken file must never crash startup
            msg = f"{group}/{path.name}: {type(e).__name__}: {e}"
            self.errors.append(msg)
            log.warning("Skipping broken tool file %s", msg)

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"duplicate tool name '{tool.name}' (already from {self._tools[tool.name].source})")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return sorted(self._tools)

    # ---- budgeting ------------------------------------------------------
    @staticmethod
    def _schema(t: Tool, brief: bool) -> dict:
        return {"type": "function", "function": {
            "name": t.name,
            "description": t.brief if brief else t.description,
            "parameters": _compact(t.parameters) if brief else t.parameters}}

    def budget(self, max_tools: int = 10, max_chars: int = 6000) -> list[dict]:
        """Pick the tool schemas to expose to a small local model.

        1. core tools first, then extras (alphabetical), capped at max_tools
        2. if the JSON is too big, swap in 'brief' descriptions (extras first)
        3. if still too big, drop trailing (extra) tools
        """
        tools = sorted(self._tools.values(), key=lambda t: (t.tier != "core", t.name))[:max_tools]
        brief: set[str] = set()

        def build() -> list[dict]:
            return [self._schema(t, t.name in brief) for t in tools]

        def size() -> int:
            return len(json.dumps(build()))          # default separators: a conservative upper bound

        for t in reversed(tools):
            if size() <= max_chars:
                break
            brief.add(t.name)
        while tools and size() > max_chars:
            tools.pop()
        return build()

    def budget_for_query(self, query: str = "", max_tools: int = 10, max_chars: int = 6000) -> list[dict]:
        """Select only relevant tool groups for the query to keep Qwen3:4b fast and accurate."""
        q = (query or "").lower()
        active_groups = {"general"}
        if any(k in q for k in ("screen", "screenshot", "capture", "read", "window", "describe", "image", "error", "find", "text", "monitor")):
            active_groups.add("vision_screen")
        if any(k in q for k in ("click", "press", "tap", "type", "enter", "search", "scroll", "button", "menu", "tab", "checkbox", "dropdown", "dialog", "select", "hover", "find", "element", "window")):
            active_groups.add("vision_control")
        if any(k in q for k in ("error", "traceback", "exception", "debug", "fix", "why", "not running", "crash", "terminal")):
            active_groups.update({"vision_debug", "vision_screen"})
        if any(k in q for k in ("camera", "webcam", "photo", "picture")):
            active_groups.add("vision_camera")

        filtered = [t for t in self._tools.values() if t.group in active_groups]
        if not filtered:
            filtered = list(self._tools.values())
        vision_active = len(active_groups) > 1
        cap = min(max_tools, 8) if vision_active else max_tools
        tools = sorted(
            filtered,
            key=lambda t: (t.group == "general" if vision_active else False, t.tier != "core", t.name),
        )[:cap]
        brief: set[str] = set()

        def build() -> list[dict]:
            return [self._schema(t, t.name in brief) for t in tools]

        def size() -> int:
            return len(json.dumps(build()))

        for t in reversed(tools):
            if size() <= max_chars:
                break
            brief.add(t.name)
        while tools and size() > max_chars:
            tools.pop()
        return build()

    @staticmethod
    def capabilities_text(schemas: list[dict]) -> str:
        return "\n".join(f"- {s['function']['name']}: {s['function']['description']}" for s in schemas) or "- (no tools)"

    # ---- execution ------------------------------------------------------
    @staticmethod
    def _bind(handler: Callable, args: dict, context: dict) -> dict:
        """Inject only the parameters the handler declares."""
        kwargs: dict = {}
        for pname, p in inspect.signature(handler).parameters.items():
            if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
                continue
            if pname in ("parameters", "params", "args"):
                kwargs[pname] = args
            elif pname == "context":
                kwargs[pname] = context
            elif pname in context:                 # context wins: the LLM can't spoof it
                kwargs[pname] = context[pname]
            elif pname in args:
                kwargs[pname] = args[pname]
            elif p.default is inspect.Parameter.empty:
                raise TypeError(f"handler needs unsupported parameter '{pname}'")
        return kwargs

    async def execute(self, name: str, args: dict, context: dict, timeout: float = 60.0) -> str:
        tool = self._tools.get(name)
        if tool is None:
            return f"Error: unknown tool '{name}'."
        if not isinstance(args, dict):
            args = {}
        missing = [r for r in tool.parameters.get("required", []) if r not in args]
        if missing:
            return f"Error: missing required argument(s): {', '.join(missing)}"
        try:
            kwargs = self._bind(tool.handler, args, context)
            if inspect.iscoroutinefunction(tool.handler):
                res = await asyncio.wait_for(tool.handler(**kwargs), timeout)
            else:
                loop = asyncio.get_running_loop()
                res = await asyncio.wait_for(
                    loop.run_in_executor(None, functools.partial(tool.handler, **kwargs)), timeout)
        except asyncio.TimeoutError:
            return f"Error: tool '{name}' timed out."
        except Exception as e:
            log.exception("tool %s failed", name)
            return f"Error: {type(e).__name__}: {e}"
        return _to_text(res)
