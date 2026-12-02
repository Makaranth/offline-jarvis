"""End-to-end smoke test with NO audio hardware and NO real LLM.

A scripted fake OpenAI-compatible server drives the real PipelineEngine + AssistantApp:
  1. registry discovery / validation / budgeting
  2. adaptive VAD (speech vs clicks vs silence)
  3. tool round trip (STT-less path): user text -> tool_call -> tool result -> final reply
  4. loop guard: identical repeated calls are served from cache, rounds are capped
  5. confirm gate + undo stack (delete_file)
Run:  python tests/smoke_test.py
"""
from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import Config                      # noqa: E402
from core.app import AssistantApp              # noqa: E402
from core.audio import AdaptiveVAD             # noqa: E402
from core.events import TURN_COMPLETE          # noqa: E402
from core.memory import LongTermMemory         # noqa: E402
from core.registry import ToolRegistry         # noqa: E402

# ---------------------------------------------------------------- fake LLM server
SCRIPT = {"mode": "time"}
REQUESTS: list[dict] = []


class FakeLLM(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        REQUESTS.append(body)
        msgs, tools = body["messages"], body.get("tools")
        last_user = max(i for i, m in enumerate(msgs) if m["role"] == "user")
        n_tool = sum(1 for m in msgs[last_user:] if m["role"] == "tool")   # tool results in THIS turn
        mode = SCRIPT["mode"]
        msg: dict
        if mode == "time" and tools and n_tool == 0:
            msg = self._call("get_time", {})
        elif mode == "loop" and tools:
            msg = self._call("count_tool", {"x": 1}, n_tool)
        elif mode == "delete" and tools and n_tool == 0:
            msg = self._call("delete_file", {"path": SCRIPT["path"]})
        else:
            last_tool = next((m["content"] for m in reversed(msgs) if m["role"] == "tool"), "")
            msg = {"role": "assistant", "content": f"Final answer. {last_tool[:60]}"}
        out = json.dumps({"choices": [{"message": msg}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    @staticmethod
    def _call(name, args, n=0):
        return {"role": "assistant", "content": None, "tool_calls": [
            {"id": f"call_{name}_{n}", "type": "function",
             "function": {"name": name, "arguments": json.dumps(args)}}]}


def start_server():
    srv = HTTPServer(("127.0.0.1", 0), FakeLLM)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, srv.server_address[1]


# ---------------------------------------------------------------- helpers
def make_app(tmp: Path, port: int):
    (tmp / "actions").mkdir()
    (tmp / "actions" / "count_tool.py").write_text(
        "COUNT = {'n': 0}\n"
        "def handler(parameters):\n    COUNT['n'] += 1\n    return f\"counted {COUNT['n']}\"\n"
        "TOOL = {'name': 'count_tool', 'description': 'Counts.', 'tier': 'core',\n"
        "        'parameters': {'type': 'object', 'properties': {'x': {'type': 'INTEGER'}}, 'required': ['x']},\n"
        "        'handler': handler}\n")
    (tmp / "actions" / "broken.py").write_text("raise RuntimeError('boom')\n")
    cfg = Config(audio_enabled=False, llm_base_url=f"http://127.0.0.1:{port}/v1", data_dir=str(tmp / "data"),
                 memory_path=str(tmp / "mem.json"), prompt_path=str(ROOT / "prompt.txt"),
                 llm_no_think=False, fast_router=False, confirm_timeout=5)
    reg = ToolRegistry()
    reg.discover(ROOT / "actions", tmp / "actions")
    app = AssistantApp(cfg, reg, LongTermMemory(cfg.memory_path))
    return cfg, reg, app


class Collector:
    def __init__(self):
        self.items: list[tuple[str, object]] = []

    def post(self, kind, payload=None):
        self.items.append((kind, payload))

    def of(self, kind):
        return [p for k, p in self.items if k == kind]


async def wait_turn(app, ui, n_before, timeout=10):
    async def _w():
        while len([1 for k, _ in ui.items if k == "assistant"]) <= n_before:
            await asyncio.sleep(0.02)
    await asyncio.wait_for(_w(), timeout)
    await asyncio.sleep(0.1)


# ---------------------------------------------------------------- tests
def test_registry(reg: ToolRegistry):
    names = reg.names()
    assert "get_time" in names and "count_tool" in names and "open_app" in names, names
    assert any("broken.py" in e for e in reg.errors), "broken file must be reported, not crash"
    count = reg.get("count_tool")
    assert count.parameters["properties"]["x"]["type"] == "integer", "types must be lower-cased"
    full = reg.budget(max_tools=50, max_chars=100000)
    assert full[0]["function"]["name"] in {t for t in names if reg.get(t).tier == "core"}, "core tools first"
    small = reg.budget(max_tools=50, max_chars=1500)
    assert len(json.dumps(small)) <= 1500, "budget must respect max_chars"
    few = reg.budget(max_tools=3, max_chars=100000)
    assert len(few) == 3 and all(reg.get(s["function"]["name"]).tier == "core" for s in few)
    brief_used = any(s["function"]["description"] == reg.get(s["function"]["name"]).brief
                     for s in reg.budget(max_tools=50, max_chars=3500))
    assert brief_used, "tight budget should swap in brief descriptions"
    print("ok registry")


def test_vad():
    rng = np.random.default_rng(0)
    vad = AdaptiveVAD()
    def noise(n): return (rng.standard_normal(320) * 40).astype(np.int16)
    def speech(): return (rng.standard_normal(320) * 3000).astype(np.int16)
    for _ in range(100):
        assert vad.process(noise(0)) is None
    assert vad.noise_floor < 100
    for _ in range(5):                       # 100 ms click -> ignored
        vad.process(speech())
    out = [vad.process(noise(0)) for _ in range(60)]
    assert all(o is None for o in out), "short click must be discarded"
    for _ in range(50):                      # 1 s of speech
        assert vad.process(speech()) is None
    utt = None
    for i in range(60):                      # 700 ms silence ends the turn
        r = vad.process(noise(0))
        utt = r if r is not None else utt
    assert utt is not None and len(utt) > 16000 * 0.9, len(utt) if utt is not None else None
    vad2 = AdaptiveVAD(max_turn_s=1.0)       # cap
    got = None
    for _ in range(200):
        r = vad2.process(speech())
        got = r if r is not None else got
    assert got is not None and len(got) <= 16000 * 1.1
    print("ok vad")


async def test_flow(tmp: Path, port: int):
    cfg, reg, app = make_app(tmp, port)
    test_registry(reg)
    ui = Collector()
    app.attach_ui(ui)
    run = asyncio.create_task(app.run())
    await asyncio.sleep(0.2)

    # --- 3. tool round trip
    SCRIPT["mode"] = "time"; REQUESTS.clear()
    await app.engine.send_text("what time is it")
    await wait_turn(app, ui, 0)
    assert any("get_time" in str(t) for t in ui.of("tool")), ui.items
    assert ui.of("assistant")[-1].startswith("Final answer. It is"), ui.of("assistant")
    assert len(REQUESTS) == 2 and REQUESTS[0].get("tools") and REQUESTS[1]["messages"][-1]["role"] == "tool"
    assert REQUESTS[0]["messages"][0]["role"] == "system" and "get_time" in REQUESTS[0]["messages"][0]["content"]
    print("ok tool round trip")

    # --- 4. loop guard
    import importlib
    cnt = reg.get("count_tool").handler.__globals__["COUNT"]
    SCRIPT["mode"] = "loop"; REQUESTS.clear(); cnt["n"] = 0
    before = len(ui.of("assistant"))
    await app.engine.send_text("loop forever please")
    await wait_turn(app, ui, before)
    assert cnt["n"] == 1, f"identical repeated call must execute once, executed {cnt['n']}"
    assert len(REQUESTS) == cfg.max_tool_rounds + 1, len(REQUESTS)
    assert not REQUESTS[-1].get("tools"), "after the round cap the LLM gets no tools"
    print("ok loop guard (executed once, capped at", cfg.max_tool_rounds, "rounds)")

    # --- 5. confirm gate + undo
    victim = Path.home() / "jarvis_smoke_victim.txt"
    victim.write_text("x")
    SCRIPT.update(mode="delete", path=str(victim)); REQUESTS.clear()
    before = len(ui.of("assistant"))
    await app.engine.send_text("delete the victim file")
    for _ in range(100):
        if app.confirm_gate.pending:
            break
        await asyncio.sleep(0.05)
    assert app.confirm_gate.pending, "delete must wait for confirmation"
    assert victim.exists()
    await app.engine.send_text("yes")        # voice/text 'yes' is intercepted, not sent to the LLM
    await wait_turn(app, ui, before)
    assert not victim.exists(), "file should be in trash"
    assert len(app.undo_stack) == 1
    await app.engine.send_text("undo")       # intercepted too
    await asyncio.sleep(0.3)
    assert victim.exists(), "undo must restore the file"
    victim.unlink()
    assert not any(m["role"] == "user" and m["content"] in ("yes", "undo") for r in REQUESTS for m in r["messages"])
    print("ok confirm gate + undo")

    # declined path
    victim.write_text("x"); SCRIPT.update(mode="delete", path=str(victim))
    before = len(ui.of("assistant"))
    await app.engine.send_text("delete it again")
    for _ in range(100):
        if app.confirm_gate.pending:
            break
        await asyncio.sleep(0.05)
    await app.engine.send_text("no")
    await wait_turn(app, ui, before)
    assert victim.exists(); victim.unlink()
    print("ok decline path")

    from core.router import route
    assert route("Jarvis, open VS Code").arguments == {"name": "vscode"}
    assert route("set volume to 35 percent").arguments == {"level": 35}
    assert route("don't open Chrome") is None
    assert route("open Chrome and Firefox") is None
    assert route("delete my files") is None
    cfg.fast_router = True
    REQUESTS.clear()
    before = len(ui.of("assistant"))
    await app.engine.send_text("what time is it")
    await wait_turn(app, ui, before)
    assert ui.of("assistant")[-1].startswith("It is")
    assert not REQUESTS, REQUESTS
    print("ok direct router: zero LLM requests")
    await app.shutdown()
    await asyncio.wait_for(run, 5)


def main():
    test_vad()
    srv, port = start_server()
    with tempfile.TemporaryDirectory() as d:
        asyncio.run(test_flow(Path(d), port))
    srv.shutdown()
    print("\nALL SMOKE TESTS PASSED")


if __name__ == "__main__":
    main()
