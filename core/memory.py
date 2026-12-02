"""Persistent long-term memory (memory/long_term.json): user facts + session summaries."""
from __future__ import annotations

import json
import os
import re
import tempfile
import threading
import time
from pathlib import Path


class LongTermMemory:
    MAX_FACTS = 200
    MAX_SUMMARIES = 20

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._lock = threading.RLock()
        self._data = {"facts": {}, "summaries": []}
        self._load()

    def _load(self) -> None:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                self._data["facts"] = dict(data.get("facts") or {})
                self._data["summaries"] = list(data.get("summaries") or [])
        except (OSError, json.JSONDecodeError):
            pass

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(self._data, f, ensure_ascii=False, indent=2)
        os.replace(tmp, self.path)              # atomic

    # ---- write ----
    def save_fact(self, key: str, value: str) -> str:
        key, value = key.strip()[:60], value.strip()[:300]
        if not key or not value:
            return "Nothing to save."
        with self._lock:
            if key not in self._data["facts"] and len(self._data["facts"]) >= self.MAX_FACTS:
                self._data["facts"].pop(next(iter(self._data["facts"])))
            self._data["facts"][key] = value
            self._save()
        return f"Saved: {key} = {value}"

    def add_summary(self, text: str) -> None:
        text = text.strip()
        if not text:
            return
        with self._lock:
            self._data["summaries"].append({"date": time.strftime("%Y-%m-%d"), "summary": text[:400]})
            self._data["summaries"] = self._data["summaries"][-self.MAX_SUMMARIES:]
            self._save()

    # ---- read ----
    def recall(self, query: str = "") -> str:
        words = set(re.findall(r"\w+", query.lower()))
        with self._lock:
            facts, sums = dict(self._data["facts"]), list(self._data["summaries"])
        if not words or words & {"all", "everything"}:
            hits = [f"{k}: {v}" for k, v in facts.items()] + [s["summary"] for s in sums[-3:]]
        else:
            def hit(text: str) -> bool:
                return bool(words & set(re.findall(r"\w+", text.lower())))
            hits = [f"{k}: {v}" for k, v in facts.items() if hit(k + " " + v)]
            hits += [s["summary"] for s in sums if hit(s["summary"])]
        return "\n".join(hits[:15]) if hits else "I don't have anything saved about that."

    def format_for_prompt(self, max_chars: int = 2500) -> str:
        with self._lock:
            facts, sums = dict(self._data["facts"]), list(self._data["summaries"])
        lines = [f"- {k}: {v}" for k, v in facts.items()]
        if sums:
            lines.append("Recent sessions:")
            lines += [f"- [{s['date']}] {s['summary']}" for s in sums[-5:]]
        text = "\n".join(lines)
        return text[-max_chars:] if len(text) > max_chars else text
