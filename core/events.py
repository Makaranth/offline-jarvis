"""Normalized events yielded by Engine.receive()."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

INPUT_TRANSCRIPT = "input_transcript"
OUTPUT_TRANSCRIPT = "output_transcript"
TOOL_CALL = "tool_call"
AUDIO_CHUNK = "audio_chunk"
TURN_COMPLETE = "turn_complete"
STATE = "state"        # listening | thinking | speaking | sleeping
LOG = "log"
ERROR = "error"


@dataclass
class Event:
    type: str
    data: dict[str, Any] = field(default_factory=dict)
    ts: float = field(default_factory=time.time)
