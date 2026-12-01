"""Strict label schema shared by every labeler (Claude, Ollama, synthetic)."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

EventType = Literal["earnings", "guidance", "m&a", "analyst", "legal", "macro", "product", "other"]
EVENT_TYPES: list[str] = ["earnings", "guidance", "m&a", "analyst", "legal", "macro", "product", "other"]


class HeadlineLabel(BaseModel):
    sentiment: float = Field(ge=-1.0, le=1.0, description="Expected short-term price impact for the named ticker, -1 very negative .. +1 very positive")
    event_type: EventType
    relevance: float = Field(ge=0.0, le=1.0, description="How much the story is actually about this ticker, 0..1")


LABEL_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "sentiment": {"type": "number", "minimum": -1, "maximum": 1},
        "event_type": {"type": "string", "enum": EVENT_TYPES},
        "relevance": {"type": "number", "minimum": 0, "maximum": 1},
    },
    "required": ["sentiment", "event_type", "relevance"],
    "additionalProperties": False,
}

SYSTEM_PROMPT_V1 = """You label financial news headlines for an intraday trading research system.
For the given ticker and headline (plus optional summary), return:
- sentiment: the likely direction and strength of the ticker's price reaction over the next hour, from -1 (strongly negative) to +1 (strongly positive). Use 0 for neutral, mixed or purely informational stories. Be conservative: most headlines are between -0.3 and 0.3.
- event_type: one of earnings, guidance, m&a, analyst, legal, macro, product, other.
- relevance: 0..1, how much the story is specifically about this ticker (1 = it is the subject; 0.2 = passing mention in a market wrap).
Judge only from the text provided. Do not use knowledge of what happened later."""
