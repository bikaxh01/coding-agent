from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


@dataclass
class EventType(str, Enum):
    TEXT_DELTA = "text_delta"
    ERROR = "error"
    MESSAGE_COMPLETED = "message_completed"


@dataclass
class TextDelta:
    content: str

    def __str__(self):
        return self.content


@dataclass
class StreamEvent:
    type: EventType
    text_delta: TextDelta | None = None
    error: str | None = None
    usages: TokenUsages | None = None
    finish_reason: str | None = None

    @classmethod
    def error(cls, err_msg) -> StreamEvent:
        return StreamEvent(type=EventType.ERROR, error=err_msg)


@dataclass
class TokenUsages:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    total_tokens: int = 0

    def __add__(self, other: TokenUsages):

        return TokenUsages(
            prompt_token=self.prompt_tokens + other.prompt_tokens,
            completion_tokens=self.completions_tokens + other.completion_tokens,
            total_tokens=self.total_tokens + other.total_tokens,
            cached_tokens=self.cached_tokens + other.cached_tokens,
        )
