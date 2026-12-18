from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class StreamEventType(str, Enum):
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
    type: StreamEventType
    text_delta: TextDelta | None = None
    error: str | None = None
    usages: TokenUsages | None = None
    finish_reason: str | None = None

    @classmethod
    def make_error(cls, err_msg: str) -> StreamEvent:
        return StreamEvent(type=StreamEventType.ERROR, error=err_msg)


@dataclass
class TokenUsages:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    total_tokens: int = 0

    def __add__(self, other: TokenUsages):

        return TokenUsages(
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
            total_tokens=self.total_tokens + other.total_tokens,
            cached_tokens=self.cached_tokens + other.cached_tokens,
        )
