from dataclasses import Field, dataclass
from enum import Enum
from typing import Any
from __future__ import annotations


@dataclass
class AgentEventTypes(str, Enum):
    AGENT_START = "agent_start"
    AGENT_END = "agent_end"
    AGENT_ERROR = "agent_error"

    TEXT_DELTA = "text_delta"
    TEXT_COMPLETED = "text_completed"


@dataclass
class AgentEvent:
    type: AgentEventTypes
    data: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def agent_start(cls, message) -> AgentEvent:
        return AgentEvent(type=AgentEventTypes.AGENT_START, data={"message": message})
