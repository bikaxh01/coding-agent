from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict

from services.response import TokenUsages


class AgentEventTypes(str, Enum):
    AGENT_START = "agent_start"
    AGENT_END = "agent_end"
    AGENT_ERROR = "agent_error"

    TEXT_DELTA = "text_delta"
    TEXT_COMPLETED = "text_completed"


@dataclass
class AgentEvent:
    type: AgentEventTypes
    data: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def agent_start(cls, message) -> AgentEvent:
        return AgentEvent(type=AgentEventTypes.AGENT_START, data={"message": message})

    @classmethod
    def agent_end(
        cls, res: Dict[str, Any] = {}, usages: TokenUsages | None = None
    ) -> AgentEvent:
        return AgentEvent(
            type=AgentEventTypes.AGENT_END,
            data={"response": res, "usages": usages.__dict__ if usages else None},
        )

    @classmethod
    def agent_error(
        cls, err_msg: str | None = None, detail: Dict[str, Any] = {}
    ) -> AgentEvent:
        return AgentEvent(
            type=AgentEventTypes.AGENT_ERROR,
            data={"error": err_msg, "details": detail if detail else {}},
        )

    @classmethod
    def text_delta(cls, content: str | None = None) -> AgentEvent:
        return AgentEvent(
            type=AgentEventTypes.TEXT_DELTA,
            data={"content": content},
        )

    @classmethod
    def text_completed(cls, content: str | None = None) -> AgentEvent:
        return AgentEvent(
            type=AgentEventTypes.TEXT_COMPLETED, data={"content": content}
        )
