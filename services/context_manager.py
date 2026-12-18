from dataclasses import dataclass
from enum import Enum
from time import sleep
from typing import Any, Dict, List
from utils.prompt import _get_system_prompt
from utils.tokenizer import get_token_count


class RoleType(str, Enum):
    USER = "user"
    ASSISTANT = "assistant"
    TOOL_CALL = "tool_call"
    SYSTEM = "system"


@dataclass
class Message:
    role: RoleType
    content: str = ""
    tokens: int = 0

    def to_dict(self) -> Dict[str, Any]:

        result: Dict[str, Any] = {"role": self.role.value}

        if self.content:
            result["content"] = self.content

        return result


class ContextManager:

    def __init__(self):
        self._system_prompt = _get_system_prompt()
        self._messages: List[Message] = []

    def add_user_message(self, content) -> None:

        item = Message(
            role=RoleType.USER, content=content, tokens=get_token_count(content)
        )

        self._messages.append(item)

    def add_assistant_message(self, content) -> None:

        item = Message(
            role=RoleType.ASSISTANT, content=content, tokens=get_token_count(content)
        )

        self._messages.append(item)

    def get_messages(self) -> List[Dict[str, Any]]:

        messages = []

        if self._system_prompt:
            item = Message(role=RoleType.SYSTEM, content=self._system_prompt)
            messages.append(item.to_dict())

        for item in self._messages:
            item_dict = item.to_dict()
            messages.append(item_dict)

        return messages
