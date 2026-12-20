from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from httpx2 import put
from pydantic import BaseModel, ValidationError
from pydantic.json_schema import model_json_schema


class ToolKind(str, Enum):
    WRITE = "write"
    SHELL = "shell"
    READ = "read"
    NETWORK = "network"
    MEMORY = "memory"
    MCP = "mcp"


@dataclass
class ToolResult:
    success: bool
    output: str
    error: str | None
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def has_error(cls, error: str, output: str = ""):

        return ToolResult(success=False, output=output, error=error)


@dataclass
class ToolConfirmation:
    tool_name: str
    description: str
    params: dict[str, Any]


@dataclass
class ToolInvocation:
    cwd: Path
    params: dict[str, Any] = field(default_factory=dict)


class Tool(ABC):
    name: str = "base_tool"
    description: str = "base_description"
    kind: ToolKind = ToolKind.READ

    def __init__(self):
        pass

    @property
    def schema(self) -> dict[str, Any] | type[BaseModel]:
        raise NotImplementedError("Tool must define schema")

    @abstractmethod
    async def execute(self, invocation: ToolInvocation) -> ToolResult:
        pass

    def validate_params(self, params: dict[str, Any]) -> list[str]:
        schema = self.schema
        if isinstance(schema, type) and issubclass(schema, BaseModel):
            try:
                schema(**params)
            except ValidationError as e:
                errors = []
                for error in e.errors():
                    field_name = ".".join(str(x) for x in error.get("loc", []))
                    msg = error.get("msg", "Validation error")
                    errors.append(f"Parameter '{field_name}': {msg}")

                return errors
            except Exception as e:
                return [str(e)]
        return []

    def is_mutating(self) -> bool:
        return self.kind in {ToolKind.WRITE, ToolKind.NETWORK, ToolKind.SHELL}

    def get_confirmation(self, invocation: ToolInvocation) -> ToolConfirmation:

        if not self.is_mutating():
            return None

        return ToolConfirmation(
            tool_name=self.name, description=self.description, params=invocation
        )

    def to_openai_json(self) -> dict[str, Any]:
        schema = self.schema
        if isinstance(schema, type) and issubclass(schema, BaseModel):
            json_schema = model_json_schema(schema, mode="serialization")
        elif isinstance(schema, dict):
            json_schema = schema
        else:
            json_schema = {}
        return {
            "name": self.name,
            "description": self.description,
            "parameters": {
                "type": "object",
                "properties": json_schema.get("properties", {}),
                "required": json_schema.get("required", []),
            },
        }
