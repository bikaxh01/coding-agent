from pydantic import BaseModel, Field

from tools.base import Tool, ToolInvocation, ToolKind, ToolResult
from utils.paths import resolve_path


class ReadFileParams(BaseModel):

    path: str = Field(..., description="Relavitive or absolute path of working dir")
    offset: int = Field(default=1, ge=1)
    limit: int | None = None


class ReadTool(Tool):
    name = "read_file"
    description = ("This tool is used to read file",)
    kind = ToolKind.READ

    schema = ReadFileParams

    def execute(self, invocation: ToolInvocation) -> ToolResult:
        params = ReadFileParams(**invocation.params)
        path = resolve_path(invocation.cwd, params.path)

        if not path.exists():
            return ToolResult.has_error(f"File not found {path}")

        if not path.is_file():
            return ToolResult.has_error(f"Path is not file {path}")

        return
