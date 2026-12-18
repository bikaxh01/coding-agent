from __future__ import annotations

from collections.abc import AsyncGenerator

from agent.events import AgentEvent
from services.llm_service import LLMClient
from services.response import StreamEventType


class Agent:

    def __init__(self):
        self._llm_client = LLMClient()

    async def close(self):
        await self._llm_client.close()

    async def run(self, prompt: str = "") -> AsyncGenerator[AgentEvent, None]:
        async for event in self._agentic_loop(prompt):
            yield event

    async def _agentic_loop(
        self, message: str = ""
    ) -> AsyncGenerator[AgentEvent, None]:
        messages = [
            {"role": "system", "content": "Act as coding agent"},
            {"role": "user", "content": message},
        ]
        response_text = ""
        usages = None
        finish_reason = None

        async for stream_event in self._llm_client.chat_completion(
            messages=messages, stream=True
        ):
            if (
                stream_event.type is StreamEventType.TEXT_DELTA
                and stream_event.text_delta
            ):
                content = stream_event.text_delta.content
                response_text += content
                yield AgentEvent.text_delta(content)
            elif stream_event.type is StreamEventType.MESSAGE_COMPLETED:
                usages = stream_event.usages
                finish_reason = stream_event.finish_reason
                if stream_event.text_delta:
                    content = stream_event.text_delta.content
                    response_text += content
                    yield AgentEvent.text_delta(content)
            elif stream_event.error:
                yield AgentEvent.agent_error(err_msg=stream_event.error)

        if response_text:
            yield AgentEvent.text_completed(content=response_text)
        yield AgentEvent.agent_end(
            res={"response": response_text, "finish_reason": finish_reason},
            usages=usages,
        )

    async def __aenter__(self) -> Agent:
        return self

    async def __aexit__(self, exc_type, exc_value, traceback) -> None:

        if self._llm_client:
            await self._llm_client.close()
