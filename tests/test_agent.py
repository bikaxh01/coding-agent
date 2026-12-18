"""Tests for the :class:`Agent`.

The LLM client is replaced with a mock whose ``chat_completion`` yields
pre-defined :class:`StreamEvent` objects, so no network request is made.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from agent.agent import Agent
from agent.events import AgentEvent, AgentEventTypes
from services.response import StreamEvent, StreamEventType, TextDelta, TokenUsages


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


async def _async_iter(items):
    """Yield items one at a time as an async iterator."""
    for item in items:
        yield item


def _make_llm_client(events=None) -> MagicMock:
    """Build a mock LLMClient whose ``chat_completion`` yields ``events``."""
    client = MagicMock()
    client.close = AsyncMock()
    client.chat_completion = MagicMock(
        side_effect=lambda **kwargs: _async_iter(list(events or []))
    )
    return client


@pytest.fixture
def llm_client() -> MagicMock:
    return _make_llm_client()


@pytest.fixture
def agent(llm_client) -> Agent:
    with patch("agent.agent.LLMClient", return_value=llm_client):
        return Agent()


async def _collect(agent: Agent, prompt: str = "") -> list[AgentEvent]:
    return [event async for event in agent.run(prompt)]


# --------------------------------------------------------------------------- #
# Construction / lifecycle
# --------------------------------------------------------------------------- #


def test_init_creates_llm_client():
    with patch("agent.agent.LLMClient") as mock_llm_cls:
        instance = Agent()

    mock_llm_cls.assert_called_once_with()
    assert instance._llm_client is mock_llm_cls.return_value


@pytest.mark.asyncio
async def test_close_closes_llm_client(agent, llm_client):
    await agent.close()

    llm_client.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_aenter_returns_self(agent):
    async with agent as entered:
        assert entered is agent


@pytest.mark.asyncio
async def test_aexit_closes_llm_client(agent, llm_client):
    async with agent:
        pass

    llm_client.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_aexit_closes_llm_client_when_body_raises(agent, llm_client):
    with pytest.raises(RuntimeError, match="boom"):
        async with agent:
            raise RuntimeError("boom")

    llm_client.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_aexit_without_llm_client_is_noop(agent):
    agent._llm_client = None

    await agent.__aexit__(None, None, None)  # should not raise


# --------------------------------------------------------------------------- #
# Request forwarded to the LLM client
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_run_forwards_system_and_user_messages(agent, llm_client):
    await _collect(agent, "write a function")

    llm_client.chat_completion.assert_called_once_with(
        messages=[
            {"role": "system", "content": "Act as coding agent"},
            {"role": "user", "content": "write a function"},
        ],
        stream=True,
    )


@pytest.mark.asyncio
async def test_run_default_prompt_is_empty_string(agent, llm_client):
    await _collect(agent)

    call = llm_client.chat_completion.call_args
    assert call.kwargs["messages"][1] == {"role": "user", "content": ""}


@pytest.mark.asyncio
async def test_agentic_loop_default_message_is_empty_string(agent, llm_client):
    events = [event async for event in agent._agentic_loop()]

    llm_client.chat_completion.assert_called_once_with(
        messages=[
            {"role": "system", "content": "Act as coding agent"},
            {"role": "user", "content": ""},
        ],
        stream=True,
    )
    assert [e.type for e in events] == [AgentEventTypes.AGENT_END]


@pytest.mark.asyncio
async def test_run_yields_events_from_agentic_loop(agent, llm_client):
    llm_client.chat_completion = MagicMock(
        side_effect=lambda **kwargs: _async_iter(
            [
                StreamEvent(
                    StreamEventType.TEXT_DELTA,
                    text_delta=TextDelta("hi"),
                ),
                StreamEvent(
                    StreamEventType.MESSAGE_COMPLETED,
                    finish_reason="stop",
                ),
            ]
        )
    )

    events = await _collect(agent, "hello")

    assert [e.type for e in events] == [
        AgentEventTypes.TEXT_DELTA,
        AgentEventTypes.TEXT_COMPLETED,
        AgentEventTypes.AGENT_END,
    ]
    assert events[0].data["content"] == "hi"


# --------------------------------------------------------------------------- #
# Text streaming
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_text_deltas_are_yielded_and_accumulated(llm_client):
    llm_client = _make_llm_client(
        [
            StreamEvent(
                StreamEventType.TEXT_DELTA, text_delta=TextDelta("Hello ")
            ),
            StreamEvent(
                StreamEventType.TEXT_DELTA, text_delta=TextDelta("world")
            ),
            StreamEvent(
                StreamEventType.MESSAGE_COMPLETED, finish_reason="stop"
            ),
        ]
    )
    with patch("agent.agent.LLMClient", return_value=llm_client):
        agent = Agent()

    events = await _collect(agent, "hi")

    assert [(e.type, e.data) for e in events] == [
        (AgentEventTypes.TEXT_DELTA, {"content": "Hello "}),
        (AgentEventTypes.TEXT_DELTA, {"content": "world"}),
        (AgentEventTypes.TEXT_COMPLETED, {"content": "Hello world"}),
        (
            AgentEventTypes.AGENT_END,
            {
                "response": {
                    "response": "Hello world",
                    "finish_reason": "stop",
                },
                "usages": None,
            },
        ),
    ]


@pytest.mark.asyncio
async def test_text_delta_event_without_payload_is_ignored(agent, llm_client):
    llm_client.chat_completion = MagicMock(
        side_effect=lambda **kwargs: _async_iter(
            [
                StreamEvent(StreamEventType.TEXT_DELTA, text_delta=None),
                StreamEvent(
                    StreamEventType.MESSAGE_COMPLETED, finish_reason="stop"
                ),
            ]
        )
    )

    events = await _collect(agent, "hi")

    assert [e.type for e in events] == [AgentEventTypes.AGENT_END]
    assert events[0].data["response"]["response"] == ""


@pytest.mark.asyncio
async def test_empty_text_delta_content_is_yielded_but_not_completed(
    agent, llm_client
):
    llm_client.chat_completion = MagicMock(
        side_effect=lambda **kwargs: _async_iter(
            [
                StreamEvent(
                    StreamEventType.TEXT_DELTA, text_delta=TextDelta("")
                ),
            ]
        )
    )

    events = await _collect(agent, "hi")

    assert [e.type for e in events] == [
        AgentEventTypes.TEXT_DELTA,
        AgentEventTypes.AGENT_END,
    ]
    assert events[0].data["content"] == ""
    # response_text stays empty, so no TEXT_COMPLETED event is emitted
    assert events[1].data["response"]["response"] == ""


# --------------------------------------------------------------------------- #
# Message completion / usage / finish reason
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_message_completed_text_delta_is_appended_and_yielded(
    agent, llm_client
):
    llm_client.chat_completion = MagicMock(
        side_effect=lambda **kwargs: _async_iter(
            [
                StreamEvent(
                    StreamEventType.TEXT_DELTA, text_delta=TextDelta("Hello")
                ),
                StreamEvent(
                    StreamEventType.MESSAGE_COMPLETED,
                    text_delta=TextDelta(" world"),
                    finish_reason="stop",
                ),
            ]
        )
    )

    events = await _collect(agent, "hi")

    assert [(e.type, e.data) for e in events] == [
        (AgentEventTypes.TEXT_DELTA, {"content": "Hello"}),
        (AgentEventTypes.TEXT_DELTA, {"content": " world"}),
        (AgentEventTypes.TEXT_COMPLETED, {"content": "Hello world"}),
        (
            AgentEventTypes.AGENT_END,
            {
                "response": {
                    "response": "Hello world",
                    "finish_reason": "stop",
                },
                "usages": None,
            },
        ),
    ]


@pytest.mark.asyncio
async def test_message_completed_without_text_delta_emits_only_agent_end(
    agent, llm_client
):
    llm_client.chat_completion = MagicMock(
        side_effect=lambda **kwargs: _async_iter(
            [
                StreamEvent(
                    StreamEventType.MESSAGE_COMPLETED,
                    finish_reason="length",
                ),
            ]
        )
    )

    events = await _collect(agent, "hi")

    assert len(events) == 1
    event = events[0]
    assert event.type is AgentEventTypes.AGENT_END
    assert event.data == {
        "response": {"response": "", "finish_reason": "length"},
        "usages": None,
    }


@pytest.mark.asyncio
async def test_usages_are_serialized_in_agent_end(agent, llm_client):
    usages = TokenUsages(
        prompt_tokens=10,
        completion_tokens=5,
        cached_tokens=2,
        total_tokens=15,
    )
    llm_client.chat_completion = MagicMock(
        side_effect=lambda **kwargs: _async_iter(
            [
                StreamEvent(
                    StreamEventType.TEXT_DELTA, text_delta=TextDelta("answer")
                ),
                StreamEvent(
                    StreamEventType.MESSAGE_COMPLETED,
                    usages=usages,
                    finish_reason="stop",
                ),
            ]
        )
    )

    events = await _collect(agent, "hi")

    end_event = events[-1]
    assert end_event.type is AgentEventTypes.AGENT_END
    assert end_event.data["usages"] == {
        "prompt_tokens": 10,
        "completion_tokens": 5,
        "cached_tokens": 2,
        "total_tokens": 15,
    }
    assert end_event.data["response"] == {
        "response": "answer",
        "finish_reason": "stop",
    }


@pytest.mark.asyncio
async def test_zero_usages_object_is_serialized_as_dict(agent, llm_client):
    usages = TokenUsages()
    llm_client.chat_completion = MagicMock(
        side_effect=lambda **kwargs: _async_iter(
            [StreamEvent(StreamEventType.MESSAGE_COMPLETED, usages=usages)]
        )
    )

    events = await _collect(agent, "hi")

    # An empty TokenUsages is truthy, so its fields are included.
    assert events[-1].data["usages"] == {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "cached_tokens": 0,
        "total_tokens": 0,
    }


@pytest.mark.asyncio
async def test_missing_finish_reason_is_none_in_agent_end(agent, llm_client):
    llm_client.chat_completion = MagicMock(
        side_effect=lambda **kwargs: _async_iter(
            [StreamEvent(StreamEventType.MESSAGE_COMPLETED)]
        )
    )

    events = await _collect(agent, "hi")

    assert events[-1].data["response"] == {
        "response": "",
        "finish_reason": None,
    }


# --------------------------------------------------------------------------- #
# Error handling
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_error_event_is_yielded_and_loop_still_ends(agent, llm_client):
    llm_client.chat_completion = MagicMock(
        side_effect=lambda **kwargs: _async_iter(
            [StreamEvent.make_error("rate limited")]
        )
    )

    events = await _collect(agent, "hi")

    assert [(e.type, e.data) for e in events] == [
        (
            AgentEventTypes.AGENT_ERROR,
            {"error": "rate limited", "details": {}},
        ),
        (
            AgentEventTypes.AGENT_END,
            {
                "response": {"response": "", "finish_reason": None},
                "usages": None,
            },
        ),
    ]


@pytest.mark.asyncio
async def test_error_event_after_text_preserves_partial_response(
    agent, llm_client
):
    usages = TokenUsages(prompt_tokens=3, completion_tokens=1, total_tokens=4)
    llm_client.chat_completion = MagicMock(
        side_effect=lambda **kwargs: _async_iter(
            [
                StreamEvent(
                    StreamEventType.TEXT_DELTA, text_delta=TextDelta("partial")
                ),
                StreamEvent.make_error("connection lost"),
                StreamEvent(
                    StreamEventType.MESSAGE_COMPLETED,
                    usages=usages,
                    finish_reason="stop",
                ),
            ]
        )
    )

    events = await _collect(agent, "hi")

    assert [e.type for e in events] == [
        AgentEventTypes.TEXT_DELTA,
        AgentEventTypes.AGENT_ERROR,
        AgentEventTypes.TEXT_COMPLETED,
        AgentEventTypes.AGENT_END,
    ]
    assert events[1].data == {
        "error": "connection lost",
        "details": {},
    }
    assert events[2].data == {"content": "partial"}
    assert events[-1].data["response"] == {
        "response": "partial",
        "finish_reason": "stop",
    }
    assert events[-1].data["usages"]["total_tokens"] == 4


@pytest.mark.asyncio
async def test_error_event_before_text_completes_normally(agent, llm_client):
    llm_client.chat_completion = MagicMock(
        side_effect=lambda **kwargs: _async_iter(
            [
                StreamEvent.make_error("transient glitch"),
                StreamEvent(
                    StreamEventType.TEXT_DELTA, text_delta=TextDelta("recovered")
                ),
                StreamEvent(
                    StreamEventType.MESSAGE_COMPLETED, finish_reason="stop"
                ),
            ]
        )
    )

    events = await _collect(agent, "hi")

    assert [e.type for e in events] == [
        AgentEventTypes.AGENT_ERROR,
        AgentEventTypes.TEXT_DELTA,
        AgentEventTypes.TEXT_COMPLETED,
        AgentEventTypes.AGENT_END,
    ]
    assert events[0].data["error"] == "transient glitch"
    assert events[2].data == {"content": "recovered"}
    assert events[3].data["response"] == {
        "response": "recovered",
        "finish_reason": "stop",
    }


@pytest.mark.asyncio
async def test_multiple_error_events_are_all_yielded(agent, llm_client):
    llm_client.chat_completion = MagicMock(
        side_effect=lambda **kwargs: _async_iter(
            [
                StreamEvent.make_error("first"),
                StreamEvent.make_error("second"),
            ]
        )
    )

    events = await _collect(agent, "hi")

    assert [e.type for e in events] == [
        AgentEventTypes.AGENT_ERROR,
        AgentEventTypes.AGENT_ERROR,
        AgentEventTypes.AGENT_END,
    ]
    assert [e.data["error"] for e in events[:2]] == ["first", "second"]


@pytest.mark.asyncio
async def test_error_type_without_error_message_is_ignored(agent, llm_client):
    llm_client.chat_completion = MagicMock(
        side_effect=lambda **kwargs: _async_iter(
            [
                StreamEvent(StreamEventType.ERROR, error=None),
                StreamEvent(StreamEventType.MESSAGE_COMPLETED),
            ]
        )
    )

    events = await _collect(agent, "hi")

    assert [e.type for e in events] == [AgentEventTypes.AGENT_END]


# --------------------------------------------------------------------------- #
# Empty stream / ordering
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_empty_stream_yields_only_agent_end(agent, llm_client):
    events = await _collect(agent, "hi")

    assert len(events) == 1
    assert events[0].type is AgentEventTypes.AGENT_END
    assert events[0].data == {
        "response": {"response": "", "finish_reason": None},
        "usages": None,
    }


@pytest.mark.asyncio
async def test_agent_end_is_always_last(agent, llm_client):
    usages = TokenUsages(1, 2, 0, 3)
    llm_client.chat_completion = MagicMock(
        side_effect=lambda **kwargs: _async_iter(
            [
                StreamEvent(
                    StreamEventType.TEXT_DELTA, text_delta=TextDelta("a")
                ),
                StreamEvent(
                    StreamEventType.MESSAGE_COMPLETED,
                    text_delta=TextDelta("b"),
                    usages=usages,
                    finish_reason="stop",
                ),
            ]
        )
    )

    events = await _collect(agent, "hi")

    assert len(events) == 4
    assert sum(e.type is AgentEventTypes.AGENT_END for e in events) == 1
    assert events[-1].type is AgentEventTypes.AGENT_END
