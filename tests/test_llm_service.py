"""Tests for the LLM client.

All LLM calls are mocked with :mod:`unittest.mock` so no real network request
is ever made. Tests run with ``pytest-asyncio``.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from openai import APIConnectionError, APIError, RateLimitError

from services.llm_service import LLMClient
from services.response import StreamEventType, StreamEvent, TextDelta, TokenUsages


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _make_message(content: str | None = "assistant reply") -> MagicMock:
    """Build a mock non-streaming completion response."""
    message = MagicMock()
    message.content = content
    message.role = "assistant"

    choice = MagicMock()
    choice.message = message
    choice.finish_reason = "stop"

    response = MagicMock()
    response.choices = [choice]
    response.usage = _make_usage(10, 5)
    return response


def _make_usage(prompt: int = 10, completion: int = 5, cached: int = 0):
    """Build a mock usage object."""
    usage = MagicMock()
    usage.prompt_tokens = prompt
    usage.completion_tokens = completion
    usage.total_tokens = prompt + completion
    usage.prompt_tokens_details = (
        MagicMock(cached_tokens=cached) if cached else None
    )
    return usage


def _make_chunk(content: str | None = "delta ", finish_reason: str | None = None):
    """Build a single mock streaming chunk."""
    delta = MagicMock()
    delta.content = content

    choice = MagicMock()
    choice.delta = delta
    choice.finish_reason = finish_reason

    chunk = MagicMock()
    chunk.choices = [choice]
    chunk.usage = None
    return chunk


async def _async_iter(items):
    """Yield items one at a time as an async iterator."""
    for item in items:
        yield item


def _make_openai_client(
    *,
    non_stream_response=None,
    stream_chunks=None,
    side_effect=None,
) -> MagicMock:
    """Build a mock AsyncOpenAI client whose ``chat.completions.create`` is
    configured for either a streaming or non-streaming call."""
    client = MagicMock()

    async def _create(**kwargs):
        if side_effect is not None:
            raise side_effect
        if kwargs.get("stream"):
            return _async_iter(stream_chunks or [])
        return non_stream_response or _make_message()

    client.chat.completions.create = AsyncMock(side_effect=_create)
    return client


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #


@pytest.fixture
def client() -> LLMClient:
    return LLMClient()


@pytest.fixture(autouse=True)
def no_real_sleep(monkeypatch):
    """Make ``asyncio.sleep`` a no-op so retry back-off doesn't slow tests."""
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())


@pytest.fixture(autouse=True)
def silence_llm_service_logger(monkeypatch):
    """Silence the LLM service's loguru logger so the retry tracebacks
    don't flood the test output. The logger is expected in production;
    the tests only care about behavior."""
    monkeypatch.setattr("services.llm_service.logger", MagicMock())


# --------------------------------------------------------------------------- #
# get_client / close
# --------------------------------------------------------------------------- #


def test_get_client_creates_openai_client(client):
    with patch("services.llm_service.AsyncOpenAI") as mock_openai:
        instance = client.get_client()
        mock_openai.assert_called_once_with(
            api_key=client.api_key,
            base_url=client.base_url,
        )
        assert instance is mock_openai.return_value
        # second call returns the same cached client
        assert client.get_client() is instance


@pytest.mark.asyncio
async def test_close_sets_client_to_none(client):
    mock_client = AsyncMock()
    client._client = mock_client
    await client.close()
    mock_client.close.assert_awaited_once()
    assert client._client is None


@pytest.mark.asyncio
async def test_close_with_no_client_is_noop(client):
    client._client = None
    await client.close()  # should not raise


# --------------------------------------------------------------------------- #
# chat_completion - non-streaming success
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_chat_completion_non_stream_success(client):
    response = _make_message("hello world")
    with patch("services.llm_service.AsyncOpenAI", return_value=_make_openai_client(
        non_stream_response=response
    )):
        events = [e async for e in client.chat_completion(
            [{"role": "user", "content": "hi"}], stream=False
        )]

    assert len(events) == 1
    event = events[0]
    assert isinstance(event, StreamEvent)
    assert event.type is StreamEventType.MESSAGE_COMPLETED
    assert isinstance(event.text_delta, TextDelta)
    assert event.text_delta.content == "hello world"
    assert event.finish_reason == "stop"
    assert event.usages == TokenUsages(10, 5, 0, 15)


@pytest.mark.asyncio
async def test_chat_completion_non_stream_empty_content(client):
    response = _make_message(content=None)
    with patch("services.llm_service.AsyncOpenAI", return_value=_make_openai_client(
        non_stream_response=response
    )):
        events = [e async for e in client.chat_completion(
            [{"role": "user", "content": "hi"}], stream=False
        )]

    assert len(events) == 1
    event = events[0]
    assert event.type is StreamEventType.MESSAGE_COMPLETED
    assert event.text_delta is None


# --------------------------------------------------------------------------- #
# chat_completion - streaming success
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_chat_completion_stream_success(client):
    chunks = [
        _make_chunk("Hello "),
        _make_chunk("world"),
        _make_chunk(None, finish_reason="stop"),
    ]
    with patch("services.llm_service.AsyncOpenAI", return_value=_make_openai_client(
        stream_chunks=chunks
    )):
        events = [e async for e in client.chat_completion(
            [{"role": "user", "content": "hi"}], stream=True
        )]

    deltas = [
        e for e in events
        if e.type is StreamEventType.TEXT_DELTA and e.text_delta is not None
    ]
    assert [d.text_delta.content for d in deltas] == ["Hello ", "world"]

    completed = [e for e in events if e.type is StreamEventType.MESSAGE_COMPLETED]
    assert len(completed) == 1
    assert completed[0].finish_reason == "stop"


# --------------------------------------------------------------------------- #
# Retry / error handling
# --------------------------------------------------------------------------- #


def _rate_limit_error() -> RateLimitError:
    return RateLimitError("rate limited", response=MagicMock(), body=None)


def _connection_error() -> APIConnectionError:
    return APIConnectionError(message="connection lost", request=MagicMock())


def _api_error() -> APIError:
    return APIError("api error", request=MagicMock(), body=None)


@pytest.mark.asyncio
async def test_rate_limit_error_retries_then_succeeds(client):
    """A transient rate limit should be retried and eventually succeed."""
    response = _make_message("recovered")
    call_count = {"n": 0}

    async def _create(**kwargs):
        call_count["n"] += 1
        if call_count["n"] < 3:
            raise _rate_limit_error()
        return response

    mock_client = _make_openai_client(non_stream_response=response)
    mock_client.chat.completions.create = AsyncMock(side_effect=_create)

    with patch("services.llm_service.AsyncOpenAI", return_value=mock_client):
        events = [e async for e in client.chat_completion(
            [{"role": "user", "content": "hi"}], stream=False
        )]

    assert call_count["n"] == 3
    assert len(events) == 1
    assert events[0].type is StreamEventType.MESSAGE_COMPLETED
    assert events[0].text_delta.content == "recovered"


@pytest.mark.asyncio
async def test_rate_limit_error_exhausts_retries(client):
    """After max retries, an ERROR event is yielded."""
    call_count = {"n": 0}

    async def _create(**kwargs):
        call_count["n"] += 1
        raise _rate_limit_error()

    mock_client = _make_openai_client()
    mock_client.chat.completions.create = AsyncMock(side_effect=_create)

    with patch("services.llm_service.AsyncOpenAI", return_value=mock_client):
        events = [e async for e in client.chat_completion(
            [{"role": "user", "content": "hi"}], stream=False
        )]

    # initial attempt + 3 retries = 4 calls
    assert call_count["n"] == 4
    assert len(events) == 1
    event = events[0]
    assert event.type is StreamEventType.ERROR
    assert "Rate limit max-retie reached" in event.error


@pytest.mark.asyncio
async def test_api_connection_error_exhausts_retries(client):
    call_count = {"n": 0}

    async def _create(**kwargs):
        call_count["n"] += 1
        raise _connection_error()

    mock_client = _make_openai_client()
    mock_client.chat.completions.create = AsyncMock(side_effect=_create)

    with patch("services.llm_service.AsyncOpenAI", return_value=mock_client):
        events = [e async for e in client.chat_completion(
            [{"role": "user", "content": "hi"}], stream=False
        )]

    assert call_count["n"] == 4
    assert len(events) == 1
    event = events[0]
    assert event.type is StreamEventType.ERROR
    assert "Api Connection error max-retie reached" in event.error


@pytest.mark.asyncio
async def test_api_error_exhausts_retries(client):
    call_count = {"n": 0}

    async def _create(**kwargs):
        call_count["n"] += 1
        raise _api_error()

    mock_client = _make_openai_client()
    mock_client.chat.completions.create = AsyncMock(side_effect=_create)

    with patch("services.llm_service.AsyncOpenAI", return_value=mock_client):
        events = [e async for e in client.chat_completion(
            [{"role": "user", "content": "hi"}], stream=False
        )]

    assert call_count["n"] == 4
    assert len(events) == 1
    event = events[0]
    assert event.type is StreamEventType.ERROR
    assert "Api error max-retie reached" in event.error


# --------------------------------------------------------------------------- #
# Retry then success (transient errors)
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error_factory",
    [_rate_limit_error, _connection_error, _api_error],
    ids=["rate_limit", "connection_error", "api_error"],
)
@pytest.mark.parametrize("failures", [1, 2])
async def test_retries_recover_after_transient_failures(
    client,
    monkeypatch,
    error_factory,
    failures: int,
):
    """When the API fails N times then succeeds, the client retries and
    eventually returns a success response without emitting error events."""
    sleep_mock = AsyncMock()
    monkeypatch.setattr(asyncio, "sleep", sleep_mock)

    response = _make_message("recovered")
    call_count = {"n": 0}

    async def _create(**kwargs):
        call_count["n"] += 1
        if call_count["n"] <= failures:
            raise error_factory()
        return response

    mock_client = _make_openai_client(non_stream_response=response)
    mock_client.chat.completions.create = AsyncMock(side_effect=_create)

    with patch("services.llm_service.AsyncOpenAI", return_value=mock_client):
        events = [e async for e in client.chat_completion(
            [{"role": "user", "content": "hi"}], stream=False
        )]

    # initial attempt + N retries = N + 1 calls to the API
    assert call_count["n"] == failures + 1
    # exponential back-off sleeps: 1s, 2s for failures 1, 2
    assert sleep_mock.await_count == failures
    assert [c.args for c in sleep_mock.await_args_list] == [(2**i,) for i in range(failures)]

    # no error event should be yielded
    error_events = [e for e in events if e.type is StreamEventType.ERROR]
    assert error_events == []

    # the final success event carries the response content
    completed = [e for e in events if e.type is StreamEventType.MESSAGE_COMPLETED]
    assert len(completed) == 1
    assert completed[0].text_delta.content == "recovered"


@pytest.mark.asyncio
async def test_stream_retries_recover_after_transient_failures(
    client,
    monkeypatch,
):
    """Streaming also retries the create() call and recovers on success."""
    sleep_mock = AsyncMock()
    monkeypatch.setattr(asyncio, "sleep", sleep_mock)

    chunks = [_make_chunk("Hello "), _make_chunk("stream"), _make_chunk(None, finish_reason="stop")]
    call_count = {"n": 0}

    async def _create(**kwargs):
        call_count["n"] += 1
        if call_count["n"] == 1:
            raise _rate_limit_error()
        if call_count["n"] == 2:
            raise _connection_error()
        return _async_iter(chunks)

    mock_client = _make_openai_client(stream_chunks=chunks)
    mock_client.chat.completions.create = AsyncMock(side_effect=_create)

    with patch("services.llm_service.AsyncOpenAI", return_value=mock_client):
        events = [e async for e in client.chat_completion(
            [{"role": "user", "content": "hi"}], stream=True
        )]

    assert call_count["n"] == 3
    assert sleep_mock.await_count == 2

    error_events = [e for e in events if e.type is StreamEventType.ERROR]
    assert error_events == []

    deltas = [
        e for e in events
        if e.type is StreamEventType.TEXT_DELTA and e.text_delta is not None
    ]
    assert [d.text_delta.content for d in deltas] == ["Hello ", "stream"]

    completed = [e for e in events if e.type is StreamEventType.MESSAGE_COMPLETED]
    assert len(completed) == 1
    assert completed[0].finish_reason == "stop"


# --------------------------------------------------------------------------- #
# Request forwarded to the provider
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_chat_completion_forwards_model_and_messages(client):
    captured = {}

    async def _create(**kwargs):
        captured.update(kwargs)
        return _make_message()

    mock_client = _make_openai_client()
    mock_client.chat.completions.create = AsyncMock(side_effect=_create)

    with patch("services.llm_service.AsyncOpenAI", return_value=mock_client):
        events = [e async for e in client.chat_completion(
            [{"role": "user", "content": "hello"}], stream=False
        )]
    assert len(events) == 1
    assert events[0].type is StreamEventType.MESSAGE_COMPLETED

    assert captured["model"] == client._model
    assert captured["stream"] is False
    assert captured["messages"] == [{"role": "user", "content": "hello"}]
