"""Tests for the conversation :class:`ContextManager`.

Token counting and the system prompt are patched so the tests are fast and
deterministic.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from services.context_manager import ContextManager, Message, RoleType


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #


@pytest.fixture
def system_prompt(monkeypatch) -> MagicMock:
    mock = MagicMock(return_value="You are coding agent")
    monkeypatch.setattr("services.context_manager._get_system_prompt", mock)
    return mock


@pytest.fixture
def token_counter(monkeypatch) -> MagicMock:
    """Count tokens as the number of whitespace-separated words."""
    mock = MagicMock(side_effect=lambda content: len(content.split()))
    monkeypatch.setattr("services.context_manager.get_token_count", mock)
    return mock


@pytest.fixture
def context(system_prompt, token_counter) -> ContextManager:
    return ContextManager()


# --------------------------------------------------------------------------- #
# RoleType
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("role", "expected"),
    [
        (RoleType.USER, "user"),
        (RoleType.ASSISTANT, "assistant"),
        (RoleType.TOOL_CALL, "tool_call"),
        (RoleType.SYSTEM, "system"),
    ],
)
def test_role_type_values(role, expected):
    assert role.value == expected


# --------------------------------------------------------------------------- #
# Message
# --------------------------------------------------------------------------- #


def test_message_defaults():
    message = Message(role=RoleType.USER)

    assert message.content == ""
    assert message.tokens == 0


@pytest.mark.parametrize(
    ("role", "content", "expected"),
    [
        (
            RoleType.USER,
            "hello",
            {"role": "user", "content": "hello"},
        ),
        (
            RoleType.ASSISTANT,
            "hi there",
            {"role": "assistant", "content": "hi there"},
        ),
        (
            RoleType.SYSTEM,
            "You are coding agent",
            {"role": "system", "content": "You are coding agent"},
        ),
        (
            RoleType.TOOL_CALL,
            "tool output",
            {"role": "tool_call", "content": "tool output"},
        ),
    ],
)
def test_message_to_dict_with_content(role, content, expected):
    message = Message(role=role, content=content, tokens=3)

    assert message.to_dict() == expected


def test_message_to_dict_omits_empty_content():
    message = Message(role=RoleType.USER, content="", tokens=0)

    assert message.to_dict() == {"role": "user"}


def test_message_to_dict_uses_role_value_not_enum_repr():
    message = Message(role=RoleType.USER, content="hello", tokens=1)

    assert message.to_dict()["role"] == "user"
    assert message.to_dict()["role"] != "RoleType.USER"


def test_message_to_dict_keeps_whitespace_content():
    message = Message(role=RoleType.ASSISTANT, content=" ", tokens=1)

    assert message.to_dict() == {"role": "assistant", "content": " "}


# --------------------------------------------------------------------------- #
# Construction
# --------------------------------------------------------------------------- #


def test_init_loads_system_prompt(system_prompt, token_counter):
    context = ContextManager()

    system_prompt.assert_called_once_with()
    assert context._messages == []
    assert context._system_prompt == "You are coding agent"


def test_init_uses_default_system_prompt():
    context = ContextManager()

    assert context._system_prompt == "You are coding agent"


# --------------------------------------------------------------------------- #
# Adding messages
# --------------------------------------------------------------------------- #


def test_add_user_message(context, token_counter):
    context.add_user_message("hello world")

    token_counter.assert_called_once_with("hello world")
    assert len(context._messages) == 1
    message = context._messages[0]
    assert isinstance(message, Message)
    assert message.role is RoleType.USER
    assert message.content == "hello world"
    assert message.tokens == 2


def test_add_assistant_message(context, token_counter):
    context.add_assistant_message("hello there friend")

    token_counter.assert_called_once_with("hello there friend")
    assert len(context._messages) == 1
    message = context._messages[0]
    assert isinstance(message, Message)
    assert message.role is RoleType.ASSISTANT
    assert message.content == "hello there friend"
    assert message.tokens == 3


def test_add_empty_user_message(context, token_counter):
    context.add_user_message("")

    token_counter.assert_called_once_with("")
    assert context._messages[0].content == ""
    assert context._messages[0].tokens == 0


def test_add_messages_preserves_order(context, token_counter):
    context.add_user_message("first message")
    context.add_assistant_message("second message")
    context.add_user_message("third message")

    assert [m.role for m in context._messages] == [
        RoleType.USER,
        RoleType.ASSISTANT,
        RoleType.USER,
    ]
    assert [m.content for m in context._messages] == [
        "first message",
        "second message",
        "third message",
    ]
    assert [m.tokens for m in context._messages] == [2, 2, 2]
    assert token_counter.call_count == 3


# --------------------------------------------------------------------------- #
# get_messages
# --------------------------------------------------------------------------- #


def test_get_messages_empty_context_includes_only_system_prompt(context):
    assert context.get_messages() == [
        {"role": "system", "content": "You are coding agent"}
    ]


def test_get_messages_includes_system_prompt_then_conversation(context):
    context.add_user_message("hello")
    context.add_assistant_message("hi there")

    assert context.get_messages() == [
        {"role": "system", "content": "You are coding agent"},
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi there"},
    ]


@pytest.mark.parametrize("prompt", ["", None])
def test_get_messages_omits_system_prompt_when_empty(
    monkeypatch, token_counter, prompt
):
    monkeypatch.setattr(
        "services.context_manager._get_system_prompt", MagicMock(return_value=prompt)
    )
    context = ContextManager()
    context.add_user_message("hello")

    assert context.get_messages() == [{"role": "user", "content": "hello"}]


def test_get_messages_omits_content_for_empty_message(context):
    context.add_user_message("")

    assert context.get_messages() == [
        {"role": "system", "content": "You are coding agent"},
        {"role": "user"},
    ]


def test_get_messages_does_not_include_token_counts(context):
    context.add_user_message("hello world")

    result = context.get_messages()

    assert all("tokens" not in item for item in result)


def test_get_messages_is_repeatable_and_returns_fresh_dicts(context):
    context.add_user_message("hello")

    first = context.get_messages()
    assert context.get_messages() == first

    first[1]["content"] = "mutated"
    first.append({"role": "assistant", "content": "injected"})

    second = context.get_messages()
    assert second == [
        {"role": "system", "content": "You are coding agent"},
        {"role": "user", "content": "hello"},
    ]
    assert context._messages[0].content == "hello"


def test_get_messages_reflects_new_messages(context):
    assert len(context.get_messages()) == 1

    context.add_user_message("hello")
    assert len(context.get_messages()) == 2

    context.add_assistant_message("hi")
    assert len(context.get_messages()) == 3
