"""Tests for the /btw context-aware side-question plugin."""

import asyncio
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from code_puppy.plugins.btw import context as btw_context
from code_puppy.plugins.btw import inline_view, side_query
from code_puppy.plugins.btw.context import ParentContext
from code_puppy.plugins.btw.register_callbacks import (
    COMMAND_NAME,
    _custom_help,
    _handle_custom_command,
    _parse_question,
)


def _parent_context(
    *, history=(), active_prompt: str | None = None, **overrides
) -> ParentContext:
    values = {
        "system_prompt": "foreground system prompt",
        "message_history": tuple(history),
        "active_prompt": active_prompt,
    }
    values.update(overrides)
    return ParentContext(**values)


# ---------------------------------------------------------------------------
# Help + dispatch basics
# ---------------------------------------------------------------------------
def test_help_lists_btw():
    entries = _custom_help()
    assert any(name == COMMAND_NAME for name, _ in entries)


def test_other_commands_are_not_ours():
    assert _handle_custom_command("/woof hi", "woof") is None


def test_btw_fails_closed_over_acp():
    with (
        patch(
            "code_puppy.plugins.acp.state.get_connection",
            return_value=object(),
        ),
        patch("code_puppy.messaging.emit_error") as emit_error,
        patch.object(side_query, "resolve_model_name") as resolve_model,
    ):
        assert _handle_custom_command("/btw question", "btw") is True
        assert _custom_help() == []

    emit_error.assert_called_once()
    resolve_model.assert_not_called()


def test_bare_btw_shows_usage_and_is_handled():
    with patch("code_puppy.messaging.emit_info") as emit:
        assert _handle_custom_command("/btw", "btw") is True
    assert emit.called
    assert "Usage" in str(emit.call_args)


def test_help_flag_shows_usage():
    with patch("code_puppy.messaging.emit_info"):
        assert _parse_question("/btw --help") is None


def test_parse_question_extracts_text():
    assert _parse_question("/btw why is the sky blue?") == "why is the sky blue?"


# ---------------------------------------------------------------------------
# Happy path, TTY: inline render + dismiss wait (model call mocked out)
# ---------------------------------------------------------------------------
def test_tty_happy_path_renders_inline_and_waits():
    parent = _parent_context()
    with (
        patch.object(side_query, "resolve_model_name", return_value="gpt-5"),
        patch.object(side_query, "ask_blocking", return_value="a monoid, obviously"),
        patch(
            "code_puppy.plugins.btw.register_callbacks.capture_parent_context",
            return_value=parent,
        ),
        patch("code_puppy.messaging.run_ui.is_run_active", return_value=False),
        patch.object(inline_view, "is_tty", return_value=True),
        patch.object(inline_view, "show_asking") as asking,
        patch.object(inline_view, "show_answer") as answer,
        patch.object(inline_view, "wait_for_dismiss") as wait,
        patch.object(inline_view, "emit_fallback") as fallback,
    ):
        assert _handle_custom_command("/btw what is a monad?", "btw") is True
    asking.assert_called_once_with("what is a monad?", "gpt-5")
    answer.assert_called_once_with("a monoid, obviously")
    wait.assert_called_once()
    fallback.assert_not_called()


# ---------------------------------------------------------------------------
# Happy path, no TTY: transcript fallback, no key wait
# ---------------------------------------------------------------------------
def test_non_tty_happy_path_uses_fallback():
    parent = _parent_context()
    with (
        patch.object(side_query, "resolve_model_name", return_value="gpt-5"),
        patch.object(side_query, "ask_blocking", return_value="42"),
        patch(
            "code_puppy.plugins.btw.register_callbacks.capture_parent_context",
            return_value=parent,
        ),
        patch("code_puppy.messaging.run_ui.is_run_active", return_value=False),
        patch.object(inline_view, "is_tty", return_value=False),
        patch.object(inline_view, "wait_for_dismiss") as wait,
        patch.object(inline_view, "emit_fallback") as fallback,
        patch("code_puppy.messaging.emit_info"),
    ):
        assert _handle_custom_command("/btw meaning of life?", "btw") is True
    fallback.assert_called_once_with("meaning of life?", "42")
    wait.assert_not_called()


# ---------------------------------------------------------------------------
# Failure modes
# ---------------------------------------------------------------------------
def test_no_model_resolved_emits_error():
    with (
        patch.object(side_query, "resolve_model_name", return_value=None),
        patch("code_puppy.messaging.emit_error") as err,
    ):
        assert _handle_custom_command("/btw hi", "btw") is True
    assert err.called


def test_query_failure_is_swallowed_with_error():
    parent = _parent_context()
    with (
        patch.object(side_query, "resolve_model_name", return_value="gpt-5"),
        patch.object(side_query, "ask_blocking", side_effect=RuntimeError("boom")),
        patch(
            "code_puppy.plugins.btw.register_callbacks.capture_parent_context",
            return_value=parent,
        ),
        patch("code_puppy.messaging.run_ui.is_run_active", return_value=False),
        patch.object(inline_view, "is_tty", return_value=False),
        patch.object(inline_view, "emit_fallback") as fallback,
        patch("code_puppy.messaging.emit_info"),
        patch("code_puppy.messaging.emit_error") as err,
    ):
        assert _handle_custom_command("/btw hi", "btw") is True
    assert err.called
    fallback.assert_not_called()


# ---------------------------------------------------------------------------
# inline_view unit behavior
# ---------------------------------------------------------------------------
def test_is_tty_respects_no_tui_env(monkeypatch):
    monkeypatch.setenv("CODE_PUPPY_NO_TUI", "1")
    assert inline_view.is_tty() is False


def test_wait_for_dismiss_noop_without_tty(monkeypatch):
    monkeypatch.setenv("CODE_PUPPY_NO_TUI", "1")
    inline_view.wait_for_dismiss(timeout_s=0.01)  # must return instantly, no raise


def test_emit_fallback_includes_question_and_answer():
    with patch("code_puppy.messaging.emit_agent_response") as emit:
        inline_view.emit_fallback("q?", "a.")
    text = str(emit.call_args)
    assert "q?" in text
    assert "a." in text


# ---------------------------------------------------------------------------
# Model resolution order: agent pin wins, global is fallback
# ---------------------------------------------------------------------------
def test_resolve_model_prefers_agent_pin():
    class FakeAgent:
        def get_model_name(self):
            return "pinned-model"

    with patch(
        "code_puppy.agents.agent_manager.get_current_agent",
        return_value=FakeAgent(),
    ):
        assert side_query.resolve_model_name() == "pinned-model"


def test_resolve_model_prefers_foreground_fallback():
    class FakeAgent:
        _last_model_name = "working-fallback"

        def get_model_name(self):
            return "broken-configured-model"

    with patch(
        "code_puppy.agents.agent_manager.get_current_agent",
        return_value=FakeAgent(),
    ):
        assert side_query.resolve_model_name() == "working-fallback"


def test_resolve_model_falls_back_to_global():
    class FakeAgent:
        def get_model_name(self):
            return None

    with (
        patch(
            "code_puppy.agents.agent_manager.get_current_agent",
            return_value=FakeAgent(),
        ),
        patch(
            "code_puppy.config.get_global_model_name",
            return_value="global-model",
        ),
    ):
        assert side_query.resolve_model_name() == "global-model"


# ---------------------------------------------------------------------------
# Parent context snapshot: sees the current task without sharing mutable state
# ---------------------------------------------------------------------------
def test_capture_parent_context_copies_history_and_active_prompt():
    marker = SimpleNamespace(parts=[])
    parent_history = [marker]

    class FakeAgent:
        def get_message_history(self):
            return parent_history

    btw_context.track_user_prompt("current task", "session-1")
    try:
        with (
            patch(
                "code_puppy.agents.agent_manager.get_current_agent",
                return_value=FakeAgent(),
            ),
            patch.object(
                btw_context,
                "_build_system_prompt",
                return_value="assembled prompt",
            ),
        ):
            snapshot = btw_context.capture_parent_context("gpt-5")
    finally:
        btw_context.clear_user_prompt("agent", "gpt-5", "session-1")

    parent_history.append(object())
    assert snapshot.message_history == (marker,)
    assert snapshot.message_history[0] is not marker
    assert snapshot.system_prompt == "assembled prompt"
    assert snapshot.active_prompt == "current task"


def test_active_prompt_is_only_cleared_by_its_run():
    btw_context.track_user_prompt("keep me", "main-session")
    btw_context.clear_user_prompt("subagent", "gpt-5", "other-session")
    assert btw_context._snapshot_active_prompt()[0] == "keep me"

    btw_context.clear_user_prompt("main", "gpt-5", "main-session")
    assert btw_context._snapshot_active_prompt()[0] is None


def test_nested_run_cannot_overwrite_or_clear_foreground_prompt():
    btw_context.track_user_prompt("foreground", "main-session")
    try:
        with patch.object(btw_context, "_is_non_foreground_run", return_value=True):
            btw_context.track_user_prompt("nested safety prompt", "nested-session")
            btw_context.clear_user_prompt("safety", "gpt-5", "nested-session")
        assert btw_context._snapshot_active_prompt()[0] == "foreground"
    finally:
        btw_context.clear_user_prompt("main", "gpt-5", "main-session")


def test_repeated_old_prompt_is_not_mistaken_for_current_checkpoint():
    from pydantic_ai.messages import ModelRequest, UserPromptPart

    old = ModelRequest(parts=[UserPromptPart(content="repeat this")])
    parent_history = [old]

    class FakeAgent:
        def get_message_history(self):
            return parent_history

    agent = FakeAgent()
    with (
        patch(
            "code_puppy.agents.agent_manager.get_current_agent",
            return_value=agent,
        ),
        patch.object(btw_context, "_build_system_prompt", return_value="system"),
    ):
        btw_context.track_user_prompt("repeat this", "session-repeat")
        before_checkpoint = btw_context.capture_parent_context("gpt-5")
        parent_history.append(
            ModelRequest(parts=[UserPromptPart(content="repeat this")])
        )
        after_checkpoint = btw_context.capture_parent_context("gpt-5")

    btw_context.clear_user_prompt("main", "gpt-5", "session-repeat")
    assert before_checkpoint.active_prompt_in_history is False
    assert after_checkpoint.active_prompt_in_history is True


def test_context_normalizes_thinking_and_tool_ids_on_the_copy():
    from pydantic_ai.messages import (
        ModelRequest,
        ModelResponse,
        ThinkingPart,
        ToolCallPart,
        ToolReturnPart,
    )

    dirty_id = "call.with.dots"
    parent_history = [
        ModelResponse(parts=[ThinkingPart(content="")]),
        ModelResponse(parts=[ToolCallPart("lookup", {}, tool_call_id=dirty_id)]),
        ModelRequest(parts=[ToolReturnPart("lookup", "done", tool_call_id=dirty_id)]),
    ]

    class FakeAgent:
        def get_message_history(self):
            return parent_history

    with (
        patch(
            "code_puppy.agents.agent_manager.get_current_agent",
            return_value=FakeAgent(),
        ),
        patch.object(btw_context, "_build_system_prompt", return_value="system"),
    ):
        snapshot = btw_context.capture_parent_context("anthropic-model")

    assert len(snapshot.message_history) == 2
    copied_ids = [
        part.tool_call_id
        for message in snapshot.message_history
        for part in message.parts
    ]
    assert copied_ids[0] == copied_ids[1]
    assert "." not in copied_ids[0]
    assert parent_history[1].parts[0].tool_call_id == dirty_id
    assert parent_history[2].parts[0].tool_call_id == dirty_id


def test_context_reuses_exact_built_instructions_without_reloading_prompt():
    from pydantic_ai.messages import ModelRequest, UserPromptPart

    class FakeAgent:
        id = "agent-123"
        _code_generation_agent = SimpleNamespace(
            _instructions=["exact foreground instructions"]
        )

        def get_message_history(self):
            return [ModelRequest(parts=[UserPromptPart(content="prior")])]

    with (
        patch(
            "code_puppy.agents.agent_manager.get_current_agent",
            return_value=FakeAgent(),
        ),
        patch(
            "code_puppy.config.get_current_session_name",
            return_value="session-123",
        ),
        patch.object(btw_context, "_build_system_prompt") as rebuild,
    ):
        snapshot = btw_context.capture_parent_context("gpt-5")

    rebuild.assert_not_called()
    assert snapshot.prepared_instructions == "exact foreground instructions"
    assert snapshot.system_prompt == ""
    assert snapshot.origin_agent_id == "agent-123"
    assert snapshot.origin_session_name == "session-123"


def test_context_copy_failure_is_reported_instead_of_silently_degrading():
    class Uncopyable:
        def __deepcopy__(self, _memo):
            raise TypeError("cannot copy")

    class FakeAgent:
        def get_message_history(self):
            return [Uncopyable()]

    with (
        patch(
            "code_puppy.agents.agent_manager.get_current_agent",
            return_value=FakeAgent(),
        ),
        pytest.raises(
            btw_context.ContextSnapshotError,
            match="history could not be copied",
        ),
    ):
        btw_context.capture_parent_context("gpt-5")


# ---------------------------------------------------------------------------
# Model boundary: one request, copied history, and explicitly zero tools
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_ask_uses_parent_context_without_tools_or_parent_mutation():
    parent_message = object()
    parent_history = [parent_message]
    context = _parent_context(
        history=parent_history,
        active_prompt="the file currently being debugged",
        prepared_instructions="exact foreground instructions",
    )
    captured = {}
    foreground_thread = threading.get_ident()

    class FakeAgent:
        def __init__(self, **kwargs):
            captured["agent_kwargs"] = kwargs
            captured["setup_thread"] = threading.get_ident()

        async def run(self, prompt, **kwargs):
            captured["prompt"] = prompt
            captured["run_kwargs"] = kwargs
            kwargs["message_history"].append("side-only-message")
            return SimpleNamespace(output="side answer")

    with (
        patch("pydantic_ai.Agent", FakeAgent),
        patch(
            "code_puppy.model_factory.ModelFactory.load_config",
            return_value={"gpt-5": {}},
        ),
        patch(
            "code_puppy.model_factory.ModelFactory.get_model",
            return_value=object(),
        ),
        patch(
            "code_puppy.model_factory.make_model_settings",
            return_value={},
        ) as settings,
        patch("code_puppy.model_utils.prepare_prompt_for_model") as prepare,
    ):
        result = await side_query._ask("gpt-5", "what is happening?", context)

    assert result == "side answer"
    assert captured["setup_thread"] != foreground_thread
    assert parent_history == [parent_message]
    assert captured["agent_kwargs"]["tools"] == ()
    assert captured["agent_kwargs"]["builtin_tools"] == ()
    assert captured["agent_kwargs"]["toolsets"] == []
    assert captured["agent_kwargs"]["retries"] == 0
    assert captured["agent_kwargs"]["instructions"] == "exact foreground instructions"
    assert "history_processors" not in captured["agent_kwargs"]
    assert captured["run_kwargs"]["message_history"] == [
        parent_message,
        "side-only-message",
    ]
    assert captured["run_kwargs"]["usage_limits"].request_limit == 1
    assert "the file currently being debugged" in captured["prompt"]
    prepare.assert_not_called()
    settings.assert_called_once_with("gpt-5")


@pytest.mark.asyncio
async def test_ask_prepends_system_protocol_when_parent_history_is_empty():
    captured = {}

    class FakeAgent:
        def __init__(self, **_kwargs):
            pass

        async def run(self, _prompt, **_kwargs):
            return SimpleNamespace(output="answer")

    def fake_prepare(*_args, **kwargs):
        captured["prepend"] = kwargs["prepend_system_to_user"]
        return SimpleNamespace(instructions="i", user_prompt="u")

    with (
        patch("pydantic_ai.Agent", FakeAgent),
        patch(
            "code_puppy.model_factory.ModelFactory.load_config",
            return_value={"gpt-5": {}},
        ),
        patch(
            "code_puppy.model_factory.ModelFactory.get_model",
            return_value=object(),
        ),
        patch(
            "code_puppy.model_factory.make_model_settings",
            return_value={},
        ),
        patch("code_puppy.model_utils.prepare_prompt_for_model", fake_prepare),
    ):
        await side_query._ask("gpt-5", "question", _parent_context())

    assert captured["prepend"] is True


@pytest.mark.asyncio
async def test_real_pydantic_run_keeps_context_isolated_and_tool_free():
    from pydantic_ai.messages import (
        ModelRequest,
        ModelResponse,
        TextPart,
        UserPromptPart,
    )
    from pydantic_ai.models.test import TestModel

    history = (
        ModelRequest(parts=[UserPromptPart(content="Earlier question")]),
        ModelResponse(parts=[TextPart(content="Earlier answer")]),
    )
    context = _parent_context(history=history)
    model = TestModel(custom_output_text="isolated answer")

    with (
        patch(
            "code_puppy.model_factory.ModelFactory.load_config",
            return_value={"gpt-5": {}},
        ),
        patch(
            "code_puppy.model_factory.ModelFactory.get_model",
            return_value=model,
        ),
        patch("code_puppy.model_factory.make_model_settings", return_value={}),
    ):
        answer = await side_query._ask("gpt-5", "side question", context)

    assert answer == "isolated answer"
    assert context.message_history == history
    assert model.last_model_request_parameters is not None
    assert model.last_model_request_parameters.function_tools == []
    assert model.last_model_request_parameters.builtin_tools == []


def test_blocking_timeout_cancels_provider_before_returning():
    cancelled = threading.Event()

    class SlowAgent:
        def __init__(self, **_kwargs):
            pass

        async def run(self, _prompt, **_kwargs):
            try:
                await asyncio.sleep(10)
            finally:
                cancelled.set()

    with (
        patch("pydantic_ai.Agent", SlowAgent),
        patch(
            "code_puppy.model_factory.ModelFactory.load_config",
            return_value={"gpt-5": {}},
        ),
        patch(
            "code_puppy.model_factory.ModelFactory.get_model",
            return_value=object(),
        ),
        patch(
            "code_puppy.model_factory.make_model_settings",
            return_value={},
        ),
        patch(
            "code_puppy.model_utils.prepare_prompt_for_model",
            return_value=SimpleNamespace(instructions="i", user_prompt="u"),
        ),
    ):
        started = time.monotonic()
        with pytest.raises(side_query.SideQueryTimeout, match="no response"):
            side_query.ask_blocking(
                "gpt-5",
                "slow question",
                _parent_context(),
                timeout_s=0.02,
            )
        elapsed = time.monotonic() - started

    assert elapsed < 0.75
    assert cancelled.wait(0.5)
