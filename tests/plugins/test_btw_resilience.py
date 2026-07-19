"""Deadline and context-budget regressions for the `/btw` plugin."""

import asyncio
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from code_puppy.agents._history import estimate_tokens_for_message
from code_puppy.plugins.btw import context as btw_context
from code_puppy.plugins.btw import inline_view
from code_puppy.plugins.btw import register_callbacks as btw_plugin
from code_puppy.plugins.btw import side_query
from code_puppy.plugins.btw import task_manager
from code_puppy.plugins.btw.context import ParentContext


def _parent_context() -> ParentContext:
    return ParentContext(
        system_prompt="foreground system prompt",
        message_history=(),
    )


def test_blocking_timeout_returns_while_sync_setup_is_still_unwinding():
    setup_finished = threading.Event()

    def slow_config():
        time.sleep(0.25)
        setup_finished.set()
        return {"gpt-5": {}}

    with patch(
        "code_puppy.model_factory.ModelFactory.load_config",
        side_effect=slow_config,
    ):
        started = time.monotonic()
        with pytest.raises(side_query.SideQueryTimeout, match="no response"):
            side_query.ask_blocking(
                "gpt-5",
                "slow setup",
                _parent_context(),
                timeout_s=0.02,
            )
        elapsed = time.monotonic() - started

    assert elapsed < 0.15
    assert setup_finished.wait(0.5)


def test_blocking_worker_does_not_raise_base_exception_into_cli():
    with (
        patch.object(side_query, "_prepare_query", side_effect=KeyboardInterrupt()),
        pytest.raises(RuntimeError, match="KeyboardInterrupt"),
    ):
        side_query.ask_blocking(
            "gpt-5",
            "question",
            _parent_context(),
            timeout_s=0.1,
        )


def test_prompt_only_cli_never_waits_for_inline_dismiss(monkeypatch):
    monkeypatch.setattr(inline_view, "_headless_cli_mode", False)
    monkeypatch.setattr(inline_view.sys, "stdin", SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr(
        inline_view.sys,
        "stdout",
        SimpleNamespace(isatty=lambda: True),
    )

    assert btw_plugin._handle_cli_args(SimpleNamespace(prompt="/btw question")) is None
    assert inline_view.is_tty() is False


def test_history_budget_preserves_first_request_and_recent_tail():
    from pydantic_ai.messages import ModelRequest, UserPromptPart

    history = [
        ModelRequest(parts=[UserPromptPart(content=f"message-{i}-" + "x" * 45)])
        for i in range(8)
    ]
    context_length = 240
    budget = int(context_length * btw_context._SIDE_CONTEXT_FRACTION)

    with patch(
        "code_puppy.model_factory.ModelFactory.load_config",
        return_value={"tiny-model": {"context_length": context_length}},
    ):
        result = btw_context._budget_history(history, "tiny-model")

    assert result[0] is history[0]
    assert result[-1] is history[-1]
    assert len(result) < len(history)
    assert (
        sum(estimate_tokens_for_message(item, "tiny-model") for item in result)
        <= budget
    )


def test_oversized_first_request_falls_back_to_empty_safe_history():
    from pydantic_ai.messages import ModelRequest, UserPromptPart

    history = [
        ModelRequest(parts=[UserPromptPart(content="system-bearing " + "x" * 500)]),
        ModelRequest(parts=[UserPromptPart(content="recent request")]),
    ]

    with patch(
        "code_puppy.model_factory.ModelFactory.load_config",
        return_value={"tiny-model": {"context_length": 100}},
    ):
        result = btw_context._budget_history(history, "tiny-model")

    assert result == []


def test_budgeting_keeps_checkpointed_active_prompt_identity():
    from pydantic_ai.messages import ModelRequest, UserPromptPart

    parent_history = [
        ModelRequest(parts=[UserPromptPart(content=f"old-{i}-" + "x" * 45)])
        for i in range(6)
    ]

    class FakeAgent:
        def get_message_history(self):
            return parent_history

    with (
        patch(
            "code_puppy.agents.agent_manager.get_current_agent",
            return_value=FakeAgent(),
        ),
        patch(
            "code_puppy.model_factory.ModelFactory.load_config",
            return_value={"tiny-model": {"context_length": 220}},
        ),
        patch.object(btw_context, "_build_system_prompt", return_value="system"),
    ):
        btw_context.track_user_prompt("current request", "run-1")
        parent_history.append(
            ModelRequest(parts=[UserPromptPart(content="current request")])
        )
        try:
            snapshot = btw_context.capture_parent_context("tiny-model")
        finally:
            btw_context.clear_user_prompt("main", "tiny-model", "run-1")

    assert len(snapshot.message_history) < len(parent_history)
    assert snapshot.active_prompt_in_history is True


def test_context_falls_back_when_prepared_instructions_are_unreadable():
    class BrokenInstructions:
        @property
        def _instructions(self):
            raise RuntimeError("not readable")

    class FakeAgent:
        _code_generation_agent = BrokenInstructions()

        def get_message_history(self):
            return []

    with (
        patch(
            "code_puppy.agents.agent_manager.get_current_agent",
            return_value=FakeAgent(),
        ),
        patch.object(
            btw_context,
            "_build_system_prompt",
            return_value="rebuilt system prompt",
        ),
    ):
        snapshot = btw_context.capture_parent_context("gpt-5")

    assert snapshot.prepared_instructions is None
    assert snapshot.system_prompt == "rebuilt system prompt"


def test_late_sync_setup_never_starts_the_provider_request():
    setup_finished = threading.Event()
    provider_started = threading.Event()

    class TrackingAgent:
        def __init__(self, **_kwargs):
            provider_started.set()

    def slow_config():
        time.sleep(0.1)
        setup_finished.set()
        return {"gpt-5": {}}

    with (
        patch("pydantic_ai.Agent", TrackingAgent),
        patch(
            "code_puppy.model_factory.ModelFactory.load_config",
            side_effect=slow_config,
        ),
        patch(
            "code_puppy.model_factory.ModelFactory.get_model",
            return_value=SimpleNamespace(),
        ),
    ):
        with pytest.raises(side_query.SideQueryTimeout):
            side_query.ask_blocking(
                "gpt-5",
                "do not send",
                _parent_context(),
                timeout_s=0.02,
            )

    assert setup_finished.wait(0.5)
    assert not provider_started.is_set()


def test_background_shutdown_does_not_wait_for_sync_setup_thread():
    setup_started = threading.Event()
    setup_finished = threading.Event()

    def slow_prepare(*_args, **_kwargs):
        setup_started.set()
        time.sleep(0.25)
        setup_finished.set()
        raise AssertionError("cancelled setup result must be discarded")

    async def run_then_shutdown():
        task_manager._active_task = None
        task_manager._active_question = None
        assert task_manager.start_background("gpt-5", "q", _parent_context())
        while not setup_started.is_set():
            await asyncio.sleep(0)
        await task_manager.shutdown_background()

    with (
        patch.object(side_query, "_prepare_query", slow_prepare),
        patch("code_puppy.messaging.emit_info"),
    ):
        started = time.monotonic()
        asyncio.run(run_then_shutdown())
        elapsed = time.monotonic() - started

    assert elapsed < 0.15
    assert setup_finished.wait(0.5)
    assert not task_manager.is_running()
