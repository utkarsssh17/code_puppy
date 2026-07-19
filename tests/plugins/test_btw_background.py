"""Mid-run lifecycle tests for the `/btw` plugin."""

import asyncio
from unittest.mock import patch

import pytest

from code_puppy.plugins.btw import inline_view, side_query, task_manager
from code_puppy.plugins.btw.context import ParentContext
from code_puppy.plugins.btw.register_callbacks import _handle_custom_command


def _parent_context(**overrides) -> ParentContext:
    values = {
        "system_prompt": "foreground system prompt",
        "message_history": (),
    }
    values.update(overrides)
    return ParentContext(**values)


@pytest.fixture
async def clean_background_task():
    await task_manager.shutdown_background()
    task_manager._active_task = None
    task_manager._active_question = None
    yield
    await task_manager.shutdown_background()
    task_manager._active_task = None
    task_manager._active_question = None


def test_mid_run_handler_schedules_instead_of_blocking():
    parent = _parent_context()
    with (
        patch.object(side_query, "resolve_model_name", return_value="gpt-5"),
        patch(
            "code_puppy.plugins.btw.register_callbacks.capture_parent_context",
            return_value=parent,
        ) as capture,
        patch("code_puppy.messaging.run_ui.is_run_active", return_value=True),
        patch(
            "code_puppy.plugins.btw.register_callbacks.start_background",
            return_value=True,
        ) as start,
        patch.object(side_query, "ask_blocking") as blocking,
    ):
        assert _handle_custom_command("/btw explain this run", "btw") is True

    capture.assert_called_once_with("gpt-5", require_active_prompt=True)
    start.assert_called_once_with("gpt-5", "explain this run", parent)
    blocking.assert_not_called()


def test_cancel_command_never_reaches_model():
    with (
        patch(
            "code_puppy.plugins.btw.register_callbacks.cancel_background",
            return_value=True,
        ) as cancel,
        patch.object(side_query, "resolve_model_name") as resolve,
    ):
        assert _handle_custom_command("/btw cancel", "btw") is True
    cancel.assert_called_once_with()
    resolve.assert_not_called()


@pytest.mark.asyncio
async def test_background_query_emits_answer_and_clears_state(clean_background_task):
    started = asyncio.Event()
    release = asyncio.Event()

    async def fake_ask(*_args, **_kwargs):
        started.set()
        await release.wait()
        return "background answer"

    with (
        patch.object(side_query, "_ask", fake_ask),
        patch.object(inline_view, "emit_fallback") as emit,
        patch("code_puppy.messaging.emit_info"),
    ):
        assert task_manager.start_background(
            "gpt-5", "background question", _parent_context()
        )
        task = task_manager._active_task
        assert task is not None
        await started.wait()
        assert task_manager.is_running()
        release.set()
        await task

    emit.assert_called_once_with("background question", "background answer")
    assert not task_manager.is_running()


@pytest.mark.asyncio
async def test_stale_origin_discards_answer(clean_background_task):
    async def fake_ask(*_args, **_kwargs):
        return "answer for old context"

    context = _parent_context(
        origin_agent_id="old-agent",
        origin_session_name="old-session",
    )
    with (
        patch.object(side_query, "_ask", fake_ask),
        patch.object(task_manager, "_origin_is_current", return_value=False),
        patch.object(inline_view, "emit_fallback") as emit,
        patch("code_puppy.messaging.emit_info"),
        patch("code_puppy.messaging.emit_warning") as warning,
    ):
        assert task_manager.start_background("gpt-5", "q", context)
        task = task_manager._active_task
        assert task is not None
        await task

    emit.assert_not_called()
    warning.assert_called_once()


def test_agent_identity_is_checked_without_a_named_session():
    context = _parent_context(
        origin_agent_id="old-agent",
        origin_session_name=None,
    )
    with patch(
        "code_puppy.agents.agent_manager.get_current_agent",
        return_value=type("Agent", (), {"id": "new-agent"})(),
    ):
        assert task_manager._origin_is_current(context) is False


@pytest.mark.asyncio
async def test_background_render_failure_is_reported(clean_background_task):
    async def fake_ask(*_args, **_kwargs):
        return "answer"

    with (
        patch.object(side_query, "_ask", fake_ask),
        patch.object(
            inline_view,
            "emit_fallback",
            side_effect=RuntimeError("renderer unavailable"),
        ),
        patch("code_puppy.messaging.emit_info"),
        patch("code_puppy.messaging.emit_error") as emit_error,
    ):
        assert task_manager.start_background("gpt-5", "q", _parent_context())
        task = task_manager._active_task
        assert task is not None
        await task

    emit_error.assert_called_once()
    assert not task_manager.is_running()


@pytest.mark.asyncio
async def test_background_cancel_reaches_provider(clean_background_task):
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def fake_ask(*_args, **_kwargs):
        started.set()
        try:
            await asyncio.sleep(10)
        finally:
            cancelled.set()

    with (
        patch.object(side_query, "_ask", fake_ask),
        patch("code_puppy.messaging.emit_info"),
    ):
        assert task_manager.start_background("gpt-5", "q", _parent_context())
        task = task_manager._active_task
        assert task is not None
        await started.wait()
        assert task_manager.cancel_background()
        await task

    assert cancelled.is_set()
    assert not task_manager.is_running()
