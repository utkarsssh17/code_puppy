"""Lifecycle for a `/btw` query launched during a foreground run."""

from __future__ import annotations

import asyncio

from code_puppy.i18n import t

from .context import ParentContext

_active_task: asyncio.Task[None] | None = None
_active_question: str | None = None


def is_running() -> bool:
    task = _active_task
    return task is not None and not task.done()


def _origin_is_current(parent_context: ParentContext) -> bool:
    """Keep late answers out of a newly cleared/switched conversation."""
    if (
        parent_context.origin_agent_id is None
        and parent_context.origin_session_name is None
    ):
        return True  # Test/third-party contexts can omit correlation fields.
    try:
        from code_puppy.agents.agent_manager import get_current_agent
        from code_puppy.config import get_current_session_name

        if (
            parent_context.origin_agent_id is not None
            and get_current_agent().id != parent_context.origin_agent_id
        ):
            return False
        return (
            parent_context.origin_session_name is None
            or get_current_session_name() == parent_context.origin_session_name
        )
    except Exception:
        return False


async def _run_background(
    model_name: str,
    question: str,
    parent_context: ParentContext,
) -> None:
    from code_puppy.messaging import emit_error

    from . import inline_view
    from .side_query import _ask

    task = asyncio.current_task()
    try:
        answer = await _ask(model_name, question, parent_context)
        if _origin_is_current(parent_context):
            inline_view.emit_fallback(question, answer)
        else:
            from code_puppy.messaging import emit_warning

            emit_warning(t("btw.background.stale"))
    except asyncio.CancelledError:
        return
    except Exception as exc:
        emit_error(
            t(
                "btw.failed",
                error_type=type(exc).__name__,
                error=str(exc),
            )
        )
    finally:
        global _active_task, _active_question
        if _active_task is task:
            _active_task = None
            _active_question = None


def start_background(
    model_name: str,
    question: str,
    parent_context: ParentContext,
) -> bool:
    """Schedule a side query and return before its provider call starts."""
    from code_puppy.messaging import emit_info, emit_warning

    global _active_task, _active_question
    if is_running():
        emit_warning(t("btw.background.busy", question=_active_question or ""))
        return False

    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        emit_warning(t("btw.background.no_loop"))
        return False

    task = loop.create_task(
        _run_background(model_name, question, parent_context),
        name="btw-side-query",
    )
    _active_task = task
    _active_question = question
    emit_info(t("btw.background.started", model=model_name))
    return True


def cancel_background() -> bool:
    """Cancel the active side query, if any."""
    from code_puppy.messaging import emit_info

    if not is_running():
        emit_info(t("btw.background.none"))
        return False
    assert _active_task is not None
    _active_task.cancel()
    emit_info(t("btw.background.cancelled"))
    return True


async def shutdown_background() -> None:
    """Cancel and reap a query during graceful application shutdown."""
    task = _active_task
    if task is None or task.done():
        return
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)


__all__ = [
    "cancel_background",
    "is_running",
    "shutdown_background",
    "start_background",
]
