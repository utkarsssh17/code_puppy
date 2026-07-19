"""Plugin: `/btw` — ask a quick side question without derailing the task.

Runs an independent, single-turn model query with a snapshot of the current
conversation. The throwaway agent has no tools or history processors, and its
result is never committed to the parent history.

When invoked mid-run, the callback snapshots context and schedules the side
request before returning. The normal slash-command pause window therefore
closes immediately and the foreground continues while `/btw` waits.

Usage:
    /btw <question>     One-shot side query, answer shown inline
    /btw cancel         Cancel the active background side query
    /btw --help         Show usage
"""

from __future__ import annotations

from typing import Any, List, Optional, Tuple

from code_puppy.callbacks import register_callback
from code_puppy.i18n import t

from .context import (
    ContextSnapshotError,
    capture_parent_context,
    clear_user_prompt,
    is_acp_mode,
    track_user_prompt,
)
from .task_manager import cancel_background, shutdown_background, start_background

COMMAND_NAME = "btw"


def _handle_cli_args(args: Any) -> None:
    """Keep one-shot `-p` invocations on the non-interactive render path."""
    from . import inline_view

    inline_view.set_headless_cli_mode(bool(getattr(args, "prompt", None)))
    return None


def _custom_help() -> List[Tuple[str, str]]:
    if is_acp_mode():
        return []
    return [
        (
            COMMAND_NAME,
            t("btw.help"),
        )
    ]


def _parse_question(command: str) -> Optional[str]:
    """Return the question text, or None if usage was shown instead."""
    parts = command.split(maxsplit=1)
    question = parts[1].strip() if len(parts) == 2 else ""
    if not question or question in {"--help", "-h", "help"}:
        from code_puppy.messaging import emit_info

        emit_info(t("btw.usage"))
        return None
    return question


def _handle_custom_command(command: str, name: str) -> Optional[bool]:
    if name != COMMAND_NAME:
        return None

    if is_acp_mode():
        from code_puppy.messaging import emit_error

        emit_error(t("btw.acp_unsupported"))
        return True

    question = _parse_question(command)
    if question is None:
        return True

    if question == "cancel":
        cancel_background()
        return True

    from code_puppy.messaging import emit_error, emit_info

    from . import inline_view
    from .side_query import ask_blocking, resolve_model_name

    model_name = resolve_model_name()
    if not model_name:
        emit_error(t("btw.no_model"))
        return True

    from code_puppy.messaging.run_ui import is_run_active

    running = is_run_active()
    try:
        parent_context = capture_parent_context(
            model_name,
            require_active_prompt=running,
        )
    except ContextSnapshotError as exc:
        emit_error(t("btw.context_failed", error=str(exc)))
        return True

    # A mid-run command is dispatched inside a short pause window. Schedule
    # the provider call and return now so run_ui can resume the foreground.
    if running:
        start_background(model_name, question, parent_context)
        return True

    tty = inline_view.is_tty()
    if tty:
        inline_view.show_asking(question, model_name)
    else:
        emit_info(t("btw.asking", model=model_name))

    try:
        answer = ask_blocking(model_name, question, parent_context)
    except Exception as exc:
        emit_error(
            t(
                "btw.failed",
                error_type=type(exc).__name__,
                error=str(exc),
            )
        )
        return True

    if tty:
        inline_view.show_answer(answer)
        inline_view.wait_for_dismiss()
    else:
        inline_view.emit_fallback(question, answer)
    return True


register_callback("custom_command", _handle_custom_command)
register_callback("custom_command_help", _custom_help)
register_callback("user_prompt_submit", track_user_prompt)
register_callback("agent_run_end", clear_user_prompt)
register_callback("handle_cli_args", _handle_cli_args)
register_callback("shutdown", shutdown_background)


__all__ = [
    "COMMAND_NAME",
    "_custom_help",
    "_handle_cli_args",
    "_handle_custom_command",
    "_parse_question",
]
