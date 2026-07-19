"""Inline rendering for `/btw` answers (Claude Code style).

At the idle TTY prompt the blocking handler owns the terminal, so it can paint
a dismissible answer directly. Mid-run queries return from the short pause
window immediately and publish their eventual answer through ``emit_fallback``
instead; that path is serialized by the normal transcript renderer.
"""

from __future__ import annotations

import logging
import os
import sys
import time

from code_puppy.i18n import t

logger = logging.getLogger(__name__)

DISMISS_TIMEOUT_S = 120.0
_DISMISS_KEYS = (b" ", b"\r", b"\n", b"\x1b")
_INDENT = (0, 0, 0, 2)  # answer block: two-cell left inset
_headless_cli_mode = False


def set_headless_cli_mode(enabled: bool) -> None:
    """Record whether core selected one-shot `-p` execution."""
    global _headless_cli_mode
    _headless_cli_mode = enabled


def is_tty() -> bool:
    if _headless_cli_mode or os.getenv("CODE_PUPPY_NO_TUI") == "1":
        return False
    try:
        return sys.stdin.isatty() and sys.stdout.isatty()
    except Exception:
        return False


def _console():
    from rich.console import Console

    return Console()


def show_asking(question: str, model_name: str) -> None:
    """Echo the question and a progress line before the query blocks."""
    from rich.padding import Padding
    from rich.text import Text

    console = _console()
    question_line = Text()
    question_line.append("/btw", style="bold yellow")
    question_line.append(" ")
    question_line.append(question, style="dim")

    console.print()
    console.print(question_line)
    console.print(
        Padding(Text(t("btw.inline.asking", model=model_name), style="dim"), _INDENT)
    )


def show_answer(answer: str) -> None:
    """Render the answer inline as Markdown, plus the dismiss hint."""
    from rich.markdown import Markdown
    from rich.padding import Padding
    from rich.text import Text

    console = _console()
    console.print()
    console.print(Padding(Markdown(answer), _INDENT))
    console.print()
    console.print(Padding(Text(t("btw.inline.dismiss_hint"), style="dim"), _INDENT))


def wait_for_dismiss(timeout_s: float = DISMISS_TIMEOUT_S) -> None:
    """Block until Space / Enter / Esc, or auto-dismiss on timeout.

    Never raises. Skips waiting entirely when a raw key can't be read
    (no termios/msvcrt, weird stdin) — better to resume than to hang.
    """
    if not is_tty():
        return
    try:
        _wait_key_posix(timeout_s)
        return
    except ImportError:
        pass
    except Exception:
        logger.debug("btw: posix key wait failed", exc_info=True)
        return
    try:
        _wait_key_windows(timeout_s)
    except Exception:
        logger.debug("btw: windows key wait failed", exc_info=True)


def _wait_key_posix(timeout_s: float) -> None:
    import select
    import termios
    import tty

    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        deadline = time.monotonic() + timeout_s
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            ready, _, _ = select.select([fd], [], [], min(remaining, 0.5))
            if ready and os.read(fd, 1) in _DISMISS_KEYS:
                return
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def _wait_key_windows(timeout_s: float) -> None:
    import msvcrt

    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if msvcrt.kbhit() and msvcrt.getch() in _DISMISS_KEYS:
            return
        time.sleep(0.05)


def emit_fallback(question: str, answer: str) -> None:
    """Render a substantive transcript answer through the message queue.

    ``AGENT_RESPONSE`` is intentionally used instead of ``INFO`` so output
    density and informational-message settings cannot hide the answer.
    """
    from code_puppy.messaging import emit_agent_response

    emit_agent_response(f"**/btw** {question}\n\n{answer}")


__all__ = [
    "DISMISS_TIMEOUT_S",
    "emit_fallback",
    "is_tty",
    "set_headless_cli_mode",
    "show_answer",
    "show_asking",
    "wait_for_dismiss",
]
