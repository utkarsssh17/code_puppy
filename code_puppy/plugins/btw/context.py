"""Capture an immutable-enough snapshot of the foreground conversation.

The side agent receives copies of the parent message list and prompt text. It
never receives the ``BaseAgent`` itself, so a side run cannot commit messages,
compact history, consume steers, or otherwise mutate the foreground session.
"""

from __future__ import annotations

import logging
import threading
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from code_puppy.i18n import t

logger = logging.getLogger(__name__)

_SIDE_CONTEXT_FRACTION = 0.75


@dataclass(frozen=True)
class ParentContext:
    """Point-in-time context used by one `/btw` model call."""

    system_prompt: str
    message_history: tuple[Any, ...]
    active_prompt: str | None = None
    active_prompt_in_history: bool = False
    prepared_instructions: str | None = None
    origin_agent_id: str | None = None
    origin_session_name: str | None = None


class ContextSnapshotError(RuntimeError):
    """Raised when `/btw` cannot safely capture the parent context."""


_prompt_lock = threading.RLock()
_active_prompt: str | None = None
_active_session_id: str | None = None
_active_history_size: int | None = None


def is_acp_mode() -> bool:
    """Return whether commands are being served through an ACP connection.

    ACP sessions own separate agents, but the custom-command callback does not
    receive the invoking session or agent. `/btw` must therefore fail closed
    there instead of copying the unrelated terminal-global agent.
    """
    try:
        from code_puppy.plugins.acp import state

        return state.get_connection() is not None
    except Exception:
        return False


def _is_non_foreground_run() -> bool:
    """Exclude sub-agents and nested safety/judge runs from prompt state."""
    try:
        from code_puppy.tools.subagent_context import is_subagent

        if is_subagent():
            return True
    except Exception:
        logger.debug("btw: sub-agent prompt check failed", exc_info=True)
    try:
        from code_puppy.agents import _runtime

        # run_with_mcp increments before firing callbacks: 1 is the top-level
        # interactive run; 2+ is a nested ShellSafety-style run.
        return _runtime._active_run_depth > 1
    except Exception:
        return False


def track_user_prompt(prompt: str, session_id: str | None = None) -> None:
    """Remember the foreground prompt before its first model call.

    Completed model steps are checkpointed into ``BaseAgent`` history, but a
    `/btw` submitted during the very first streaming step can arrive before
    that checkpoint exists. This hook closes that small visibility gap.
    """
    if is_acp_mode() or _is_non_foreground_run():
        return None

    history_size: int | None = None
    try:
        from code_puppy.agents.agent_manager import get_current_agent

        history_size = len(get_current_agent().get_message_history() or [])
    except Exception:
        logger.debug("btw: prompt history baseline failed", exc_info=True)

    global _active_history_size, _active_prompt, _active_session_id
    with _prompt_lock:
        _active_prompt = prompt
        _active_session_id = session_id
        _active_history_size = history_size
    return None


def clear_user_prompt(
    _agent_name: str,
    _model_name: str,
    session_id: str | None = None,
    *_args: Any,
    **_kwargs: Any,
) -> None:
    """Forget the in-flight prompt when its foreground run ends."""
    if is_acp_mode() or _is_non_foreground_run():
        return None
    global _active_history_size, _active_prompt, _active_session_id
    with _prompt_lock:
        if _active_session_id is not None and session_id != _active_session_id:
            return None
        _active_prompt = None
        _active_session_id = None
        _active_history_size = None
    return None


def _snapshot_active_prompt() -> tuple[str | None, int | None]:
    with _prompt_lock:
        return _active_prompt, _active_history_size


def _checkpointed_prompt_message_ids(
    history: list[Any],
    active_prompt: str | None,
    baseline_size: int | None,
) -> set[int]:
    """Check only messages added after prompt submission.

    Looking across the whole conversation is subtly wrong when a user repeats
    an earlier prompt: the old match would hide the genuinely in-flight one.
    Object identity lets us re-check after pruning/budgeting changes indices.
    """
    if not active_prompt or baseline_size is None or len(history) <= baseline_size:
        return set()
    matches: set[int] = set()
    for message in history[baseline_size:]:
        for part in getattr(message, "parts", ()) or ():
            if getattr(part, "part_kind", None) != "user-prompt":
                continue
            content = getattr(part, "content", None)
            if not isinstance(content, str):
                continue
            if content == active_prompt or content.endswith(f"\n\n{active_prompt}"):
                matches.add(id(message))
    return matches


def _build_system_prompt(agent: Any, model_name: str) -> str:
    """Mirror the foreground agent's pre-provider system-prompt assembly."""
    prompt = agent.get_full_system_prompt()

    from code_puppy.agents._builder import load_puppy_rules

    puppy_rules = load_puppy_rules()
    if puppy_rules:
        prompt += f"\n{puppy_rules}"

    from code_puppy.tools import (
        EXTENDED_THINKING_PROMPT_NOTE,
        has_extended_thinking_active,
    )

    if has_extended_thinking_active(model_name):
        prompt += EXTENDED_THINKING_PROMPT_NOTE
    return prompt


def _get_prepared_instructions(agent: Any) -> str | None:
    """Read the exact static instructions already installed on the main agent."""
    pydantic_agent = getattr(agent, "_code_generation_agent", None)
    values = getattr(pydantic_agent, "_instructions", None)
    if not values or not all(isinstance(value, str) for value in values):
        return None
    return "\n".join(values)


def _budget_history(history: list[Any], model_name: str) -> list[Any]:
    """Cap copied history at 75% of the model context.

    The remaining quarter is best-effort headroom for exact system
    instructions, the new side question, and model output; those fixed costs
    are not included in this history-only estimate. We preserve the oldest
    request (which carries first-turn instructions for some providers) plus
    the newest tail, then prune tool pairs split at the truncation boundary.
    """
    from code_puppy.agents._history import (
        estimate_tokens_for_message,
        filter_huge_messages,
        prune_interrupted_tool_calls,
    )
    from code_puppy.model_factory import ModelFactory

    original_first = history[0] if history else None
    filtered = filter_huge_messages(history, model_name)
    if not filtered:
        return []
    try:
        model_config = ModelFactory.load_config().get(model_name, {})
        context_length = int(model_config.get("context_length", 128000))
    except Exception:
        context_length = 128000
    budget = max(1, int(context_length * _SIDE_CONTEXT_FRACTION))
    if sum(estimate_tokens_for_message(msg, model_name) for msg in filtered) <= budget:
        return filtered

    # Some transports (currently Claude Code OAuth) place the real system
    # prompt in the first request. If the generic huge-message filter removed
    # that request, fall back to an empty history; capture_parent_context will
    # then rebuild the system-bearing first turn instead of sending an unsafe
    # partial transcript.
    if filtered[0] is not original_first:
        return []

    first = filtered[0]
    kept_reversed: list[Any] = []
    used = estimate_tokens_for_message(first, model_name)
    if used > budget:
        return []
    for message in reversed(filtered[1:]):
        message_tokens = estimate_tokens_for_message(message, model_name)
        if used + message_tokens > budget:
            break
        kept_reversed.append(message)
        used += message_tokens
    return prune_interrupted_tool_calls([first, *reversed(kept_reversed)])


def capture_parent_context(
    model_name: str,
    *,
    require_active_prompt: bool = False,
) -> ParentContext:
    """Snapshot the current agent's prompt and valid, completed history."""
    active_prompt, baseline_size = _snapshot_active_prompt()
    if require_active_prompt and active_prompt is None:
        raise ContextSnapshotError(t("btw.error.active_prompt_unavailable"))

    try:
        from code_puppy.agents.agent_manager import get_current_agent
        from code_puppy.agents._compaction import _strip_empty_thinking_parts
        from code_puppy.agents._history import (
            prune_interrupted_tool_calls,
            sanitize_tool_call_ids,
        )

        agent = get_current_agent()
    except Exception as exc:
        raise ContextSnapshotError(t("btw.error.agent_unavailable")) from exc

    try:
        # Deep-copy before pruning: the side request cannot mutate nested
        # message parts even if a future Pydantic AI version normalizes them
        # in-place. If a plugin put an uncopyable object into history, fail
        # honestly rather than answering while claiming context was copied.
        history = deepcopy(list(agent.get_message_history() or []))
        checkpointed_prompt_ids = _checkpointed_prompt_message_ids(
            history,
            active_prompt,
            baseline_size,
        )
        history = prune_interrupted_tool_calls(history)
        history, _ = _strip_empty_thinking_parts(history)
        history = sanitize_tool_call_ids(history)
        history = _budget_history(history, model_name)
    except Exception as exc:
        raise ContextSnapshotError(t("btw.error.history_copy")) from exc

    try:
        prepared_instructions = _get_prepared_instructions(agent)
    except Exception:
        # Third-party agents can expose instruction properties with custom
        # accessors. Falling back to normal prompt assembly is still safe.
        logger.debug("btw: prepared instruction lookup failed", exc_info=True)
        prepared_instructions = None
    try:
        # Once the main agent is built, its exact prepared instructions avoid
        # rerunning timestamp/environment-sensitive load_prompt callbacks. The
        # raw form is still needed on a first-turn Claude Code OAuth request,
        # where protocol rules move it into the user message.
        system_prompt = (
            ""
            if history and prepared_instructions is not None
            else _build_system_prompt(agent, model_name)
        )
    except Exception as exc:
        raise ContextSnapshotError(t("btw.error.system_prompt_copy")) from exc

    try:
        from code_puppy.config import get_current_session_name

        origin_session_name = get_current_session_name()
        origin_agent_id = getattr(agent, "id", None)
    except Exception as exc:
        raise ContextSnapshotError(t("btw.error.origin_identity")) from exc

    return ParentContext(
        system_prompt=system_prompt,
        message_history=tuple(history),
        active_prompt=active_prompt,
        active_prompt_in_history=any(
            id(message) in checkpointed_prompt_ids for message in history
        ),
        prepared_instructions=prepared_instructions,
        origin_agent_id=origin_agent_id,
        origin_session_name=origin_session_name,
    )


__all__ = [
    "ParentContext",
    "ContextSnapshotError",
    "capture_parent_context",
    "clear_user_prompt",
    "is_acp_mode",
    "track_user_prompt",
]
