"""One-shot, context-aware model query backing the `/btw` command.

The query gets a point-in-time copy of the foreground prompt and message
history, but runs through a throwaway ``pydantic_ai.Agent`` with no tools or
history processors. Its result is never assigned to the parent agent, so the
question and answer remain outside the main conversation.

Threading note: ``handle_command`` executes synchronously inside the running
main event loop. Idle `/btw` therefore hops to a worker thread and gives the
query its own loop. Mid-run queries are scheduled directly by ``task_manager``.
"""

from __future__ import annotations

import asyncio
import logging
import queue
import threading
import time
from dataclasses import dataclass
from typing import Any

from code_puppy.i18n import t

from .context import ParentContext, capture_parent_context

logger = logging.getLogger(__name__)

QUERY_TIMEOUT_S = 180.0

# Model-facing instructions are deliberately not localized: translating them
# would change the side agent's behavior rather than the user's display.
_SIDE_QUERY_PROMPT = (
    "<side-question>\n"
    "Answer this quick side question using the foreground conversation "
    "snapshot as context. Do not continue the foreground task. You have no "
    "tools, so do not claim to inspect or change anything. Give one direct, "
    "self-contained response with no follow-up question.\n{active_prompt}"
    "Question: {question}\n"
    "</side-question>"
)


class SideQueryTimeout(TimeoutError):
    """Raised when the provider call exceeds the `/btw` deadline."""


def _timeout_message(timeout_s: float) -> str:
    return t("btw.error.timeout", seconds=f"{timeout_s:g}")


def resolve_model_name() -> str | None:
    """Use the foreground's resolved model, then configured/global fallback."""
    try:
        from code_puppy.agents.agent_manager import get_current_agent

        agent = get_current_agent()
        # The builder may have fallen back when a configured provider failed.
        # Match the model the foreground actually uses, not the broken request.
        resolved = getattr(agent, "_last_model_name", None)
        if resolved:
            return resolved
        configured = agent.get_model_name()
        if configured:
            return configured
    except Exception:
        logger.debug("btw: agent model lookup failed", exc_info=True)
    try:
        from code_puppy.config import get_global_model_name

        return get_global_model_name()
    except Exception:
        logger.debug("btw: global model lookup failed", exc_info=True)
        return None


def _build_side_prompt(question: str, context: ParentContext) -> str:
    active_prompt = ""
    if context.active_prompt and not context.active_prompt_in_history:
        active_prompt = (
            "The foreground request currently in progress is:\n"
            f"<foreground-request>{context.active_prompt}</foreground-request>\n"
        )
    return _SIDE_QUERY_PROMPT.format(
        active_prompt=active_prompt,
        question=question,
    )


@dataclass(frozen=True)
class _PreparedQuery:
    agent: Any
    user_prompt: str
    message_history: list[Any]


def _prepare_query(
    model_name: str,
    question: str,
    context: ParentContext,
    cancel_event: threading.Event | None = None,
    deadline: float | None = None,
) -> _PreparedQuery:
    """Perform config, OAuth, and model construction off the foreground loop."""
    from pydantic_ai import Agent

    from code_puppy.model_factory import ModelFactory, make_model_settings
    from code_puppy.model_utils import prepare_prompt_for_model

    def check_cancelled() -> None:
        if (cancel_event is not None and cancel_event.is_set()) or (
            deadline is not None and time.monotonic() >= deadline
        ):
            raise SideQueryTimeout(t("btw.error.setup_timeout"))

    history = list(context.message_history)
    check_cancelled()
    models_config = ModelFactory.load_config()
    check_cancelled()
    if model_name not in models_config:
        raise ValueError(t("btw.error.model_missing", model=model_name))

    model = ModelFactory.get_model(model_name, models_config)
    check_cancelled()
    if model is None:
        raise RuntimeError(t("btw.error.model_init", model=model_name))

    side_prompt = _build_side_prompt(question, context)
    use_exact_instructions = context.prepared_instructions is not None
    if not history and model_name.startswith("claude-code"):
        # Claude Code OAuth moves the real system prompt into its first user
        # message; the exact static Agent instructions alone are insufficient.
        use_exact_instructions = False

    if use_exact_instructions:
        instructions = context.prepared_instructions or ""
        user_prompt = side_prompt
    else:
        prepared = prepare_prompt_for_model(
            model_name,
            context.system_prompt,
            side_prompt,
            prepend_system_to_user=not history,
        )
        instructions = prepared.instructions
        user_prompt = prepared.user_prompt
    check_cancelled()
    agent = Agent(
        model=model,
        instructions=instructions,
        # One response means one provider request. Retrying here would either
        # violate that contract or immediately hit the request limit.
        retries=0,
        tools=(),
        builtin_tools=(),
        toolsets=[],
        # Preserve model-specific compatibility (especially Anthropic thinking
        # budgets). Concision is enforced by the side prompt, not an unsafe
        # generic max-token cap.
        model_settings=make_model_settings(model_name),
    )
    check_cancelled()
    return _PreparedQuery(agent, user_prompt, history)


async def _run_prepared(prepared: _PreparedQuery) -> str:
    from pydantic_ai import UsageLimits

    result = await prepared.agent.run(
        prepared.user_prompt,
        # Always pass a new list. Pydantic AI may extend its local history,
        # but it can never append into the parent list.
        message_history=prepared.message_history,
        usage_limits=UsageLimits(request_limit=1),
    )
    return str(result.output)


async def _await_daemon_call(
    function: Any,
    *args: Any,
    thread_name: str,
) -> Any:
    """Await synchronous setup without enrolling it in loop shutdown.

    ``asyncio.to_thread`` uses the loop's default executor, and
    ``asyncio.run`` waits for every default-executor worker during shutdown.
    Provider OAuth/config setup is synchronous and not forcibly cancellable,
    so a daemon thread is the only way to preserve prompt cancellation and
    fast CLI exit while that setup unwinds.
    """
    loop = asyncio.get_running_loop()
    future: asyncio.Future[Any] = loop.create_future()

    def deliver(succeeded: bool, value: object) -> None:
        if future.done():
            return
        if succeeded:
            future.set_result(value)
        elif isinstance(value, Exception):
            future.set_exception(value)
        else:
            future.set_exception(RuntimeError(str(value)))

    def run_worker() -> None:
        try:
            outcome = (True, function(*args))
        except BaseException as exc:
            outcome = (False, exc)
        try:
            loop.call_soon_threadsafe(deliver, *outcome)
        except RuntimeError:
            # The owning CLI loop can close immediately after cancellation.
            # A late synchronous setup result then has nowhere to be delivered.
            return

    threading.Thread(
        target=run_worker,
        name=thread_name,
        daemon=True,
    ).start()
    return await future


async def _ask(
    model_name: str,
    question: str,
    parent_context: ParentContext | None = None,
    timeout_s: float = QUERY_TIMEOUT_S,
) -> str:
    """Run one tool-free request against a copied foreground context."""
    cancel_event = threading.Event()
    deadline = time.monotonic() + max(0.0, timeout_s)
    try:
        async with asyncio.timeout(timeout_s):
            context = parent_context or await _await_daemon_call(
                capture_parent_context,
                model_name,
                thread_name="btw-context-snapshot",
            )
            # ModelFactory's OAuth refresh paths can perform synchronous HTTP.
            # Keep those calls off the foreground event loop so `/btw` cannot
            # freeze the main stream while a token is refreshed.
            prepared = await _await_daemon_call(
                _prepare_query,
                model_name,
                question,
                context,
                cancel_event,
                deadline,
                thread_name="btw-query-setup",
            )
            return await _run_prepared(prepared)
    except asyncio.CancelledError:
        cancel_event.set()
        raise
    except TimeoutError as exc:
        cancel_event.set()
        raise SideQueryTimeout(_timeout_message(timeout_s)) from exc


def ask_blocking(
    model_name: str,
    question: str,
    parent_context: ParentContext | None = None,
    timeout_s: float = QUERY_TIMEOUT_S,
) -> str:
    """Run the one-shot query on a worker thread; block until answered.

    A daemon thread gives synchronous model setup a hard wall-clock cap. The
    cancellation flag prevents a late setup result from starting a provider
    request after the caller has already timed out.
    """
    context = parent_context or capture_parent_context(model_name)
    result_queue: queue.Queue[tuple[bool, object]] = queue.Queue(maxsize=1)
    cancel_event = threading.Event()
    deadline = time.monotonic() + max(0.0, timeout_s)

    def run_worker() -> None:
        try:
            prepared = _prepare_query(
                model_name,
                question,
                context,
                cancel_event,
                deadline,
            )
            remaining = deadline - time.monotonic()
            if remaining <= 0 or cancel_event.is_set():
                raise SideQueryTimeout(_timeout_message(timeout_s))

            async def run_with_deadline() -> str:
                try:
                    async with asyncio.timeout(remaining):
                        return await _run_prepared(prepared)
                except TimeoutError as exc:
                    raise SideQueryTimeout(_timeout_message(timeout_s)) from exc

            result_queue.put((True, asyncio.run(run_with_deadline())))
        except BaseException as exc:
            result_queue.put((False, exc))

    worker = threading.Thread(
        target=run_worker,
        name="btw-blocking-query",
        daemon=True,
    )
    worker.start()
    worker.join(max(0.0, timeout_s))
    if worker.is_alive():
        # The daemon may still be unwinding a synchronous OAuth refresh. Its
        # cancellation flag prevents it from starting the model request after
        # setup returns, and the caller never waits beyond the advertised cap.
        cancel_event.set()
        raise SideQueryTimeout(_timeout_message(timeout_s))

    try:
        succeeded, value = result_queue.get_nowait()
    except queue.Empty as exc:
        raise RuntimeError(t("btw.error.worker_no_result")) from exc
    if succeeded:
        return str(value)
    if isinstance(value, Exception):
        raise value
    if isinstance(value, BaseException):
        raise RuntimeError(
            t("btw.error.worker_aborted", error_type=type(value).__name__)
        ) from value
    raise RuntimeError(str(value))


__all__ = [
    "QUERY_TIMEOUT_S",
    "SideQueryTimeout",
    "_ask",
    "ask_blocking",
    "resolve_model_name",
]
