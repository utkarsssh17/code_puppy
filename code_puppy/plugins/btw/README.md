# `/btw`

Ask one side question using the current conversation as context without adding
the question or answer to the foreground agent's history.

```text
/btw <question>
/btw cancel
```

The plugin takes a bounded copy of the current system prompt, completed message
history, and the in-flight user prompt. Large entries and older middle turns
may be dropped so copied history uses at most 75% of the model context window,
leaving best-effort headroom for instructions, the side question, and output.
It sends that snapshot through a fresh Pydantic AI agent with empty toolsets
and a one-request limit. The returned messages stay local to that throwaway
agent.

At the idle prompt, Code Puppy waits and shows a dismissible inline answer. If
the foreground agent is running, `/btw` schedules the side request and returns
from the slash-command pause window immediately; the answer is emitted safely
through the transcript when ready. Only one background side query runs at a
time. A query has a 180-second deadline, application shutdown cancels any
remaining query, and an answer is discarded if its originating agent or
session changed while it was running.

`/btw` is currently an interactive terminal feature. It fails closed over ACP,
where the custom-command hook does not expose the invoking session's agent and
using the terminal-global agent could copy context from another conversation.
