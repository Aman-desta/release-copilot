"""Short-term memory (P2): keep a worker's conversation inside its context budget.

A worker's messages grow with every tool turn. Before each model call the conversation is **compacted**: the system
prompt and the task stay, then as many of the most recent tool turns as fit (an ``AIMessage`` and the
``ToolMessage``s answering it are kept or dropped together: the model API rejects a tool result without its call).
The latest turn is always kept. What was dropped is summarised **by code**, in one note: which tools were called with
which arguments. No model call, so it costs nothing and can't invent anything; the evidence those calls returned is
already in the worker's state (its report reads the full conversation, not the compacted view).
"""

from collections.abc import Sequence

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.messages.utils import count_tokens_approximately


def _turns(messages: Sequence[BaseMessage]) -> list[list[BaseMessage]]:
    turns: list[list[BaseMessage]] = []
    for m in messages:
        if isinstance(m, AIMessage) or not turns:
            turns.append([m])
        else:
            turns[-1].append(m)
    return turns


def _call_summary(turn: list[BaseMessage]) -> list[str]:
    first = turn[0]
    if not isinstance(first, AIMessage) or not first.tool_calls:
        return []
    return [f"{c['name']}({', '.join(f'{k}={v!r}' for k, v in c['args'].items())})" for c in first.tool_calls]


def compact_messages(messages: Sequence[BaseMessage], max_tokens: int, *, head: int = 2) -> list[BaseMessage]:
    """``messages`` if they fit in ``max_tokens``; otherwise the first ``head`` (system prompt, task), a note on
    what was trimmed, and the most recent whole turns that fit (at least the last one)."""
    if count_tokens_approximately(messages) <= max_tokens or len(messages) <= head:
        return list(messages)
    first, turns = list(messages[:head]), _turns(messages[head:])
    budget = max_tokens - count_tokens_approximately(first) - 60  # the note's own size, roughly
    kept: list[list[BaseMessage]] = []
    for turn in reversed(turns):
        size = count_tokens_approximately(turn)
        if kept and size > budget:
            break
        kept.insert(0, turn)
        budget -= size
    dropped = turns[: len(turns) - len(kept)]
    if not dropped:
        return list(messages)
    calls = [c for t in dropped for c in _call_summary(t)]
    note = HumanMessage(
        f"(Context trimmed: {len(dropped)} earlier tool turn(s) are not shown. Calls made: {'; '.join(calls) or 'none'}. "
        "Their evidence is already recorded; call a tool again only if you need its details.)"
    )
    return [*first, note, *(m for t in kept for m in t)]
