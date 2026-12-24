"""Async ReAct AgentLoop with KV-cache-safe epoch compaction and tool execution."""

from __future__ import annotations

import inspect
import json
import re
import uuid
from collections.abc import AsyncIterator
from typing import Any

from spitha.context.manager import ContextManager, estimate_tokens
from spitha.llm.client import LLMClient, LLMError
from spitha.types import Message, StreamEvent, ToolCall, ToolResult, ToolSpec, TurnTimings

_TOOL_CALL_RE = re.compile(
    r"<tool_call>\s*(.*?)\s*</tool_call>",
    re.DOTALL | re.IGNORECASE,
)
_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.DOTALL)


def parse_fallback_tool_calls(text: str) -> tuple[str, list[ToolCall]]:
    """Extract `<tool_call>{...}</tool_call>` blocks emitted by local LLMs.

    Returns `(cleaned_text, tool_calls)`. Malformed blocks are left untouched
    in the returned text rather than crashing the loop.
    """
    if "<tool_call>" not in text.lower():
        return text, []

    calls: list[ToolCall] = []
    spans_to_remove: list[tuple[int, int]] = []

    for idx, match in enumerate(_TOOL_CALL_RE.finditer(text)):
        raw_inner = _FENCE_RE.sub("", match.group(1).strip()).strip()
        try:
            obj = json.loads(raw_inner)
        except json.JSONDecodeError:
            continue

        if not isinstance(obj, dict):
            continue

        name = obj.get("name")
        if not isinstance(name, str) or not name.strip():
            continue

        raw_args = obj.get("arguments")
        if raw_args is None:
            raw_args = obj.get("args", obj.get("parameters", {}))

        if isinstance(raw_args, str):
            try:
                raw_args = json.loads(raw_args)
            except json.JSONDecodeError:
                raw_args = {"_raw": raw_args}

        arguments = raw_args if isinstance(raw_args, dict) else {"value": raw_args}
        tc_id = str(obj.get("id") or f"xml_call_{idx}_{uuid.uuid4().hex[:6]}")
        calls.append(ToolCall(id=tc_id, name=name.strip(), arguments=arguments))
        spans_to_remove.append(match.span())

    if not spans_to_remove:
        return text, []

    parts: list[str] = []
    cursor = 0
    for start, end in spans_to_remove:
        parts.append(text[cursor:start])
        cursor = end
    parts.append(text[cursor:])
    cleaned = "".join(parts).strip()
    return cleaned, calls


def _fallback_extractive_summary(messages: list[Message], max_chars: int = 1600) -> str:
    """Deterministic fallback summary if LLM-assisted compaction fails."""
    lines: list[str] = []
    for msg in messages:
        snippet = msg.content.strip().replace("\n", " ")
        if len(snippet) > 180:
            snippet = snippet[:177] + "..."
        if msg.tool_calls:
            names = ", ".join(tc.name for tc in msg.tool_calls)
            lines.append(f"- {msg.role}: {snippet} [tools: {names}]".strip())
        elif snippet:
            label = f"{msg.role}({msg.name})" if msg.name else msg.role
            lines.append(f"- {label}: {snippet}")
    joined = "\n".join(lines)
    if len(joined) > max_chars:
        return joined[: max_chars - 3] + "..."
    return joined or "Previous turns compacted."


class AgentLoop:
    """Async ReAct loop coordinating LLMClient, ContextManager, tools, and memory."""

    def __init__(
        self,
        client: LLMClient,
        context: ContextManager,
        tools: Any | None = None,
        memory: Any | None = None,
        *,
        max_steps: int = 30,
        session_id: str | None = None,
        max_preamble_chars: int = 1600,
    ) -> None:
        self.client = client
        self.context = context
        self.tools = tools
        self.memory = memory
        self.max_steps = max_steps
        self.session_id = session_id or uuid.uuid4().hex[:12]
        self.max_preamble_chars = max_preamble_chars
        self.session_timings: list[TurnTimings] = []

        # Populate epoch-1 frozen memory preamble ONCE at initialization.
        if self.memory is not None and not self.context.epoch_preamble and not self.context.messages:
            preamble = self._build_memory_preamble()
            if preamble:
                self.context.set_initial_preamble(preamble)

    def _build_memory_preamble(self) -> str:
        if self.memory is None or not hasattr(self.memory, "build_epoch_preamble"):
            return ""
        fn = self.memory.build_epoch_preamble
        try:
            sig = inspect.signature(fn)
            if "max_chars" in sig.parameters:
                result = fn(max_chars=self.max_preamble_chars)
            else:
                result = fn()
        except (TypeError, ValueError):
            result = fn()
        return str(result or "").strip()

    def _get_tool_definitions(self) -> list[dict[str, Any]]:
        """Return deterministic, sorted OpenAI tool definitions for KV-cache stability."""
        if self.tools is None:
            return []
        if hasattr(self.tools, "openai_tools"):
            raw = self.tools.openai_tools()
            if isinstance(raw, list):
                return raw
        if hasattr(self.tools, "specs"):
            specs: list[ToolSpec] = list(self.tools.specs())
            specs.sort(key=lambda s: s.name)
            return [s.to_openai_tool() for s in specs]
        return []

    async def _execute_tool(self, call: ToolCall) -> ToolResult:
        if self.tools is None or not hasattr(self.tools, "execute"):
            return ToolResult(
                tool_call_id=call.id,
                name=call.name,
                content=f"Error: no tool registry available to execute '{call.name}'.",
                is_error=True,
            )
        try:
            res = self.tools.execute(call)
            if inspect.isawaitable(res):
                res = await res
            if isinstance(res, ToolResult):
                return res
            return ToolResult(
                tool_call_id=call.id,
                name=call.name,
                content=str(res),
            )
        except Exception as exc:  # noqa: BLE001
            return ToolResult(
                tool_call_id=call.id,
                name=call.name,
                content=f"Tool '{call.name}' failed: {exc}",
                is_error=True,
            )

    async def _record_turn_in_memory(self, user_input: str, assistant_output: str) -> None:
        if self.memory is None or not hasattr(self.memory, "record_turn"):
            return
        try:
            res = self.memory.record_turn(user_input, assistant_output)
            if inspect.isawaitable(res):
                await res
        except Exception:  # noqa: BLE001
            pass

    def _record_episode_in_memory(self, epoch: int, summary: str) -> None:
        if self.memory is None or not hasattr(self.memory, "record_episode"):
            return
        try:
            self.memory.record_episode(self.session_id, epoch, summary)
        except Exception:  # noqa: BLE001
            pass

    async def _summarize_messages(self, messages: list[Message]) -> str:
        """Ask the LLM to produce a compact summary of messages being compacted."""
        transcript_lines: list[str] = []
        for m in messages:
            body = m.content.strip()
            if len(body) > 1200:
                body = body[:1197] + "..."
            if m.tool_calls:
                calls = ", ".join(
                    f"{tc.name}({json.dumps(tc.arguments, sort_keys=True)})"
                    for tc in m.tool_calls
                )
                transcript_lines.append(f"{m.role}: {body}\n  tool_calls: {calls}")
            else:
                header = f"{m.role}({m.name})" if m.name else m.role
                transcript_lines.append(f"{header}: {body}")

        transcript = "\n".join(transcript_lines)
        summary_messages = [
            {
                "role": "system",
                "content": (
                    "Summarize the conversation transcript concisely for a fresh context epoch. "
                    "Preserve user goals, decisions, file paths, commands run, errors encountered, "
                    "and pending tasks. Output compact bullet points only."
                ),
            },
            {"role": "user", "content": transcript},
        ]

        chunks: list[str] = []
        try:
            async for ev in self.client.stream_chat(
                summary_messages,
                tools=None,
                temperature=0.2,
                max_tokens=512,
            ):
                if ev.kind == "token":
                    chunks.append(ev.text)
        except Exception:  # noqa: BLE001
            return _fallback_extractive_summary(messages)

        result = "".join(chunks).strip()
        return result or _fallback_extractive_summary(messages)

    async def compact(self) -> AsyncIterator[StreamEvent]:
        """Run discrete epoch compaction and emit a `compaction` StreamEvent."""
        to_summarize = self.context.messages_to_summarize()
        if not to_summarize:
            yield StreamEvent(
                kind="compaction",
                text="Nothing to compact yet.",
                metadata={
                    "old_epoch": self.context.epoch,
                    "new_epoch": self.context.epoch,
                    "dropped_messages": 0,
                    "kept_messages": len(self.context.messages),
                },
            )
            return

        old_epoch = self.context.epoch
        summary = await self._summarize_messages(to_summarize)
        self._record_episode_in_memory(old_epoch, summary)
        new_preamble = self._build_memory_preamble() if self.memory is not None else None
        stats = self.context.compact(summary=summary, new_preamble=new_preamble)
        yield StreamEvent(kind="compaction", text=summary, metadata=stats)

    def clear(self) -> None:
        """Start a fresh conversation epoch, optionally refreshing memory preamble."""
        new_preamble = self._build_memory_preamble() if self.memory is not None else None
        self.context.reset(new_preamble=new_preamble)

    async def run_turn(self, user_input: str) -> AsyncIterator[StreamEvent]:
        """Run a full ReAct user turn, streaming tokens, tool executions, and timings."""
        if self.context.needs_compaction(extra_tokens=estimate_tokens(user_input)):
            async for ev in self.compact():
                yield ev

        self.context.add_user(user_input)
        tool_defs = self._get_tool_definitions()
        last_timings: TurnTimings | None = None

        for _step in range(self.max_steps):
            if _step > 0 and self.context.needs_compaction():
                async for ev in self.compact():
                    yield ev

            tokens_buf: list[str] = []
            native_tool_calls: list[ToolCall] = []
            step_timings: TurnTimings | None = None

            try:
                async for event in self.client.stream_chat(
                    self.context.to_openai_messages(),
                    tools=tool_defs or None,
                ):
                    if event.kind in ("token", "reasoning"):
                        if event.kind == "token":
                            tokens_buf.append(event.text)
                        yield event
                    elif event.kind == "timings" and event.timings is not None:
                        step_timings = event.timings
                    elif event.kind == "done":
                        raw_tcs = event.metadata.get("tool_calls")
                        if isinstance(raw_tcs, list):
                            native_tool_calls = [
                                tc for tc in raw_tcs if isinstance(tc, ToolCall)
                            ]
                        if step_timings is None and event.timings is not None:
                            step_timings = event.timings
            except (LLMError, Exception) as exc:  # noqa: BLE001
                yield StreamEvent(kind="error", text=str(exc))
                yield StreamEvent(kind="done", timings=last_timings)
                return

            assistant_text = "".join(tokens_buf)
            tool_calls = native_tool_calls
            stored_text = assistant_text

            if not tool_calls and assistant_text:
                cleaned_text, fallback_calls = parse_fallback_tool_calls(assistant_text)
                if fallback_calls:
                    tool_calls = fallback_calls
                    stored_text = cleaned_text

            self.context.add_assistant(stored_text, tool_calls=tool_calls)

            if step_timings is not None:
                if step_timings.prompt_tokens > 0:
                    self.context.record_server_tokens(
                        step_timings.prompt_tokens,
                        step_timings.generated_tokens,
                    )
                step_timings.context_used_tokens = self.context.estimate_context_tokens()
                step_timings.context_limit_tokens = self.context.config.n_ctx
                step_timings.epoch = self.context.epoch
                self.session_timings.append(step_timings)
                last_timings = step_timings
                yield StreamEvent(kind="timings", timings=step_timings)

            if not tool_calls:
                await self._record_turn_in_memory(user_input, stored_text)
                yield StreamEvent(kind="done", text=stored_text, timings=last_timings)
                return

            for call in tool_calls:
                yield StreamEvent(kind="tool_start", tool_call=call)
                result = await self._execute_tool(call)
                self.context.add_tool_result(result)
                yield StreamEvent(kind="tool_end", tool_call=call, tool_result=result)

        # Graceful step-limit wrap-up: append-only user nudge preserves ~99% KV cache
        # and runs one final tool-free pass so the user gets a clean progress summary.
        self.context.add_user(
            "Step limit reached. Briefly summarize what you completed and what remains "
            "so I can reply 'continue' if needed."
        )
        wrap_tokens: list[str] = []
        wrap_timings: TurnTimings | None = None
        try:
            async for event in self.client.stream_chat(
                self.context.to_openai_messages(),
                tools=None,
            ):
                if event.kind in ("token", "reasoning"):
                    if event.kind == "token":
                        wrap_tokens.append(event.text)
                    yield event
                elif event.kind == "timings" and event.timings is not None:
                    wrap_timings = event.timings
                elif event.kind == "done" and wrap_timings is None and event.timings is not None:
                    wrap_timings = event.timings
        except (LLMError, Exception) as exc:  # noqa: BLE001
            yield StreamEvent(kind="error", text=str(exc))
            yield StreamEvent(
                kind="done",
                timings=last_timings,
                metadata={"step_limit_reached": True, "max_steps": self.max_steps},
            )
            return

        wrap_text = "".join(wrap_tokens)
        self.context.add_assistant(wrap_text)

        if wrap_timings is not None:
            if wrap_timings.prompt_tokens > 0:
                self.context.record_server_tokens(
                    wrap_timings.prompt_tokens,
                    wrap_timings.generated_tokens,
                )
            wrap_timings.context_used_tokens = self.context.estimate_context_tokens()
            wrap_timings.context_limit_tokens = self.context.config.n_ctx
            wrap_timings.epoch = self.context.epoch
            self.session_timings.append(wrap_timings)
            last_timings = wrap_timings
            yield StreamEvent(kind="timings", timings=wrap_timings)

        await self._record_turn_in_memory(user_input, wrap_text)
        yield StreamEvent(
            kind="done",
            text=wrap_text,
            timings=last_timings,
            metadata={"step_limit_reached": True, "max_steps": self.max_steps},
        )


__all__ = ["AgentLoop", "parse_fallback_tool_calls"]
