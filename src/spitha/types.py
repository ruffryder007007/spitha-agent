"""Core data types shared across Spitha components."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Literal

Role = Literal["system", "user", "assistant", "tool"]

StreamEventKind = Literal[
    "token",
    "reasoning",
    "tool_start",
    "tool_end",
    "compaction",
    "timings",
    "error",
    "done",
]


@dataclass(slots=True)
class ToolCall:
    """A structured tool invocation requested by the LLM."""

    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)

    def to_openai_dict(self) -> dict[str, Any]:
        """Serialize deterministically for OpenAI-compatible chat APIs."""
        return {
            "id": self.id,
            "type": "function",
            "function": {
                "name": self.name,
                "arguments": json.dumps(self.arguments, sort_keys=True, ensure_ascii=False),
            },
        }


@dataclass(slots=True)
class Message:
    """A single chat message in the conversation history."""

    role: Role
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_call_id: str | None = None
    name: str | None = None

    def to_openai_dict(self) -> dict[str, Any]:
        """Serialize deterministically to OpenAI chat completion message format."""
        payload: dict[str, Any] = {"role": self.role, "content": self.content}
        if self.tool_calls:
            payload["tool_calls"] = [tc.to_openai_dict() for tc in self.tool_calls]
        if self.tool_call_id is not None:
            payload["tool_call_id"] = self.tool_call_id
        if self.name is not None:
            payload["name"] = self.name
        return payload


@dataclass(slots=True)
class ToolResult:
    """Outcome of executing a tool call."""

    tool_call_id: str
    name: str
    content: str
    is_error: bool = False
    spilled_id: str | None = None
    original_chars: int = 0


@dataclass(slots=True)
class ToolSpec:
    """Schema specification for a tool exposed to the LLM."""

    name: str
    description: str
    parameters: dict[str, Any]

    def to_openai_tool(self) -> dict[str, Any]:
        """Serialize to OpenAI tool definition format."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


@dataclass(slots=True)
class TurnTimings:
    """Performance and KV-cache telemetry for a single LLM call or turn."""

    ttft_ms: float = 0.0
    prompt_tokens: int = 0
    cached_tokens: int = 0
    generated_tokens: int = 0
    prompt_tps: float = 0.0
    gen_tps: float = 0.0
    total_ms: float = 0.0
    cache_hit_ratio: float = 0.0
    context_used_tokens: int = 0
    context_limit_tokens: int = 0
    epoch: int = 1


@dataclass(slots=True)
class StreamEvent:
    """Incremental event yielded by the LLM client or agent loop."""

    kind: StreamEventKind
    text: str = ""
    tool_call: ToolCall | None = None
    tool_result: ToolResult | None = None
    timings: TurnTimings | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


__all__ = [
    "Message",
    "Role",
    "StreamEvent",
    "StreamEventKind",
    "ToolCall",
    "ToolResult",
    "ToolSpec",
    "TurnTimings",
]
