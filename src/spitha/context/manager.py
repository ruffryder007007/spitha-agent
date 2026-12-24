"""KV-prefix-immutable ContextManager with discrete epoch compaction.

Why this exists:
llama.cpp reuses its KV cache strictly for the longest matching token prefix.
Mutating the system prompt (e.g., injecting timestamps or per-turn RAG snippets)
or using a sliding window that drops one message per turn invalidates the entire
KV cache on every turn.

ContextManager enforces three invariants within an epoch:
  1. `system_prompt` is byte-for-byte immutable for the lifetime of the session.
  2. `epoch_preamble` is frozen at epoch start and ONLY changes on discrete epoch
     compaction or explicit reset.
  3. Conversation history is strictly append-only until `needs_compaction()` fires.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from spitha.config import AgentIdentityConfig, ContextConfig
from spitha.types import Message, ToolCall, ToolResult

DEFAULT_SYSTEM_PROMPT = (
    "You are Spitha, a fast, pragmatic local coding and systems assistant.\n"
    "Operating guidelines:\n"
    "- Be concise, accurate, and direct.\n"
    "- Use tools when inspecting files, searching code, running commands, or recalling memory.\n"
    "- Prefer edit_file for targeted changes instead of rewriting entire files with write_file.\n"
    "- Always use relative paths inside the workspace (never guess paths like /home/user).\n"
    "- When tool output is truncated with a spill_id, call read_spill(spill_id, start_line, end_line) "
    "to inspect only the lines you need.\n"
    "- Use memory_search to recall past decisions or preferences and memory_save to persist durable facts.\n"
    "- Never fabricate file contents or command outputs."
)


def _end_sentence(text: str) -> str:
    return text if text.endswith((".", "!", "?")) else f"{text}."


def build_system_prompt(
    identity: AgentIdentityConfig | None = None,
    base_prompt: str = DEFAULT_SYSTEM_PROMPT,
) -> str:
    """Build a deterministic, KV-cache-safe system prompt with optional `[agent]` identity.

    Returns `base_prompt` byte-for-byte unchanged when `identity` is None or uses
    all default values. Otherwise appends a compact 1-3 line identity block strictly
    capped at `identity.max_identity_chars` characters.
    """
    if identity is None:
        return base_prompt

    name = " ".join(identity.name.split()) if identity.name else "Spitha"
    user_name = " ".join(identity.user_name.split())
    role = " ".join(identity.role.split())
    style = " ".join(identity.style.split())

    is_custom = (name != "Spitha") or bool(user_name) or bool(role) or bool(style)
    if not is_custom:
        return base_prompt

    max_chars = max(0, int(identity.max_identity_chars))
    if max_chars == 0:
        return base_prompt

    lines: list[str] = []
    if name != "Spitha" and user_name:
        lines.append(f"Identity: Your name is {name}. The user's name is {user_name}.")
    elif name != "Spitha":
        lines.append(f"Identity: Your name is {name}.")
    elif user_name:
        lines.append(f"Identity: The user's name is {user_name}.")

    if role:
        lines.append(f"Role: {_end_sentence(role)}")
    if style:
        lines.append(f"Style: {_end_sentence(style)}")

    block = "\n".join(lines)
    if len(block) > max_chars:
        if max_chars >= 4:
            block = block[: max_chars - 3].rstrip() + "..."
        else:
            block = block[:max_chars]

    return f"{base_prompt}\n\n{block}"


def estimate_tokens(text: str) -> int:
    """Fast, zero-dependency token estimate (~3.7 chars/token for code & prose)."""
    if not text:
        return 0
    return max(1, (len(text) * 10 + 36) // 37)


def estimate_message_tokens(message: Message) -> int:
    """Estimate token footprint of a single Message including role/tool overhead."""
    tokens = 6 + estimate_tokens(message.content)
    if message.name:
        tokens += estimate_tokens(message.name) + 2
    if message.tool_call_id:
        tokens += 4
    for tc in message.tool_calls:
        tokens += 10 + estimate_tokens(tc.name)
        args_str = json.dumps(tc.arguments, sort_keys=True, ensure_ascii=False)
        tokens += estimate_tokens(args_str)
    return tokens


class ContextManager:
    """Append-only, prefix-immutable context manager with discrete epoch compaction."""

    def __init__(
        self,
        config: ContextConfig | None = None,
        *,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        epoch_preamble: str = "",
    ) -> None:
        self.config = config or ContextConfig()
        self._system_prompt: str = system_prompt
        self._epoch: int = 1
        self._epoch_preamble: str = epoch_preamble.strip()
        self._preamble_locked: bool = bool(self._epoch_preamble)
        self._messages: list[Message] = []
        self._last_server_prompt_tokens: int = 0
        self._messages_at_last_server_count: int = 0

    @property
    def system_prompt(self) -> str:
        """Byte-for-byte immutable static system prompt."""
        return self._system_prompt

    @property
    def epoch(self) -> int:
        """Current compaction epoch (starts at 1, increments on each compaction/reset)."""
        return self._epoch

    @property
    def epoch_preamble(self) -> str:
        """Frozen preamble for the current epoch."""
        return self._epoch_preamble

    @property
    def messages(self) -> tuple[Message, ...]:
        """Read-only view of the append-only turn history in the current epoch."""
        return tuple(self._messages)

    def set_initial_preamble(self, preamble: str) -> None:
        """Set the epoch-1 preamble ONCE before any conversation turns begin.

        Raises RuntimeError if called after messages have already been appended
        or after the preamble was already frozen, protecting KV prefix stability.
        """
        if self._messages or self._preamble_locked:
            raise RuntimeError(
                "Cannot mutate epoch_preamble mid-epoch; use compact() or reset() instead."
            )
        self._epoch_preamble = preamble.strip()
        self._preamble_locked = True

    def add_user(self, content: str) -> Message:
        """Append a user message (locks the epoch prefix)."""
        self._preamble_locked = True
        msg = Message(role="user", content=content)
        self._messages.append(msg)
        return msg

    def add_assistant(
        self,
        content: str,
        tool_calls: list[ToolCall] | None = None,
    ) -> Message:
        """Append an assistant message with optional tool calls."""
        self._preamble_locked = True
        msg = Message(
            role="assistant",
            content=content,
            tool_calls=list(tool_calls) if tool_calls else [],
        )
        self._messages.append(msg)
        return msg

    def add_tool_result(self, result: ToolResult) -> Message:
        """Append a tool result message."""
        self._preamble_locked = True
        msg = Message(
            role="tool",
            content=result.content,
            tool_call_id=result.tool_call_id,
            name=result.name,
        )
        self._messages.append(msg)
        return msg

    def _prefix_messages(self) -> list[Message]:
        prefix: list[Message] = [Message(role="system", content=self._system_prompt)]
        if self._epoch_preamble:
            prefix.append(
                Message(
                    role="user",
                    content=f"[Session Context — Epoch {self._epoch}]\n{self._epoch_preamble}",
                )
            )
        return prefix

    def to_openai_messages(self) -> list[dict[str, Any]]:
        """Serialize prefix + append-only history into deterministic OpenAI message dicts."""
        all_msgs = self._prefix_messages() + self._messages
        return [m.to_openai_dict() for m in all_msgs]

    def prefix_fingerprint(self, message_count: int | None = None) -> str:
        """Return SHA-256 hex digest of the static prefix (or first `message_count` messages).

        When `message_count` is None, hashes the frozen epoch prefix (system prompt +
        optional epoch preamble). Pass `message_count=N` to verify that the first N
        serialized messages remain byte-for-byte identical across turns.
        """
        if message_count is None:
            payload = [m.to_openai_dict() for m in self._prefix_messages()]
        else:
            payload = self.to_openai_messages()[:message_count]
        canonical = json.dumps(
            payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def record_server_tokens(self, prompt_tokens: int, generated_tokens: int = 0) -> None:
        """Calibrate token usage with exact counts reported by llama-server."""
        if prompt_tokens > 0:
            self._last_server_prompt_tokens = prompt_tokens + max(0, generated_tokens)
            self._messages_at_last_server_count = len(self._messages)

    def estimate_context_tokens(self) -> int:
        """Estimate total tokens currently in context (prefix + turn history)."""
        heuristic_total = sum(
            estimate_message_tokens(m) for m in self._prefix_messages()
        ) + sum(estimate_message_tokens(m) for m in self._messages)

        if (
            self._last_server_prompt_tokens > 0
            and len(self._messages) >= self._messages_at_last_server_count
        ):
            delta_msgs = self._messages[self._messages_at_last_server_count :]
            calibrated = self._last_server_prompt_tokens + sum(
                estimate_message_tokens(m) for m in delta_msgs
            )
            return max(heuristic_total, calibrated)

        return heuristic_total

    @property
    def compaction_token_limit(self) -> int:
        """Token threshold at which discrete epoch compaction triggers."""
        ratio_limit = int(self.config.n_ctx * self.config.compact_threshold)
        reserve_limit = max(256, self.config.n_ctx - self.config.reserve_output_tokens)
        return min(ratio_limit, reserve_limit)

    def needs_compaction(self, extra_tokens: int = 0) -> bool:
        """Return True when estimated context tokens reach the compaction threshold."""
        return (self.estimate_context_tokens() + extra_tokens) >= self.compaction_token_limit

    def _split_for_compaction(self) -> tuple[list[Message], list[Message]]:
        """Partition history into `(dropped, kept)` at clean user-turn boundaries."""
        keep_turns = max(0, self.config.keep_recent_turns)
        if not self._messages:
            return [], []
        if keep_turns == 0:
            return list(self._messages), []

        user_indices = [
            i for i, m in enumerate(self._messages) if m.role == "user"
        ]
        if len(user_indices) <= keep_turns:
            # All messages belong to <= keep_recent_turns turns.
            # If there is a long chain of tool calls inside the last turn, keep only
            # the latest user turn header so compaction actually reclaims tokens.
            if len(self._messages) > 2:
                last_user = user_indices[-1] if user_indices else len(self._messages)
                if last_user > 0:
                    return self._messages[:last_user], self._messages[last_user:]
                # Single user turn with many tool messages: summarize everything except
                # the original user prompt.
                return self._messages[1:], self._messages[:1]
            return [], list(self._messages)

        cut_idx = user_indices[-keep_turns]
        return self._messages[:cut_idx], self._messages[cut_idx:]

    def messages_to_summarize(self) -> list[Message]:
        """Return the slice of older messages that `compact()` will drop."""
        dropped, _ = self._split_for_compaction()
        return dropped

    def compact(
        self,
        summary: str,
        new_preamble: str | None = None,
    ) -> dict[str, Any]:
        """Perform a discrete epoch compaction, starting a fresh KV-cached epoch.

        Preserves the last `keep_recent_turns` complete user turns after the
        updated frozen epoch preamble (which embeds the compaction summary).
        """
        before_tokens = self.estimate_context_tokens()
        old_epoch = self._epoch
        dropped, kept = self._split_for_compaction()

        self._epoch += 1

        parts: list[str] = []
        base_preamble = (
            new_preamble.strip()
            if new_preamble is not None
            else self._strip_previous_summary(self._epoch_preamble)
        )
        if base_preamble:
            parts.append(base_preamble)

        clean_summary = summary.strip()
        if clean_summary:
            parts.append(
                f"[Compacted History — Epoch {old_epoch}]\n{clean_summary}"
            )

        self._epoch_preamble = "\n\n".join(parts)
        self._preamble_locked = True
        self._messages = kept
        self._last_server_prompt_tokens = 0
        self._messages_at_last_server_count = 0

        after_tokens = self.estimate_context_tokens()
        return {
            "old_epoch": old_epoch,
            "new_epoch": self._epoch,
            "before_tokens": before_tokens,
            "after_tokens": after_tokens,
            "dropped_messages": len(dropped),
            "kept_messages": len(kept),
        }

    def reset(self, new_preamble: str | None = None) -> None:
        """Clear conversation history and begin a fresh epoch."""
        self._epoch += 1
        self._messages.clear()
        if new_preamble is not None:
            self._epoch_preamble = new_preamble.strip()
        else:
            self._epoch_preamble = self._strip_previous_summary(self._epoch_preamble)
        self._preamble_locked = bool(self._epoch_preamble)
        self._last_server_prompt_tokens = 0
        self._messages_at_last_server_count = 0

    @staticmethod
    def _strip_previous_summary(preamble: str) -> str:
        marker = "\n\n[Compacted History — Epoch "
        idx = preamble.find(marker)
        if idx != -1:
            return preamble[:idx].strip()
        if preamble.startswith("[Compacted History — Epoch "):
            return ""
        return preamble.strip()


__all__ = [
    "DEFAULT_SYSTEM_PROMPT",
    "ContextManager",
    "build_system_prompt",
    "estimate_message_tokens",
    "estimate_tokens",
]
