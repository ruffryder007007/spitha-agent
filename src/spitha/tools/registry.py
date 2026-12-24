"""Deterministic, KV-cache-stable tool registry and default toolset factory."""

from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from spitha.tools.filesystem import (
    edit_file,
    list_dir,
    read_file,
    search_files,
    write_file,
)
from spitha.tools.mcp import MCPManager
from spitha.tools.shell import run_shell
from spitha.tools.spill import SpillStore
from spitha.tools.web import web_fetch, web_search
from spitha.types import ToolCall, ToolResult, ToolSpec


@dataclass(slots=True)
class ToolOutput:
    """Lightweight handler return value carrying error status alongside content."""

    content: str
    is_error: bool = False


ToolReturn = str | ToolResult | ToolOutput | tuple[str, bool]
ToolHandler = Callable[..., Awaitable[ToolReturn] | ToolReturn]


def _canonicalize(value: Any) -> Any:
    """Recursively sort dict keys so OpenAI tool schemas are byte-for-byte stable."""
    if isinstance(value, dict):
        return {k: _canonicalize(value[k]) for k in sorted(value.keys())}
    if isinstance(value, list):
        return [_canonicalize(v) for v in value]
    return value


@dataclass(slots=True)
class _RegisteredTool:
    spec: ToolSpec
    handler: ToolHandler
    auto_spill: bool = True


class ToolRegistry:
    """Registry of async tool handlers with deterministic OpenAI schema serialization.

    Tools are always emitted in sorted name order with canonicalized parameter
    schemas so the static tool definition prefix sent to ``llama-server`` never
    drifts across turns and preserves 100% KV prefix cache hits.
    """

    def __init__(self, spill_store: SpillStore | None = None) -> None:
        self.spill_store = spill_store
        self._tools: dict[str, _RegisteredTool] = {}
        self._cached_openai_tools: list[dict[str, Any]] | None = None

    def register(
        self,
        spec: ToolSpec,
        handler: ToolHandler,
        *,
        auto_spill: bool = True,
    ) -> None:
        """Register (or replace) a tool handler."""
        canonical_spec = ToolSpec(
            name=spec.name,
            description=spec.description,
            parameters=_canonicalize(spec.parameters),
        )
        self._tools[spec.name] = _RegisteredTool(
            spec=canonical_spec,
            handler=handler,
            auto_spill=auto_spill,
        )
        self._cached_openai_tools = None

    def unregister(self, name: str) -> bool:
        """Remove a tool by name, returning True if it existed."""
        removed = self._tools.pop(name, None) is not None
        if removed:
            self._cached_openai_tools = None
        return removed

    def has(self, name: str) -> bool:
        return name in self._tools

    def __contains__(self, name: object) -> bool:
        return isinstance(name, str) and name in self._tools

    def __len__(self) -> int:
        return len(self._tools)

    def names(self) -> list[str]:
        """Return registered tool names in deterministic sorted order."""
        return sorted(self._tools.keys())

    def specs(self) -> list[ToolSpec]:
        """Return registered :class:`ToolSpec` objects in deterministic sorted order."""
        return [self._tools[name].spec for name in sorted(self._tools.keys())]

    def openai_tools(self) -> list[dict[str, Any]]:
        """Return OpenAI tool definitions in deterministic sorted order."""
        if self._cached_openai_tools is None:
            self._cached_openai_tools = [
                {
                    "type": "function",
                    "function": {
                        "name": spec.name,
                        "description": spec.description,
                        "parameters": _canonicalize(spec.parameters),
                    },
                }
                for spec in self.specs()
            ]
        return list(self._cached_openai_tools)

    async def execute(self, call: ToolCall) -> ToolResult:
        """Execute a tool call cleanly, catching errors and spilling large outputs."""
        entry = self._tools.get(call.name)
        if entry is None:
            return ToolResult(
                tool_call_id=call.id,
                name=call.name,
                content=f"Unknown tool: {call.name}",
                is_error=True,
            )

        args = call.arguments if isinstance(call.arguments, dict) else {}
        try:
            raw = entry.handler(**args)
            if inspect.isawaitable(raw):
                raw = await raw
        except Exception as exc:
            return ToolResult(
                tool_call_id=call.id,
                name=call.name,
                content=f"Error in {call.name}: {type(exc).__name__}: {exc}",
                is_error=True,
            )

        is_error = False
        already_spilled_id: str | None = None
        original_chars: int | None = None

        if isinstance(raw, ToolResult):
            text = raw.content
            is_error = raw.is_error
            already_spilled_id = raw.spilled_id
            original_chars = raw.original_chars if raw.original_chars else None
        elif isinstance(raw, ToolOutput):
            text = raw.content
            is_error = raw.is_error
        elif (
            isinstance(raw, tuple)
            and len(raw) == 2
            and isinstance(raw[0], str)
            and isinstance(raw[1], bool)
        ):
            text, is_error = raw
        else:
            text = raw if isinstance(raw, str) else str(raw)

        if (
            self.spill_store is not None
            and entry.auto_spill
            and already_spilled_id is None
        ):
            outcome = self.spill_store.maybe_spill(text)
            return ToolResult(
                tool_call_id=call.id,
                name=call.name,
                content=outcome.content,
                is_error=is_error,
                spilled_id=outcome.spilled_id,
                original_chars=outcome.original_chars,
            )

        return ToolResult(
            tool_call_id=call.id,
            name=call.name,
            content=text,
            is_error=is_error,
            spilled_id=already_spilled_id,
            original_chars=original_chars if original_chars is not None else len(text),
        )


def _register_extra_tool(registry: ToolRegistry, item: Any) -> None:
    """Accept `(ToolSpec, handler)`, objects with `.spec`/`.handler`, or dicts."""
    if isinstance(item, tuple) and len(item) == 2:
        spec, handler = item
        registry.register(spec, handler)
    elif isinstance(item, dict) and "spec" in item and "handler" in item:
        registry.register(item["spec"], item["handler"])
    elif hasattr(item, "spec") and hasattr(item, "handler"):
        registry.register(item.spec, item.handler)
    else:
        raise TypeError(f"Unsupported tool registration item: {type(item).__name__}")


def create_default_registry(
    workspace: Path | str,
    spill_store: SpillStore,
    mcp_manager: MCPManager | None = None,
    memory_tools: Sequence[Any] | None = None,
    *,
    include_shell: bool = True,
    include_web: bool = True,
) -> ToolRegistry:
    """Create the default Spitha tool registry with ultra-compact KV-friendly schemas."""
    ws = Path(workspace).resolve()
    registry = ToolRegistry(spill_store=spill_store)

    # --- Filesystem tools ---
    async def _read_file(path: str, start_line: int = 1, end_line: int = 200) -> str:
        return read_file(ws, path, start_line=start_line, end_line=end_line)

    async def _write_file(path: str, content: str) -> str:
        return write_file(ws, path, content)

    async def _edit_file(path: str, old_text: str, new_text: str) -> str:
        return edit_file(ws, path, old_text, new_text)

    async def _list_dir(path: str = ".", depth: int = 2) -> str:
        return list_dir(ws, path=path, depth=depth)

    async def _search_files(pattern: str, path: str = ".", max_results: int = 40) -> str:
        return await search_files(ws, pattern, path=path, max_results=max_results)

    registry.register(
        ToolSpec(
            name="read_file",
            description="Read lines from a file.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer"},
                    "end_line": {"type": "integer"},
                },
                "required": ["path"],
            },
        ),
        _read_file,
    )
    registry.register(
        ToolSpec(
            name="write_file",
            description="Write UTF-8 content to a file.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
        ),
        _write_file,
    )
    registry.register(
        ToolSpec(
            name="edit_file",
            description="Replace one exact text match in a file.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old_text": {"type": "string"},
                    "new_text": {"type": "string"},
                },
                "required": ["path", "old_text", "new_text"],
            },
        ),
        _edit_file,
    )
    registry.register(
        ToolSpec(
            name="list_dir",
            description="List files in a directory.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "depth": {"type": "integer"},
                },
            },
        ),
        _list_dir,
    )
    registry.register(
        ToolSpec(
            name="search_files",
            description="Regex search across workspace files.",
            parameters={
                "type": "object",
                "properties": {
                    "pattern": {"type": "string"},
                    "path": {"type": "string"},
                    "max_results": {"type": "integer"},
                },
                "required": ["pattern"],
            },
        ),
        _search_files,
    )

    # --- Spill pagination tool ---
    async def _read_spill(
        spill_id: str | None = None,
        start_line: int = 1,
        end_line: int = 120,
        id: str | None = None,  # noqa: A002 - tolerate model passing `id`
    ) -> str:
        target_id = spill_id or id
        if not target_id:
            raise ValueError("spill_id is required")
        return spill_store.read_spill(target_id, start_line=start_line, end_line=end_line)

    registry.register(
        ToolSpec(
            name="read_spill",
            description="Read lines from a truncated spill output.",
            parameters={
                "type": "object",
                "properties": {
                    "spill_id": {"type": "string"},
                    "start_line": {"type": "integer"},
                    "end_line": {"type": "integer"},
                },
                "required": ["spill_id"],
            },
        ),
        _read_spill,
        auto_spill=False,
    )

    # --- Shell tool ---
    if include_shell:
        async def _run_shell(
            command: str,
            cwd: str | None = None,
            timeout_s: int = 60,
        ) -> ToolResult:
            return await run_shell(command, cwd=cwd, timeout_s=timeout_s, workspace=ws)

        registry.register(
            ToolSpec(
                name="run_shell",
                description="Run a shell command and return exit code and output.",
                parameters={
                    "type": "object",
                    "properties": {
                        "command": {"type": "string"},
                        "cwd": {"type": "string"},
                        "timeout_s": {"type": "integer"},
                    },
                    "required": ["command"],
                },
            ),
            _run_shell,
        )

    # --- Web tools ---
    if include_web:
        async def _web_search(query: str, max_results: int = 5) -> str:
            return await web_search(query, max_results=max_results)

        async def _web_fetch(url: str, max_chars: int = 4000) -> ToolResult:
            raw = await web_fetch(url, max_chars=None)
            outcome = spill_store.maybe_spill(raw, max_chars=max_chars)
            return ToolResult(
                tool_call_id="",
                name="web_fetch",
                content=outcome.content,
                is_error=False,
                spilled_id=outcome.spilled_id,
                original_chars=outcome.original_chars,
            )

        registry.register(
            ToolSpec(
                name="web_search",
                description="Search the web for results.",
                parameters={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "max_results": {"type": "integer"},
                    },
                    "required": ["query"],
                },
            ),
            _web_search,
        )
        registry.register(
            ToolSpec(
                name="web_fetch",
                description="Fetch and extract readable text from a URL.",
                parameters={
                    "type": "object",
                    "properties": {
                        "url": {"type": "string"},
                        "max_chars": {"type": "integer"},
                    },
                    "required": ["url"],
                },
            ),
            _web_fetch,
            auto_spill=False,
        )

    # --- Lazy MCP meta-tools (ONLY 2 tiny static tools, never bloated schemas!) ---
    if mcp_manager is not None:
        registry.register(
            ToolSpec(
                name="mcp_list",
                description="List MCP servers or tools on a server.",
                parameters={
                    "type": "object",
                    "properties": {
                        "server": {"type": "string"},
                    },
                },
            ),
            mcp_manager.mcp_list,
        )
        registry.register(
            ToolSpec(
                name="mcp_call",
                description="Call a tool on an MCP server.",
                parameters={
                    "type": "object",
                    "properties": {
                        "server": {"type": "string"},
                        "tool": {"type": "string"},
                        "arguments": {"type": "object"},
                    },
                    "required": ["server", "tool"],
                },
            ),
            mcp_manager.mcp_call,
        )

    # --- Optional memory tools ---
    if memory_tools:
        for item in memory_tools:
            _register_extra_tool(registry, item)

    return registry


__all__ = ["ToolHandler", "ToolOutput", "ToolRegistry", "ToolReturn", "create_default_registry"]
