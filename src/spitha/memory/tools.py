"""Ultra-compact KV-cache-friendly memory tool definitions and async handlers."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from spitha.memory.store import MemoryItem, MemoryStore
from spitha.types import ToolSpec

MemoryToolHandler = Callable[..., Awaitable[str]]


def _coerce_tags(raw: Any) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, str):
        return [part.strip() for part in raw.split(",") if part.strip()]
    if isinstance(raw, (list, tuple, set)):
        return [str(item).strip() for item in raw if str(item).strip()]
    return [str(raw).strip()] if str(raw).strip() else []


def _format_memory_line(item: MemoryItem) -> str:
    parts = [f"(#{item.id})", f"[{item.category}]"]
    if item.pinned:
        parts.append("[pinned]")
    if item.key:
        parts.append(f"key={item.key}")
    if item.tags:
        parts.append(f"tags={','.join(item.tags)}")
    return f"- {' '.join(parts)}: {item.content}"


def _unpack_call(args: tuple[Any, ...], kwargs: dict[str, Any], names: tuple[str, ...]) -> dict[str, Any]:
    """Accept dict-style (`handler(arguments)`), kwargs (`handler(**arguments)`), or positional args."""
    if len(args) == 1 and isinstance(args[0], dict) and not kwargs:
        return dict(args[0])
    merged = dict(kwargs)
    for name, value in zip(names, args, strict=False):
        merged.setdefault(name, value)
    return merged


def build_memory_tools(store: MemoryStore) -> list[tuple[ToolSpec, MemoryToolHandler]]:
    """Build deterministic, ultra-compact memory tools bound to `store`.

    Returns a list of `(ToolSpec, async_handler)` tuples suitable for direct
    registration in `ToolRegistry` / `create_default_registry`.
    """

    async def memory_search(*args: Any, **kwargs: Any) -> str:
        params = _unpack_call(args, kwargs, ("query", "limit", "category"))
        query = str(params.get("query", "")).strip()
        raw_limit = params.get("limit", 5)
        try:
            limit = max(1, min(20, int(raw_limit)))
        except (TypeError, ValueError):
            limit = 5
        category = params.get("category")
        cat_str = str(category).strip() if isinstance(category, str) and category.strip() else None

        items = store.search(query=query, limit=limit, category=cat_str)
        if not items:
            return "No matching memories found."
        return "\n".join(_format_memory_line(item) for item in items)

    async def memory_save(*args: Any, **kwargs: Any) -> str:
        params = _unpack_call(args, kwargs, ("content", "category", "tags", "pinned", "importance", "key"))
        content = str(params.get("content", "")).strip()
        if not content:
            return "Error: content must not be empty."

        category = str(params.get("category", "fact") or "fact").strip()
        tags = _coerce_tags(params.get("tags"))
        pinned = bool(params.get("pinned", False))
        raw_importance = params.get("importance", 0.85 if pinned else 0.7)
        try:
            importance = float(raw_importance)
        except (TypeError, ValueError):
            importance = 0.7
        raw_key = params.get("key")
        key = str(raw_key).strip() if isinstance(raw_key, str) and raw_key.strip() else None

        item = store.save(
            content=content,
            category=category,
            tags=tags,
            importance=importance,
            key=key,
            pinned=pinned,
        )
        pin_suffix = " (pinned)" if item.pinned else ""
        return f"Saved memory #{item.id} [{item.category}]{pin_suffix}: {item.content}"

    async def memory_forget(*args: Any, **kwargs: Any) -> str:
        params = _unpack_call(args, kwargs, ("memory_id",))
        raw_id = params.get("memory_id")
        try:
            memory_id = int(raw_id)
        except (TypeError, ValueError):
            return "Error: memory_id must be an integer."

        if store.delete(memory_id):
            return f"Deleted memory #{memory_id}."
        return f"Memory #{memory_id} not found."

    search_spec = ToolSpec(
        name="memory_search",
        description="Search persistent cross-session memory for facts, preferences, or decisions.",
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query."},
                "limit": {"type": "integer", "description": "Max results (default 5)."},
            },
            "required": ["query"],
        },
    )

    save_spec = ToolSpec(
        name="memory_save",
        description="Save a fact, preference, or decision to persistent cross-session memory.",
        parameters={
            "type": "object",
            "properties": {
                "content": {"type": "string", "description": "Fact to remember."},
                "category": {
                    "type": "string",
                    "description": "fact, preference, decision, or project.",
                },
                "tags": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional keywords.",
                },
                "pinned": {
                    "type": "boolean",
                    "description": "Pin in epoch preamble.",
                },
            },
            "required": ["content"],
        },
    )

    forget_spec = ToolSpec(
        name="memory_forget",
        description="Delete an outdated or incorrect memory by ID.",
        parameters={
            "type": "object",
            "properties": {
                "memory_id": {"type": "integer", "description": "Memory ID to delete."},
            },
            "required": ["memory_id"],
        },
    )

    return [
        (forget_spec, memory_forget),
        (save_spec, memory_save),
        (search_spec, memory_search),
    ]


__all__ = ["MemoryToolHandler", "build_memory_tools"]
