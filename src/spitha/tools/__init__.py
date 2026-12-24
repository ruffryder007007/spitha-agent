"""Spitha tool system: spill store, registry, shell, filesystem, web, and lazy MCP."""

from spitha.tools.filesystem import (
    edit_file,
    list_dir,
    read_file,
    search_files,
    write_file,
)
from spitha.tools.mcp import MCPError, MCPManager
from spitha.tools.registry import (
    ToolHandler,
    ToolOutput,
    ToolRegistry,
    ToolReturn,
    create_default_registry,
)
from spitha.tools.shell import run_shell
from spitha.tools.spill import SpillOutcome, SpillStore
from spitha.tools.web import html_to_text, web_fetch, web_search

__all__ = [
    "MCPError",
    "MCPManager",
    "SpillOutcome",
    "SpillStore",
    "ToolHandler",
    "ToolOutput",
    "ToolRegistry",
    "ToolReturn",
    "create_default_registry",
    "edit_file",
    "html_to_text",
    "list_dir",
    "read_file",
    "run_shell",
    "search_files",
    "web_fetch",
    "web_search",
    "write_file",
]
