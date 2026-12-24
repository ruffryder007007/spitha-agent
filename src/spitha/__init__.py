"""Spitha (Σπίθα) — blazing-fast local LLM agent harness."""

from spitha.config import (
    AgentIdentityConfig,
    ContextConfig,
    MCPServerConfig,
    MemoryConfig,
    ServerConfig,
    SpithaConfig,
    config_exists,
    load_config,
    save_config,
    save_default_config,
)
from spitha.types import (
    Message,
    Role,
    StreamEvent,
    StreamEventKind,
    ToolCall,
    ToolResult,
    ToolSpec,
    TurnTimings,
)

__version__ = "0.1.0"

__all__ = [
    "AgentIdentityConfig",
    "ContextConfig",
    "MCPServerConfig",
    "MemoryConfig",
    "Message",
    "Role",
    "ServerConfig",
    "SpithaConfig",
    "StreamEvent",
    "StreamEventKind",
    "ToolCall",
    "ToolResult",
    "ToolSpec",
    "TurnTimings",
    "__version__",
    "config_exists",
    "load_config",
    "save_config",
    "save_default_config",
]
