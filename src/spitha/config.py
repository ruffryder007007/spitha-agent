"""Cross-platform configuration dataclasses and TOML/env loader for Spitha."""

from __future__ import annotations

import os
import sys
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


def default_config_dir() -> Path:
    """Return platform-appropriate Spitha config directory."""
    if sys.platform == "win32":
        appdata = os.environ.get("APPDATA")
        base = Path(appdata) if appdata else Path.home() / "AppData" / "Roaming"
        return base / "spitha"
    xdg = os.environ.get("XDG_CONFIG_HOME")
    base = Path(xdg) if xdg else Path.home() / ".config"
    return base / "spitha"


def default_data_dir() -> Path:
    """Return platform-appropriate Spitha data directory (SQLite DB, spills)."""
    if sys.platform == "win32":
        local_appdata = os.environ.get("LOCALAPPDATA") or os.environ.get("APPDATA")
        base = Path(local_appdata) if local_appdata else Path.home() / "AppData" / "Local"
        return base / "spitha"
    xdg = os.environ.get("XDG_DATA_HOME")
    base = Path(xdg) if xdg else Path.home() / ".local" / "share"
    return base / "spitha"


def default_config_path() -> Path:
    """Return platform-appropriate default user config file path."""
    return default_config_dir() / "config.toml"


@dataclass(slots=True)
class ServerConfig:
    """LLM server connection settings."""

    base_url: str = "http://127.0.0.1:8080"
    api_key: str = ""
    model: str = "local"
    slot_id: int = 0
    cache_prompt: bool = True
    timeout_s: float = 300.0
    backend: str = "auto"  # "auto" | "llama-server" | "openai"


@dataclass(slots=True)
class ContextConfig:
    """Context window and KV-cache-friendly epoch compaction settings."""

    n_ctx: int = 16384
    compact_threshold: float = 0.75
    max_tool_output_chars: int = 8000
    keep_recent_turns: int = 2
    reserve_output_tokens: int = 2048


@dataclass(slots=True)
class MemoryConfig:
    """Persistent SQLite FTS5 memory configuration."""

    db_path: Path = field(default_factory=lambda: default_data_dir() / "memory.db")
    max_preamble_chars: int = 1600
    enabled: bool = True


@dataclass(slots=True)
class MCPServerConfig:
    """Configuration for a lazy-loaded MCP server."""

    name: str = ""
    transport: str = "stdio"  # "stdio" | "http"
    command: list[str] = field(default_factory=list)
    url: str = ""
    env: dict[str, str] = field(default_factory=dict)


@dataclass(slots=True)
class AgentIdentityConfig:
    """Lightweight, KV-cache-safe agent identity and communication style."""

    name: str = "Spitha"
    user_name: str = ""
    role: str = ""
    style: str = ""
    max_identity_chars: int = 400


@dataclass(slots=True)
class SpithaConfig:
    """Top-level Spitha runtime configuration."""

    server: ServerConfig = field(default_factory=ServerConfig)
    context: ContextConfig = field(default_factory=ContextConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    agent: AgentIdentityConfig = field(default_factory=AgentIdentityConfig)
    mcp_servers: list[MCPServerConfig] = field(default_factory=list)
    workspace: Path = field(default_factory=Path.cwd)
    data_dir: Path = field(default_factory=default_data_dir)
    theme: str = "auto"
    max_steps: int = 30
    temperature: float = 0.6
    top_p: float = 0.95
    extra_body: dict[str, Any] = field(default_factory=dict)


def _expand_path(raw: str | Path) -> Path:
    return Path(raw).expanduser()


def _parse_mcp_servers(raw: dict[str, Any]) -> list[MCPServerConfig]:
    servers: list[MCPServerConfig] = []

    raw_list = raw.get("mcp_servers")
    if isinstance(raw_list, list):
        for item in raw_list:
            if not isinstance(item, dict):
                continue
            servers.append(
                MCPServerConfig(
                    name=str(item.get("name", "")),
                    transport=str(item.get("transport", "stdio")),
                    command=[str(c) for c in item.get("command", [])],
                    url=str(item.get("url", "")),
                    env={str(k): str(v) for k, v in dict(item.get("env", {})).items()},
                )
            )

    raw_table = raw.get("mcp")
    if isinstance(raw_table, dict):
        for name, item in raw_table.items():
            if not isinstance(item, dict):
                continue
            servers.append(
                MCPServerConfig(
                    name=str(item.get("name", name)),
                    transport=str(item.get("transport", "stdio")),
                    command=[str(c) for c in item.get("command", [])],
                    url=str(item.get("url", "")),
                    env={str(k): str(v) for k, v in dict(item.get("env", {})).items()},
                )
            )

    return servers


def config_exists(workspace: Path | None = None) -> bool:
    """Return True if a local `./spitha.toml` or user config file exists."""
    ws = _expand_path(workspace) if workspace is not None else Path.cwd()
    return (ws / "spitha.toml").is_file() or default_config_path().is_file()


def load_config(path: Path | None = None, *, workspace: Path | None = None) -> SpithaConfig:
    """Load Spitha configuration from TOML file(s) and environment variables.

    Resolution order (later overrides earlier):
      1. Built-in defaults
      2. Explicit `path`, OR `./spitha.toml` (in workspace/cwd), OR user config path
         (`~/.config/spitha/config.toml` on Linux, `%APPDATA%/spitha/config.toml` on Windows)
      3. Environment variables: `SPITHA_URL`, `SPITHA_MODEL`, `SPITHA_CTX`, `SPITHA_API_KEY`,
         `SPITHA_THEME`, `SPITHA_MAX_STEPS`, `SPITHA_AGENT_NAME`, `SPITHA_USER_NAME`
    """
    ws = _expand_path(workspace) if workspace is not None else Path.cwd()
    data_dir = default_data_dir()
    config = SpithaConfig(
        workspace=ws,
        data_dir=data_dir,
        memory=MemoryConfig(db_path=data_dir / "memory.db"),
    )

    config_file: Path | None = None
    if path is not None:
        candidate = _expand_path(path)
        if not candidate.exists():
            raise FileNotFoundError(f"Config file not found: {candidate}")
        config_file = candidate
    else:
        local_candidate = ws / "spitha.toml"
        user_candidate = default_config_path()
        if local_candidate.is_file():
            config_file = local_candidate
        elif user_candidate.is_file():
            config_file = user_candidate

    explicit_db_path = False

    if config_file is not None:
        with config_file.open("rb") as fh:
            raw = tomllib.load(fh)

        if "workspace" in raw and workspace is None:
            config.workspace = _expand_path(raw["workspace"])
        if "data_dir" in raw:
            config.data_dir = _expand_path(raw["data_dir"])
        if "theme" in raw:
            config.theme = str(raw["theme"]).strip()
        if "max_steps" in raw:
            config.max_steps = max(1, int(raw["max_steps"]))
        if "temperature" in raw:
            config.temperature = float(raw["temperature"])
        if "top_p" in raw:
            config.top_p = float(raw["top_p"])
        if isinstance(raw.get("extra_body"), dict):
            config.extra_body = dict(raw["extra_body"])

        srv = raw.get("server")
        if isinstance(srv, dict):
            if "base_url" in srv:
                config.server.base_url = str(srv["base_url"]).rstrip("/")
            if "api_key" in srv:
                config.server.api_key = str(srv["api_key"])
            if "model" in srv:
                config.server.model = str(srv["model"])
            if "slot_id" in srv:
                config.server.slot_id = int(srv["slot_id"])
            if "cache_prompt" in srv:
                config.server.cache_prompt = bool(srv["cache_prompt"])
            if "timeout_s" in srv:
                config.server.timeout_s = float(srv["timeout_s"])
            if "backend" in srv:
                config.server.backend = str(srv["backend"])

        ctx = raw.get("context")
        if isinstance(ctx, dict):
            if "n_ctx" in ctx:
                config.context.n_ctx = int(ctx["n_ctx"])
            if "compact_threshold" in ctx:
                config.context.compact_threshold = float(ctx["compact_threshold"])
            if "max_tool_output_chars" in ctx:
                config.context.max_tool_output_chars = int(ctx["max_tool_output_chars"])
            if "keep_recent_turns" in ctx:
                config.context.keep_recent_turns = int(ctx["keep_recent_turns"])
            if "reserve_output_tokens" in ctx:
                config.context.reserve_output_tokens = int(ctx["reserve_output_tokens"])

        mem = raw.get("memory")
        if isinstance(mem, dict):
            if "db_path" in mem:
                config.memory.db_path = _expand_path(mem["db_path"])
                explicit_db_path = True
            if "max_preamble_chars" in mem:
                config.memory.max_preamble_chars = int(mem["max_preamble_chars"])
            if "enabled" in mem:
                config.memory.enabled = bool(mem["enabled"])

        agent = raw.get("agent")
        if isinstance(agent, dict):
            if "name" in agent:
                parsed_name = str(agent["name"]).strip()
                config.agent.name = parsed_name or "Spitha"
            if "user_name" in agent:
                config.agent.user_name = str(agent["user_name"]).strip()
            if "role" in agent:
                config.agent.role = str(agent["role"]).strip()
            if "style" in agent:
                config.agent.style = str(agent["style"]).strip()
            if "max_identity_chars" in agent:
                config.agent.max_identity_chars = max(0, int(agent["max_identity_chars"]))
            if "max_steps" in agent:
                config.max_steps = max(1, int(agent["max_steps"]))

        config.mcp_servers = _parse_mcp_servers(raw)

    # Environment variable overrides
    if env_url := os.environ.get("SPITHA_URL"):
        config.server.base_url = env_url.strip().rstrip("/")
    if env_model := os.environ.get("SPITHA_MODEL"):
        config.server.model = env_model.strip()
    if env_ctx := os.environ.get("SPITHA_CTX"):
        config.context.n_ctx = int(env_ctx.strip())
    if env_key := os.environ.get("SPITHA_API_KEY"):
        config.server.api_key = env_key.strip()
    if env_data_dir := os.environ.get("SPITHA_DATA_DIR"):
        config.data_dir = _expand_path(env_data_dir.strip())
    if env_theme := os.environ.get("SPITHA_THEME"):
        config.theme = env_theme.strip()
    if env_max_steps := os.environ.get("SPITHA_MAX_STEPS"):
        config.max_steps = max(1, int(env_max_steps.strip()))
    if env_agent_name := os.environ.get("SPITHA_AGENT_NAME"):
        config.agent.name = env_agent_name.strip() or "Spitha"
    if env_user_name := os.environ.get("SPITHA_USER_NAME"):
        config.agent.user_name = env_user_name.strip()

    if not explicit_db_path:
        config.memory.db_path = config.data_dir / "memory.db"

    return config


DEFAULT_CONFIG_TEMPLATE = """\
# Spitha configuration file
# Optimized for local llama-server with KV prefix caching & 30B MoE models.

theme = "auto"  # "auto" | "omarchy" | "tokyo-night" | "catppuccin" | "minimal" | "amber"
max_steps = 30
temperature = 0.6
top_p = 0.95

[server]
base_url = "http://127.0.0.1:8080"
api_key = ""
model = "local"
slot_id = 0
cache_prompt = true
timeout_s = 300.0
backend = "auto"  # "auto" | "llama-server" | "openai"

[context]
n_ctx = 16384
compact_threshold = 0.75
max_tool_output_chars = 8000
keep_recent_turns = 2
reserve_output_tokens = 2048

[memory]
enabled = true
max_preamble_chars = 1600

# Optional lightweight agent identity (~40 tokens, frozen in KV cache):
# [agent]
# name = "Spitha"
# user_name = ""
# role = ""
# style = "Concise and technical"
# max_identity_chars = 400

# Optional lazy-loaded MCP servers (schemas are never injected into the static prompt):
# [[mcp_servers]]
# name = "filesystem"
# transport = "stdio"
# command = ["npx", "-y", "@modelcontextprotocol/server-filesystem", "."]
"""


def _toml_str(value: str) -> str:
    """Escape a string as a valid TOML 1.0 basic string."""
    out: list[str] = ['"']
    for ch in value:
        code = ord(ch)
        if ch == "\\":
            out.append("\\\\")
        elif ch == '"':
            out.append('\\"')
        elif ch == "\b":
            out.append("\\b")
        elif ch == "\t":
            out.append("\\t")
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\f":
            out.append("\\f")
        elif ch == "\r":
            out.append("\\r")
        elif code < 0x20 or code == 0x7F:
            out.append(f"\\u{code:04x}")
        else:
            out.append(ch)
    out.append('"')
    return "".join(out)


def _toml_key(key: str) -> str:
    """Format a TOML bare key if safe, otherwise quote it."""
    if key and all(c.isalnum() or c in ("_", "-") for c in key):
        return key
    return _toml_str(key)


def _toml_value(value: Any) -> str:
    """Serialize a Python scalar, list, or dict as a TOML value literal."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return repr(value)
    if isinstance(value, str):
        return _toml_str(value)
    if isinstance(value, Path):
        return _toml_str(str(value))
    if isinstance(value, (list, tuple)):
        inner = ", ".join(_toml_value(item) for item in value)
        return f"[{inner}]"
    if isinstance(value, dict):
        pairs = ", ".join(
            f"{_toml_key(str(k))} = {_toml_value(v)}" for k, v in value.items()
        )
        return "{" + pairs + "}"
    return _toml_str(str(value))


def save_config(config: SpithaConfig, path: Path | None = None) -> Path:
    """Serialize a `SpithaConfig` to clean, properly escaped UTF-8 TOML."""
    target = _expand_path(path) if path is not None else default_config_path()
    target.parent.mkdir(parents=True, exist_ok=True)

    lines: list[str] = [
        "# Spitha configuration file",
        "# Optimized for local llama-server with KV prefix caching & 30B MoE models.",
        "",
        f"theme = {_toml_str(config.theme)}",
        f"max_steps = {_toml_value(config.max_steps)}",
        f"temperature = {_toml_value(config.temperature)}",
        f"top_p = {_toml_value(config.top_p)}",
    ]

    if config.data_dir != default_data_dir():
        lines.append(f"data_dir = {_toml_str(str(config.data_dir))}")

    lines.extend(
        [
            "",
            "[server]",
            f"base_url = {_toml_str(config.server.base_url.rstrip('/'))}",
            f"api_key = {_toml_str(config.server.api_key)}",
            f"model = {_toml_str(config.server.model)}",
            f"slot_id = {_toml_value(config.server.slot_id)}",
            f"cache_prompt = {_toml_value(config.server.cache_prompt)}",
            f"timeout_s = {_toml_value(config.server.timeout_s)}",
            f"backend = {_toml_str(config.server.backend)}",
            "",
            "[context]",
            f"n_ctx = {_toml_value(config.context.n_ctx)}",
            f"compact_threshold = {_toml_value(config.context.compact_threshold)}",
            f"max_tool_output_chars = {_toml_value(config.context.max_tool_output_chars)}",
            f"keep_recent_turns = {_toml_value(config.context.keep_recent_turns)}",
            f"reserve_output_tokens = {_toml_value(config.context.reserve_output_tokens)}",
            "",
            "[memory]",
            f"enabled = {_toml_value(config.memory.enabled)}",
            f"max_preamble_chars = {_toml_value(config.memory.max_preamble_chars)}",
        ]
    )

    if config.memory.db_path != config.data_dir / "memory.db":
        lines.append(f"db_path = {_toml_str(str(config.memory.db_path))}")

    lines.extend(
        [
            "",
            "[agent]",
            f"name = {_toml_str(config.agent.name or 'Spitha')}",
            f"user_name = {_toml_str(config.agent.user_name)}",
            f"role = {_toml_str(config.agent.role)}",
            f"style = {_toml_str(config.agent.style)}",
            f"max_identity_chars = {_toml_value(config.agent.max_identity_chars)}",
        ]
    )

    if config.extra_body:
        lines.append("")
        lines.append("[extra_body]")
        for key, val in config.extra_body.items():
            lines.append(f"{_toml_key(str(key))} = {_toml_value(val)}")

    for srv in config.mcp_servers:
        lines.extend(
            [
                "",
                "[[mcp_servers]]",
                f"name = {_toml_str(srv.name)}",
                f"transport = {_toml_str(srv.transport)}",
            ]
        )
        if srv.command:
            lines.append(f"command = {_toml_value(list(srv.command))}")
        if srv.url:
            lines.append(f"url = {_toml_str(srv.url)}")
        if srv.env:
            lines.append(f"env = {_toml_value(dict(srv.env))}")

    lines.append("")
    target.write_text("\n".join(lines), encoding="utf-8")
    return target


def save_default_config(path: Path | None = None) -> Path:
    """Write a commented default spitha TOML config file and return its path."""
    target = _expand_path(path) if path is not None else default_config_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(DEFAULT_CONFIG_TEMPLATE, encoding="utf-8")
    return target


def config_to_dict(config: SpithaConfig) -> dict[str, Any]:
    """Convert a SpithaConfig into a plain JSON/display-friendly dictionary."""
    return {
        "workspace": str(config.workspace),
        "data_dir": str(config.data_dir),
        "theme": config.theme,
        "max_steps": config.max_steps,
        "temperature": config.temperature,
        "top_p": config.top_p,
        "extra_body": dict(config.extra_body),
        "server": {
            "base_url": config.server.base_url,
            "api_key": "***" if config.server.api_key else "",
            "model": config.server.model,
            "slot_id": config.server.slot_id,
            "cache_prompt": config.server.cache_prompt,
            "timeout_s": config.server.timeout_s,
            "backend": config.server.backend,
        },
        "context": {
            "n_ctx": config.context.n_ctx,
            "compact_threshold": config.context.compact_threshold,
            "max_tool_output_chars": config.context.max_tool_output_chars,
            "keep_recent_turns": config.context.keep_recent_turns,
            "reserve_output_tokens": config.context.reserve_output_tokens,
        },
        "memory": {
            "db_path": str(config.memory.db_path),
            "max_preamble_chars": config.memory.max_preamble_chars,
            "enabled": config.memory.enabled,
        },
        "agent": {
            "name": config.agent.name,
            "user_name": config.agent.user_name,
            "role": config.agent.role,
            "style": config.agent.style,
            "max_identity_chars": config.agent.max_identity_chars,
        },
        "mcp_servers": [
            {
                "name": s.name,
                "transport": s.transport,
                "command": list(s.command),
                "url": s.url,
            }
            for s in config.mcp_servers
        ],
    }


__all__ = [
    "AgentIdentityConfig",
    "ContextConfig",
    "MCPServerConfig",
    "MemoryConfig",
    "ServerConfig",
    "SpithaConfig",
    "config_exists",
    "config_to_dict",
    "default_config_dir",
    "default_config_path",
    "default_data_dir",
    "load_config",
    "save_config",
    "save_default_config",
]
