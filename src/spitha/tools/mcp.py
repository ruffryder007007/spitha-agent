"""Lightweight, lazy-loaded JSON-RPC 2.0 MCP client (stdio + HTTP).

Crucial for local LLM speed: MCP server tool schemas are NEVER eagerly injected
into the static LLM prompt. Instead, only two tiny meta-tools (`mcp_list` and
`mcp_call`) are exposed, and servers are connected lazily on first use.
"""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import Sequence
from typing import Any

import httpx

from spitha.config import MCPServerConfig

_PROTOCOL_VERSION = "2024-11-05"
_CLIENT_INFO = {"name": "spitha", "version": "0.1.0"}


class MCPError(RuntimeError):
    """Raised when an MCP server returns a JSON-RPC or protocol error."""


class _BaseMCPConnection:
    async def connect(self) -> None:
        raise NotImplementedError

    async def request(self, method: str, params: dict[str, Any] | None = None) -> Any:
        raise NotImplementedError

    async def notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        raise NotImplementedError

    async def close(self) -> None:
        raise NotImplementedError


class _StdioMCPConnection(_BaseMCPConnection):
    """Newline-delimited JSON-RPC 2.0 MCP connection over subprocess stdio."""

    def __init__(self, config: MCPServerConfig, timeout_s: float = 30.0) -> None:
        self.config = config
        self.timeout_s = timeout_s
        self._proc: asyncio.subprocess.Process | None = None
        self._next_id = 0
        self._lock = asyncio.Lock()

    async def connect(self) -> None:
        if self._proc is not None and self._proc.returncode is None:
            return
        if not self.config.command:
            raise MCPError(f"MCP stdio server {self.config.name!r} has empty command")

        env = os.environ.copy()
        env.update(self.config.env)

        self._proc = await asyncio.create_subprocess_exec(
            *self.config.command,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env,
        )

        try:
            await self.request(
                "initialize",
                {
                    "protocolVersion": _PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": _CLIENT_INFO,
                },
            )
            await self.notify("notifications/initialized", {})
        except Exception:
            await self.close()
            raise

    async def _send_json(self, payload: dict[str, Any]) -> None:
        if self._proc is None or self._proc.stdin is None:
            raise MCPError(f"MCP server {self.config.name!r} is not connected")
        line = (json.dumps(payload, separators=(",", ":"), ensure_ascii=False) + "\n").encode(
            "utf-8"
        )
        self._proc.stdin.write(line)
        await self._proc.stdin.drain()

    async def notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        async with self._lock:
            msg: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
            if params is not None:
                msg["params"] = params
            await self._send_json(msg)

    async def request(self, method: str, params: dict[str, Any] | None = None) -> Any:
        async with self._lock:
            if self._proc is None or self._proc.stdout is None:
                raise MCPError(f"MCP server {self.config.name!r} is not connected")

            self._next_id += 1
            req_id = self._next_id
            msg: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
            if params is not None:
                msg["params"] = params
            await self._send_json(msg)

            loop = asyncio.get_running_loop()
            deadline = loop.time() + self.timeout_s

            while True:
                remaining = deadline - loop.time()
                if remaining <= 0:
                    raise MCPError(
                        f"MCP server {self.config.name!r} timed out on {method!r}"
                    )

                raw_line = await asyncio.wait_for(
                    self._proc.stdout.readline(), timeout=remaining
                )
                if not raw_line:
                    stderr_text = ""
                    if self._proc.stderr is not None:
                        try:
                            err_bytes = await asyncio.wait_for(
                                self._proc.stderr.read(), timeout=0.5
                            )
                            stderr_text = err_bytes.decode("utf-8", errors="replace").strip()
                        except Exception:
                            pass
                    detail = f": {stderr_text}" if stderr_text else ""
                    raise MCPError(
                        f"MCP server {self.config.name!r} closed stdout unexpectedly{detail}"
                    )

                text = raw_line.decode("utf-8", errors="replace").strip()
                if not text:
                    continue
                try:
                    data = json.loads(text)
                except json.JSONDecodeError:
                    # Skip non-JSON log lines that some stdio servers print to stdout.
                    continue

                if not isinstance(data, dict):
                    continue
                if data.get("id") != req_id:
                    # Ignore notifications or responses to other IDs.
                    continue

                if "error" in data and data["error"] is not None:
                    err = data["error"]
                    if isinstance(err, dict):
                        raise MCPError(
                            f"MCP error {err.get('code')}: {err.get('message', err)}"
                        )
                    raise MCPError(f"MCP error: {err}")

                return data.get("result")

    async def close(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if proc.stdin is not None and not proc.stdin.is_closing():
                proc.stdin.close()
        except Exception:
            pass

        if proc.returncode is None:
            try:
                proc.terminate()
                await asyncio.wait_for(proc.wait(), timeout=2.0)
            except TimeoutError:
                try:
                    proc.kill()
                    await asyncio.wait_for(proc.wait(), timeout=2.0)
                except Exception:
                    pass
            except ProcessLookupError:
                pass


class _HttpMCPConnection(_BaseMCPConnection):
    """JSON-RPC 2.0 MCP connection over HTTP POST."""

    def __init__(
        self,
        config: MCPServerConfig,
        timeout_s: float = 30.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.config = config
        self.timeout_s = timeout_s
        self._client = client
        self._owns_client = client is None
        self._next_id = 0
        self._session_id: str | None = None
        self._connected = False

    async def connect(self) -> None:
        if self._connected:
            return
        if not self.config.url:
            raise MCPError(f"MCP http server {self.config.name!r} has empty url")
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=self.timeout_s)
            self._owns_client = True

        await self.request(
            "initialize",
            {
                "protocolVersion": _PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": _CLIENT_INFO,
            },
        )
        await self.notify("notifications/initialized", {})
        self._connected = True

    def _headers(self) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        if self._session_id:
            headers["Mcp-Session-Id"] = self._session_id
        for key, value in self.config.env.items():
            if key.lower().startswith("header_"):
                headers[key[7:].replace("_", "-")] = value
        return headers

    def _parse_response(self, resp: httpx.Response) -> dict[str, Any]:
        session_id = resp.headers.get("mcp-session-id")
        if session_id:
            self._session_id = session_id

        content_type = resp.headers.get("content-type", "").lower()
        if "text/event-stream" in content_type:
            for line in resp.text.splitlines():
                if line.startswith("data:"):
                    payload = line[5:].strip()
                    if payload:
                        return json.loads(payload)
            raise MCPError("Empty SSE response from MCP HTTP server")
        return resp.json()

    async def notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        if self._client is None:
            raise MCPError(f"MCP server {self.config.name!r} is not connected")
        msg: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            msg["params"] = params
        try:
            resp = await self._client.post(self.config.url, json=msg, headers=self._headers())
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            raise MCPError(f"MCP HTTP notify failed for {self.config.name!r}: {exc}") from exc

    async def request(self, method: str, params: dict[str, Any] | None = None) -> Any:
        if self._client is None:
            raise MCPError(f"MCP server {self.config.name!r} is not connected")
        self._next_id += 1
        req_id = self._next_id
        msg: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            msg["params"] = params

        try:
            resp = await self._client.post(self.config.url, json=msg, headers=self._headers())
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            raise MCPError(f"MCP HTTP request {method!r} failed: {exc}") from exc
        data = self._parse_response(resp)

        if "error" in data and data["error"] is not None:
            err = data["error"]
            if isinstance(err, dict):
                raise MCPError(f"MCP error {err.get('code')}: {err.get('message', err)}")
            raise MCPError(f"MCP error: {err}")
        return data.get("result")

    async def close(self) -> None:
        self._connected = False
        if self._client is not None and self._owns_client:
            await self._client.aclose()
            self._client = None


def _compact_tool_summary(tool: dict[str, Any]) -> str:
    """Format an MCP tool schema into a compact single-line signature."""
    name = str(tool.get("name", "unnamed"))
    desc = " ".join(str(tool.get("description", "")).split())
    if len(desc) > 120:
        desc = desc[:117] + "..."

    schema = tool.get("inputSchema") or {}
    props = schema.get("properties") if isinstance(schema, dict) else {}
    required = set(schema.get("required", [])) if isinstance(schema, dict) else set()

    args: list[str] = []
    if isinstance(props, dict):
        for pname in sorted(props.keys()):
            pspec = props[pname]
            ptype = pspec.get("type", "any") if isinstance(pspec, dict) else "any"
            suffix = "" if pname in required else "?"
            args.append(f"{pname}{suffix}: {ptype}")

    sig = f"{name}({', '.join(args)})"
    return f"- {sig} — {desc}" if desc else f"- {sig}"


def _format_mcp_result(result: Any) -> str:
    if result is None:
        return "(no result)"
    if isinstance(result, str):
        return result
    if isinstance(result, dict):
        content = result.get("content")
        is_error = bool(result.get("isError", False))
        parts: list[str] = []
        if isinstance(content, list):
            for block in content:
                if not isinstance(block, dict):
                    parts.append(str(block))
                    continue
                btype = block.get("type")
                if btype == "text":
                    parts.append(str(block.get("text", "")))
                elif btype == "resource":
                    res = block.get("resource", {})
                    parts.append(str(res.get("text") or res.get("uri") or res))
                else:
                    parts.append(json.dumps(block, ensure_ascii=False))
        elif content is not None:
            parts.append(str(content))
        else:
            parts.append(json.dumps(result, ensure_ascii=False))
        text = "\n".join(p for p in parts if p) or "(empty result)"
        return f"[MCP tool error]\n{text}" if is_error else text
    return json.dumps(result, ensure_ascii=False)


class MCPManager:
    """Manages lazy-loaded MCP server connections (stdio and HTTP)."""

    def __init__(
        self,
        servers: Sequence[MCPServerConfig] = (),
        *,
        timeout_s: float = 30.0,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._configs: dict[str, MCPServerConfig] = {
            cfg.name: cfg for cfg in servers if cfg.name
        }
        self._timeout_s = timeout_s
        self._http_client = http_client
        self._connections: dict[str, _BaseMCPConnection] = {}
        self._tool_cache: dict[str, list[dict[str, Any]]] = {}

    @property
    def server_names(self) -> list[str]:
        """Sorted names of all configured MCP servers."""
        return sorted(self._configs.keys())

    @property
    def connected_servers(self) -> list[str]:
        """Sorted names of servers currently connected."""
        return sorted(self._connections.keys())

    def is_connected(self, server: str) -> bool:
        """Return whether ``server`` has been lazily connected yet."""
        return server in self._connections

    def status(self) -> list[dict[str, Any]]:
        """Return status metadata for all configured servers (for UI / `/mcp`)."""
        return [
            {
                "name": name,
                "transport": self._configs[name].transport,
                "connected": name in self._connections,
                "cached_tools": len(self._tool_cache.get(name, [])),
            }
            for name in self.server_names
        ]

    async def _ensure_connected(self, server: str) -> _BaseMCPConnection:
        if server not in self._configs:
            available = ", ".join(self.server_names) or "(none)"
            raise KeyError(f"Unknown MCP server {server!r}. Configured: {available}")

        existing = self._connections.get(server)
        if existing is not None:
            return existing

        cfg = self._configs[server]
        transport = cfg.transport.lower().strip()
        if transport == "stdio":
            conn: _BaseMCPConnection = _StdioMCPConnection(cfg, timeout_s=self._timeout_s)
        elif transport == "http":
            conn = _HttpMCPConnection(
                cfg, timeout_s=self._timeout_s, client=self._http_client
            )
        else:
            raise ValueError(f"Unsupported MCP transport {cfg.transport!r} for server {server!r}")

        await conn.connect()
        self._connections[server] = conn
        return conn

    async def list_tools(
        self,
        server: str,
        *,
        refresh: bool = False,
    ) -> list[dict[str, Any]]:
        """Lazily connect to ``server`` and return its MCP tool definitions."""
        if not refresh and server in self._tool_cache:
            return list(self._tool_cache[server])

        conn = await self._ensure_connected(server)
        result = await conn.request("tools/list", {})
        tools = result.get("tools", []) if isinstance(result, dict) else []
        cleaned = [t for t in tools if isinstance(t, dict)]
        cleaned.sort(key=lambda t: str(t.get("name", "")))
        self._tool_cache[server] = cleaned
        return list(cleaned)

    async def call_tool(
        self,
        server: str,
        tool: str,
        arguments: dict[str, Any] | None = None,
    ) -> str:
        """Lazily connect to ``server`` and invoke ``tool`` with ``arguments``."""
        conn = await self._ensure_connected(server)
        result = await conn.request(
            "tools/call",
            {"name": tool, "arguments": arguments or {}},
        )
        return _format_mcp_result(result)

    async def mcp_list(self, server: str | None = None) -> str:
        """Tool handler for ``mcp_list(server?)``."""
        if not server:
            if not self._configs:
                return "No MCP servers configured."
            lines = ["Configured MCP servers (call mcp_list(server=\"<name>\") to inspect tools):"]
            for info in self.status():
                state = f"connected, {info['cached_tools']} tools" if info["connected"] else "not connected"
                lines.append(f"- {info['name']} ({info['transport']}, {state})")
            return "\n".join(lines)

        tools = await self.list_tools(server)
        if not tools:
            return f"MCP server {server!r} exposes no tools."
        lines = [f"MCP server {server!r} tools ({len(tools)}):"]
        lines.extend(_compact_tool_summary(t) for t in tools)
        return "\n".join(lines)

    async def mcp_call(
        self,
        server: str,
        tool: str,
        arguments: dict[str, Any] | None = None,
    ) -> str:
        """Tool handler for ``mcp_call(server, tool, arguments)``."""
        return await self.call_tool(server, tool, arguments or {})

    async def close(self) -> None:
        """Close all active MCP server connections."""
        conns = list(self._connections.values())
        self._connections.clear()
        for conn in conns:
            try:
                await conn.close()
            except Exception:
                pass

    async def __aenter__(self) -> MCPManager:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.close()


__all__ = ["MCPError", "MCPManager"]
