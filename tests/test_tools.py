"""Comprehensive unit and integration tests for spitha.tools."""

from __future__ import annotations

import json
import sys
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import pytest

from spitha.config import MCPServerConfig
from spitha.tools import (
    MCPError,
    MCPManager,
    SpillStore,
    ToolOutput,
    ToolRegistry,
    create_default_registry,
    edit_file,
    html_to_text,
    list_dir,
    read_file,
    run_shell,
    search_files,
    web_fetch,
    web_search,
    write_file,
)
from spitha.tools.filesystem import _search_python
from spitha.types import ToolCall, ToolResult, ToolSpec

# ---------------------------------------------------------------------------
# SpillStore tests
# ---------------------------------------------------------------------------


def test_spill_store_below_threshold_not_spilled(tmp_path: Path) -> None:
    default_store = SpillStore(tmp_path)
    assert default_store.max_chars == 8000

    store = SpillStore(tmp_path, max_chars=500)
    outcome = store.maybe_spill("hello world")
    assert outcome.was_spilled is False
    assert outcome.spilled_id is None
    assert outcome.content == "hello world"
    assert outcome.original_chars == len("hello world")
    assert store.list_spills() == []
    assert store.stats()["spill_count"] == 0


def test_spill_store_truncation_and_pagination(tmp_path: Path) -> None:
    store = SpillStore(tmp_path, max_chars=400)
    lines = [f"line-{i:04d}: payload content here" for i in range(1, 201)]
    big_text = "\n".join(lines)

    outcome = store.maybe_spill(big_text)
    assert outcome.was_spilled is True
    assert outcome.spilled_id is not None
    assert outcome.original_chars == len(big_text)
    assert "line-0001" in outcome.content
    assert "line-0200" in outcome.content
    assert f"spill_id={outcome.spilled_id}" in outcome.content
    assert "read_spill(" in outcome.content
    assert "200 lines" in outcome.content

    spill_file = tmp_path / "spills" / f"{outcome.spilled_id}.txt"
    assert spill_file.is_file()
    assert spill_file.read_text(encoding="utf-8") == big_text

    # Read slice of lines
    page1 = store.read_spill(outcome.spilled_id, start_line=1, end_line=5)
    assert "lines 1-5 of 200" in page1
    assert "1: line-0001: payload content here" in page1
    assert "5: line-0005: payload content here" in page1
    assert "6: line-0006" not in page1

    page2 = store.read_spill(outcome.spilled_id, start_line=198, end_line=205)
    assert "lines 198-200 of 200" in page2
    assert "200: line-0200: payload content here" in page2

    # Out of range start_line
    past = store.read_spill(outcome.spilled_id, start_line=500, end_line=520)
    assert "exceeds total 200 lines" in past

    stats = store.stats()
    assert stats["spill_count"] == 1
    assert stats["files_on_disk"] == 1
    assert stats["total_spilled_chars"] == len(big_text)


def test_spill_store_rejects_path_traversal_and_missing(tmp_path: Path) -> None:
    store = SpillStore(tmp_path)
    with pytest.raises(ValueError):
        store.read_spill("../secret")
    with pytest.raises(FileNotFoundError):
        store.read_spill("deadbeef")


# ---------------------------------------------------------------------------
# ToolRegistry & KV-cache stability tests
# ---------------------------------------------------------------------------


def test_registry_deterministic_sorted_schemas_and_compact_size(tmp_path: Path) -> None:
    reg_a = ToolRegistry()
    reg_b = ToolRegistry()

    spec_z = ToolSpec(
        name="zeta",
        description="Z tool.",
        parameters={"required": ["b"], "type": "object", "properties": {"b": {"type": "string"}, "a": {"type": "integer"}}},
    )
    spec_a = ToolSpec(
        name="alpha",
        description="A tool.",
        parameters={"type": "object", "properties": {"x": {"type": "string"}}},
    )

    async def noop(**_: Any) -> str:
        return "ok"

    # Register in opposite orders
    reg_a.register(spec_z, noop)
    reg_a.register(spec_a, noop)

    reg_b.register(spec_a, noop)
    reg_b.register(spec_z, noop)

    assert reg_a.names() == ["alpha", "zeta"]
    assert reg_b.names() == ["alpha", "zeta"]

    bytes_a = json.dumps(reg_a.openai_tools(), ensure_ascii=False)
    bytes_b = json.dumps(reg_b.openai_tools(), ensure_ascii=False)
    assert bytes_a == bytes_b

    # Default registry (including MCP meta-tools) stays compact (~500-900 tokens)
    spill = SpillStore(tmp_path)
    mcp = MCPManager([MCPServerConfig(name="demo", transport="stdio", command=["echo"])])
    default_reg = create_default_registry(tmp_path, spill, mcp_manager=mcp)

    tools_json_1 = json.dumps(default_reg.openai_tools(), ensure_ascii=False)
    tools_json_2 = json.dumps(default_reg.openai_tools(), ensure_ascii=False)
    assert tools_json_1 == tools_json_2
    assert default_reg.names() == sorted(default_reg.names())
    # Roughly 4 chars/token -> < 3600 chars keeps static block well under 900 tokens
    assert len(tools_json_1) < 3600


async def test_registry_execute_spills_and_handles_errors(tmp_path: Path) -> None:
    spill = SpillStore(tmp_path, max_chars=250)
    reg = create_default_registry(tmp_path, spill)

    async def noisy() -> str:
        return "\n".join(f"row {i}: xxxxxxxxxxxx" for i in range(1, 60))

    async def boom() -> str:
        raise RuntimeError("kaboom")

    reg.register(ToolSpec(name="noisy", description="Big output.", parameters={"type": "object"}), noisy)
    reg.register(ToolSpec(name="boom", description="Fails.", parameters={"type": "object"}), boom)

    res = await reg.execute(ToolCall(id="c1", name="noisy", arguments={}))
    assert res.is_error is False
    assert res.spilled_id is not None
    assert res.original_chars > 500
    assert f"spill_id={res.spilled_id}" in res.content

    # Inspect spill via read_spill tool (using `spill_id` and also testing `id` alias)
    read_res = await reg.execute(
        ToolCall(id="c2", name="read_spill", arguments={"spill_id": res.spilled_id, "start_line": 10, "end_line": 12})
    )
    assert read_res.is_error is False
    assert read_res.spilled_id is None
    assert "10: row 10:" in read_res.content

    read_alias = await reg.execute(
        ToolCall(id="c2b", name="read_spill", arguments={"id": res.spilled_id, "start_line": 1, "end_line": 2})
    )
    assert read_alias.is_error is False
    assert "1: row 1:" in read_alias.content

    # Error handling
    err_res = await reg.execute(ToolCall(id="c3", name="boom", arguments={}))
    assert err_res.is_error is True
    assert "RuntimeError" in err_res.content
    assert "kaboom" in err_res.content

    unknown_res = await reg.execute(ToolCall(id="c4", name="nope", arguments={}))
    assert unknown_res.is_error is True
    assert "Unknown tool" in unknown_res.content


async def test_registry_accepts_memory_tools_shapes(tmp_path: Path) -> None:
    @dataclass
    class ToolObj:
        spec: ToolSpec
        handler: Any

    async def h1() -> str:
        return "one"

    async def h2() -> str:
        return "two"

    async def h3() -> str:
        return "three"

    mem_tools = [
        (ToolSpec("mem_tuple", "T", {"type": "object"}), h1),
        {"spec": ToolSpec("mem_dict", "D", {"type": "object"}), "handler": h2},
        ToolObj(ToolSpec("mem_obj", "O", {"type": "object"}), h3),
    ]
    reg = create_default_registry(tmp_path, SpillStore(tmp_path), memory_tools=mem_tools)
    assert {"mem_tuple", "mem_dict", "mem_obj"}.issubset(set(reg.names()))
    r = await reg.execute(ToolCall(id="m1", name="mem_obj", arguments={}))
    assert r.content == "three"


async def test_registry_structured_error_returns_and_spills(tmp_path: Path) -> None:
    spill = SpillStore(tmp_path, max_chars=250)
    reg = ToolRegistry(spill_store=spill)
    big_err = "\n".join(f"err line {i}: failure details here" for i in range(1, 50))

    async def ret_output() -> ToolOutput:
        return ToolOutput(content=big_err, is_error=True)

    async def ret_tuple() -> tuple[str, bool]:
        return (big_err, True)

    async def ret_result() -> ToolResult:
        return ToolResult(tool_call_id="", name="", content=big_err, is_error=True)

    reg.register(ToolSpec("err_out", "E1", {"type": "object"}), ret_output)
    reg.register(ToolSpec("err_tup", "E2", {"type": "object"}), ret_tuple)
    reg.register(ToolSpec("err_res", "E3", {"type": "object"}), ret_result)

    for idx, name in enumerate(("err_out", "err_tup", "err_res"), start=1):
        res = await reg.execute(ToolCall(id=f"e{idx}", name=name, arguments={}))
        assert res.tool_call_id == f"e{idx}"
        assert res.name == name
        assert res.is_error is True
        assert res.spilled_id is not None
        assert res.original_chars == len(big_err)
        assert f"spill_id={res.spilled_id}" in res.content


# ---------------------------------------------------------------------------
# Shell tool tests
# ---------------------------------------------------------------------------


async def test_run_shell_stdout_stderr_exit_code_and_cwd(tmp_path: Path) -> None:
    sub = tmp_path / "subdir"
    sub.mkdir()
    py = f'"{sys.executable}"'
    cmd = f'{py} -c "import os, sys; print(\'OUT:\' + os.path.basename(os.getcwd())); print(\'ERR:boom\', file=sys.stderr)"'
    out = await run_shell(cmd, cwd="subdir", workspace=tmp_path)
    assert out.is_error is False
    assert "[exit_code: 0]" in out.content
    assert "OUT:subdir" in out.content
    assert "ERR:boom" in out.content

    fail = await run_shell(f'{py} -c "import sys; sys.exit(3)"', workspace=tmp_path)
    assert fail.is_error is True
    assert "[exit_code: 3]" in fail.content


async def test_run_shell_timeout_kills_process_and_spills_large_output(tmp_path: Path) -> None:
    py = f'"{sys.executable}"'
    timed = await run_shell(f'{py} -c "import time; time.sleep(10)"', timeout_s=0.3, workspace=tmp_path)
    assert timed.is_error is True
    assert "timed out" in timed.content

    store = SpillStore(tmp_path, max_chars=250)
    big = await run_shell(
        f'{py} -c "for i in range(100): print(f\'item {{i}}: abcdefghij\')"',
        workspace=tmp_path,
        spill_store=store,
    )
    assert big.is_error is False
    assert big.spilled_id is not None
    assert "spill_id=" in big.content
    assert len(store.list_spills()) == 1


async def test_run_shell_via_registry_error_status_and_spill(tmp_path: Path) -> None:
    py = f'"{sys.executable}"'
    spill = SpillStore(tmp_path, max_chars=250)
    reg = create_default_registry(tmp_path, spill)

    # Exit code 0 -> is_error is False
    ok_res = await reg.execute(
        ToolCall(id="sh1", name="run_shell", arguments={"command": f'{py} -c "print(\'ok\')"'})
    )
    assert ok_res.is_error is False
    assert "[exit_code: 0]" in ok_res.content
    assert "ok" in ok_res.content

    # Non-zero exit code 2 -> is_error is True and content includes exit code 2
    fail_res = await reg.execute(
        ToolCall(
            id="sh2",
            name="run_shell",
            arguments={"command": f'{py} -c "import sys; print(\'bad\'); sys.exit(2)"'},
        )
    )
    assert fail_res.is_error is True
    assert "[exit_code: 2]" in fail_res.content
    assert "bad" in fail_res.content

    # Large failing shell output STILL spills cleanly while keeping is_error=True
    big_fail = await reg.execute(
        ToolCall(
            id="sh3",
            name="run_shell",
            arguments={
                "command": (
                    f'{py} -c "import sys; '
                    '[print(f\'fail-row-{i}: abcdefghij\') for i in range(80)]; '
                    'sys.exit(2)"'
                )
            },
        )
    )
    assert big_fail.is_error is True
    assert big_fail.spilled_id is not None
    assert "[exit_code: 2]" in big_fail.content
    assert f"spill_id={big_fail.spilled_id}" in big_fail.content
    assert len(spill.list_spills()) == 1


# ---------------------------------------------------------------------------
# Filesystem tools tests
# ---------------------------------------------------------------------------


async def test_filesystem_read_write_edit_list_search(tmp_path: Path) -> None:
    # write_file creates nested dirs
    msg = write_file(tmp_path, "src/app.py", "alpha = 1\nbeta = 2\ngamma = 3\n")
    assert "Wrote" in msg
    assert (tmp_path / "src" / "app.py").is_file()

    # read_file slicing
    sliced = read_file(tmp_path, "src/app.py", start_line=2, end_line=3)
    assert "lines 2-3 of 3" in sliced
    assert "2: beta = 2" in sliced
    assert "3: gamma = 3" in sliced
    assert "1: alpha" not in sliced

    # Binary file detection
    (tmp_path / "blob.bin").write_bytes(b"\x00\x01\x02binary")
    bin_msg = read_file(tmp_path, "blob.bin")
    assert "binary file" in bin_msg

    # edit_file unique replacement
    edit_msg = edit_file(tmp_path, "src/app.py", "beta = 2", "beta = 42")
    assert "Edited src/app.py at line 2" in edit_msg
    assert "beta = 42" in (tmp_path / "src" / "app.py").read_text(encoding="utf-8")

    # edit_file safety: 0 matches
    with pytest.raises(ValueError, match="not found"):
        edit_file(tmp_path, "src/app.py", "does_not_exist", "x")

    # edit_file safety: >1 matches
    write_file(tmp_path, "dup.txt", "foo\nbar\nfoo\n")
    with pytest.raises(ValueError, match="matched 2 times"):
        edit_file(tmp_path, "dup.txt", "foo", "baz")
    assert (tmp_path / "dup.txt").read_text(encoding="utf-8") == "foo\nbar\nfoo\n"

    # list_dir skips ignored dirs (.git, node_modules, .venv)
    write_file(tmp_path, ".git/config", "secret")
    write_file(tmp_path, "node_modules/pkg/index.js", "ignored")
    write_file(tmp_path, ".venv/bin/python", "ignored")
    listing = list_dir(tmp_path, ".", depth=2)
    assert "src/" in listing
    assert "app.py" in listing
    assert ".git" not in listing
    assert "node_modules" not in listing
    assert ".venv" not in listing

    # search_files (rg or python) and direct Python fallback both skip ignored dirs
    res_auto = await search_files(tmp_path, r"beta = \d+|secret|ignored")
    assert "src/app.py:2:" in res_auto
    assert ".git" not in res_auto
    assert "node_modules" not in res_auto

    res_py = _search_python(tmp_path, r"beta = \d+|secret|ignored", tmp_path, max_results=20)
    assert "src/app.py:2:" in res_py
    assert ".git" not in res_py
    assert "node_modules" not in res_py


# ---------------------------------------------------------------------------
# Web search & fetch tests (mocked httpx)
# ---------------------------------------------------------------------------


async def test_web_search_ddg_and_searxng_and_offline() -> None:
    ddg_html = """
    <html><body>
      <div class="result">
        <a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fdocs">Spitha Docs</a>
        <a class="result__snippet">Fast local LLM agent harness.</a>
      </div>
      <div class="result">
        <a class="result__a" href="https://llama.cpp/guide">llama.cpp Guide</a>
        <div class="result__snippet">KV prefix caching details.</div>
      </div>
    </body></html>
    """

    def ddg_handler(request: httpx.Request) -> httpx.Response:
        assert "duckduckgo" in str(request.url)
        return httpx.Response(200, text=ddg_html, headers={"content-type": "text/html"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(ddg_handler)) as client:
        out = await web_search("spitha agent", max_results=5, client=client, searxng_url="")
    assert "1. Spitha Docs" in out
    assert "https://example.com/docs" in out
    assert "Fast local LLM agent harness." in out
    assert "2. llama.cpp Guide" in out

    # SearXNG mode
    def searx_handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url).startswith("http://searx.local/search")
        return httpx.Response(
            200,
            json={
                "results": [
                    {"title": "SearX Hit", "url": "https://searx.example/1", "content": "Snippet A"}
                ]
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(searx_handler)) as client:
        out_sx = await web_search(
            "spitha", max_results=3, client=client, searxng_url="http://searx.local"
        )
    assert "1. SearX Hit" in out_sx
    assert "https://searx.example/1" in out_sx

    # Offline error handling
    def offline_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("offline", request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(offline_handler)) as client:
        out_off = await web_search("spitha", client=client, searxng_url="")
    assert "Web search unavailable" in out_off


async def test_web_fetch_html_extraction_and_spill(tmp_path: Path) -> None:
    sample_html = """
    <html>
      <head>
        <title>Test Article</title>
        <style>body { color: red; }</style>
        <script>console.log("hidden noise");</script>
      </head>
      <body>
        <nav>Home | About | Login</nav>
        <main>
          <h1>Test Article</h1>
          <h2>Overview</h2>
          <p>Spitha optimizes KV prefix caching for local 30B MoE models.</p>
          <ul><li>Fast TTFT</li><li>Low VRAM</li></ul>
          <pre>llama-server -fa on -ctk q8_0</pre>
        </main>
        <footer>Copyright 2026</footer>
      </body>
    </html>
    """
    extracted = html_to_text(sample_html)
    assert "# Test Article" in extracted
    assert "## Overview" in extracted
    assert "Spitha optimizes KV prefix caching" in extracted
    assert "- Fast TTFT" in extracted
    assert "llama-server -fa on" in extracted
    assert "hidden noise" not in extracted
    assert "Home | About" not in extracted
    assert "Copyright 2026" not in extracted

    big_html = "<html><body><main>" + ("<p>" + "word " * 100 + "</p>\n") * 20 + "</main></body></html>"

    def fetch_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=big_html, headers={"content-type": "text/html; charset=utf-8"})

    spill = SpillStore(tmp_path, max_chars=3000)
    async with httpx.AsyncClient(transport=httpx.MockTransport(fetch_handler)) as client:
        fetched = await web_fetch(
            "https://example.com/big",
            max_chars=400,
            spill_store=spill,
            client=client,
        )
    assert "spill_id=" in fetched
    assert len(spill.list_spills()) == 1


# ---------------------------------------------------------------------------
# MCP lazy-loading client tests (stdio mock server + HTTP mock server)
# ---------------------------------------------------------------------------


_MOCK_STDIO_MCP_SERVER = textwrap.dedent(
    """
    import json
    import sys

    for raw in sys.stdin:
        raw = raw.strip()
        if not raw:
            continue
        req = json.loads(raw)
        method = req.get("method")
        req_id = req.get("id")
        if req_id is None:
            # notification (e.g. notifications/initialized)
            continue
        if method == "initialize":
            result = {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "mock-stdio", "version": "1.0"},
            }
        elif method == "tools/list":
            result = {
                "tools": [
                    {
                        "name": "add",
                        "description": "Add two integers",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "a": {"type": "integer"},
                                "b": {"type": "integer"},
                            },
                            "required": ["a", "b"],
                        },
                    },
                    {
                        "name": "echo",
                        "description": "Echo a string",
                        "inputSchema": {
                            "type": "object",
                            "properties": {"text": {"type": "string"}},
                            "required": ["text"],
                        },
                    },
                ]
            }
        elif method == "tools/call":
            params = req.get("params") or {}
            tname = params.get("name")
            args = params.get("arguments") or {}
            if tname == "add":
                val = int(args["a"]) + int(args["b"])
                result = {"content": [{"type": "text", "text": str(val)}]}
            elif tname == "echo":
                result = {"content": [{"type": "text", "text": f"ECHO:{args['text']}"}]}
            else:
                sys.stdout.write(json.dumps({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": f"unknown tool {tname}"},
                }) + "\\n")
                sys.stdout.flush()
                continue
        else:
            result = {}

        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": req_id, "result": result}) + "\\n")
        sys.stdout.flush()
    """
)


async def test_mcp_stdio_lazy_loading_and_invocation(tmp_path: Path) -> None:
    cfg = MCPServerConfig(
        name="mathbox",
        transport="stdio",
        command=[sys.executable, "-u", "-c", _MOCK_STDIO_MCP_SERVER],
    )
    mgr = MCPManager([cfg])
    reg = create_default_registry(tmp_path, SpillStore(tmp_path), mcp_manager=mgr)

    try:
        # Verify ONLY the 2 tiny static MCP meta-tools exist in the LLM schema
        tool_names = set(reg.names())
        assert "mcp_list" in tool_names
        assert "mcp_call" in tool_names
        assert "add" not in tool_names
        assert "echo" not in tool_names

        # Still NOT connected before first per-server call
        assert mgr.is_connected("mathbox") is False

        # Listing servers does NOT spawn subprocesses
        servers_res = await reg.execute(ToolCall(id="m1", name="mcp_list", arguments={}))
        assert servers_res.is_error is False
        assert "mathbox (stdio, not connected)" in servers_res.content
        assert mgr.is_connected("mathbox") is False

        # Inspecting server tools lazily connects
        tools_res = await reg.execute(
            ToolCall(id="m2", name="mcp_list", arguments={"server": "mathbox"})
        )
        assert tools_res.is_error is False
        assert mgr.is_connected("mathbox") is True
        assert "add(a: integer, b: integer)" in tools_res.content
        assert "echo(text: string)" in tools_res.content

        # Invoking a remote MCP tool works
        call_res = await reg.execute(
            ToolCall(
                id="m3",
                name="mcp_call",
                arguments={"server": "mathbox", "tool": "add", "arguments": {"a": 19, "b": 23}},
            )
        )
        assert call_res.is_error is False
        assert call_res.content == "42"

        # Unknown remote tool surfaces clean error
        err_res = await reg.execute(
            ToolCall(
                id="m4",
                name="mcp_call",
                arguments={"server": "mathbox", "tool": "missing", "arguments": {}},
            )
        )
        assert err_res.is_error is True
        assert "unknown tool missing" in err_res.content
    finally:
        await mgr.close()

    assert mgr.connected_servers == []


async def test_mcp_http_lazy_loading_and_session_header() -> None:
    seen_methods: list[str] = []
    seen_sessions: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        method = payload.get("method")
        req_id = payload.get("id")
        seen_methods.append(method)
        seen_sessions.append(request.headers.get("mcp-session-id"))

        if req_id is None:
            return httpx.Response(202, json={"ok": True})
        if method == "initialize":
            return httpx.Response(
                200,
                json={"jsonrpc": "2.0", "id": req_id, "result": {"protocolVersion": "2024-11-05"}},
                headers={"Mcp-Session-Id": "sess-99"},
            )
        if method == "tools/list":
            return httpx.Response(
                200,
                text='event: message\ndata: {"jsonrpc":"2.0","id":'
                + str(req_id)
                + ',"result":{"tools":[{"name":"ping","description":"Ping server","inputSchema":{"type":"object","properties":{}}}]}}\n\n',
                headers={"content-type": "text/event-stream"},
            )
        if method == "tools/call":
            return httpx.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"content": [{"type": "text", "text": "pong"}]},
                },
            )
        if method == "jsonrpc_err":
            return httpx.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": "Method not found"},
                },
            )
        return httpx.Response(400, json={"error": "bad method"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        cfg = MCPServerConfig(name="remote", transport="http", url="http://mcp.local/rpc")
        async with MCPManager([cfg], http_client=client) as mgr:
            assert seen_methods == []
            listed = await mgr.mcp_list("remote")
            assert "ping()" in listed
            out = await mgr.mcp_call("remote", "ping", {})
            assert out == "pong"

            with pytest.raises(MCPError, match="Method not found"):
                await mgr._connections["remote"].request("jsonrpc_err")
            with pytest.raises(MCPError, match="400"):
                await mgr._connections["remote"].request("unknown_method")

    assert seen_methods[:4] == ["initialize", "notifications/initialized", "tools/list", "tools/call"]
    assert seen_sessions[1] == "sess-99"
    assert seen_sessions[2] == "sess-99"
