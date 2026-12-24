"""Unit tests for Spitha core: types, config, LLMClient, ContextManager, and AgentLoop."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from spitha.agent.loop import AgentLoop, parse_fallback_tool_calls
from spitha.config import (
    AgentIdentityConfig,
    ContextConfig,
    MCPServerConfig,
    MemoryConfig,
    ServerConfig,
    SpithaConfig,
    config_exists,
    config_to_dict,
    load_config,
    save_config,
    save_default_config,
)
from spitha.context.manager import (
    DEFAULT_SYSTEM_PROMPT,
    ContextManager,
    build_system_prompt,
    estimate_tokens,
)
from spitha.llm.client import LLMClient
from spitha.types import StreamEvent, ToolCall, ToolResult, ToolSpec


def _sse_response(chunks: list[dict[str, Any] | str]) -> httpx.Response:
    lines: list[str] = []
    for item in chunks:
        if isinstance(item, str):
            lines.append(f"data: {item}")
        else:
            lines.append(f"data: {json.dumps(item)}")
        lines.append("")
    body = ("\n".join(lines) + "\n").encode("utf-8")
    return httpx.Response(
        status_code=200,
        headers={"content-type": "text/event-stream"},
        content=body,
    )


# ---------------------------------------------------------------------------
# Config tests
# ---------------------------------------------------------------------------


def test_config_save_and_load_roundtrip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "SPITHA_URL",
        "SPITHA_MODEL",
        "SPITHA_CTX",
        "SPITHA_API_KEY",
        "SPITHA_DATA_DIR",
        "SPITHA_THEME",
        "SPITHA_MAX_STEPS",
        "SPITHA_AGENT_NAME",
        "SPITHA_USER_NAME",
    ):
        monkeypatch.delenv(var, raising=False)

    cfg_path = save_default_config(tmp_path / "config.toml")
    assert cfg_path.is_file()

    loaded = load_config(cfg_path, workspace=tmp_path)
    assert loaded.server.base_url == "http://127.0.0.1:8080"
    assert loaded.server.slot_id == 0
    assert loaded.server.cache_prompt is True
    assert loaded.context.n_ctx == 16384
    assert loaded.context.compact_threshold == pytest.approx(0.75)
    assert loaded.context.max_tool_output_chars == 8000
    assert loaded.memory.enabled is True
    assert loaded.theme == "auto"
    assert loaded.max_steps == 30
    assert config_to_dict(loaded)["theme"] == "auto"
    assert config_to_dict(loaded)["max_steps"] == 30
    assert loaded.temperature == pytest.approx(0.6)


def test_config_local_toml_and_env_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    toml_text = """
theme = "catppuccin"
temperature = 0.4
top_p = 0.9
data_dir = "{data_dir}"

[server]
base_url = "http://192.168.1.50:8080/"
model = "qwen3-coder-30b"
slot_id = 1
cache_prompt = true
backend = "llama-server"

[context]
n_ctx = 32768
compact_threshold = 0.8
max_tool_output_chars = 4000
keep_recent_turns = 3

[memory]
enabled = true
max_preamble_chars = 1200

[[mcp_servers]]
name = "docs"
transport = "stdio"
command = ["python", "-m", "docs_mcp"]
""".format(data_dir=(tmp_path / "data").as_posix())

    (tmp_path / "spitha.toml").write_text(toml_text, encoding="utf-8")

    monkeypatch.setenv("SPITHA_URL", "http://100.64.0.2:9090/")
    monkeypatch.setenv("SPITHA_MODEL", "override-model")
    monkeypatch.setenv("SPITHA_CTX", "24576")
    monkeypatch.setenv("SPITHA_API_KEY", "secret-key")
    monkeypatch.delenv("SPITHA_DATA_DIR", raising=False)
    monkeypatch.delenv("SPITHA_THEME", raising=False)

    cfg = load_config(workspace=tmp_path)
    assert cfg.theme == "catppuccin"
    assert cfg.server.base_url == "http://100.64.0.2:9090"
    assert cfg.server.model == "override-model"
    assert cfg.server.api_key == "secret-key"
    assert cfg.server.slot_id == 1
    assert cfg.context.n_ctx == 24576
    assert cfg.context.keep_recent_turns == 3
    assert cfg.memory.db_path == tmp_path / "data" / "memory.db"
    assert len(cfg.mcp_servers) == 1
    assert cfg.mcp_servers[0].name == "docs"
    assert cfg.mcp_servers[0].command == ["python", "-m", "docs_mcp"]

    monkeypatch.setenv("SPITHA_THEME", "amber")
    cfg_override = load_config(workspace=tmp_path)
    assert cfg_override.theme == "amber"
    assert config_to_dict(cfg_override)["theme"] == "amber"


def test_config_missing_explicit_path_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "does_not_exist.toml")


def test_config_windows_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    from spitha import config as cfg_mod

    monkeypatch.setattr(cfg_mod.sys, "platform", "win32")
    monkeypatch.setenv("APPDATA", "C:/Users/Alex/AppData/Roaming")
    monkeypatch.setenv("LOCALAPPDATA", "C:/Users/Alex/AppData/Local")

    assert cfg_mod.default_config_path() == Path("C:/Users/Alex/AppData/Roaming/spitha/config.toml")
    assert cfg_mod.default_data_dir() == Path("C:/Users/Alex/AppData/Local/spitha")


def test_save_config_roundtrip_with_agent_identity_and_special_chars(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for var in (
        "SPITHA_URL",
        "SPITHA_MODEL",
        "SPITHA_CTX",
        "SPITHA_API_KEY",
        "SPITHA_DATA_DIR",
        "SPITHA_THEME",
        "SPITHA_AGENT_NAME",
        "SPITHA_USER_NAME",
    ):
        monkeypatch.delenv(var, raising=False)

    custom_data = tmp_path / "custom_data"
    cfg = SpithaConfig(
        server=ServerConfig(
            base_url="http://100.64.0.10:8081",
            api_key='tok-"quoted"\\secret',
            model="qwen3.6-35b-a3b",
            slot_id=0,
            cache_prompt=True,
            timeout_s=180.0,
            backend="llama-server",
        ),
        context=ContextConfig(
            n_ctx=32768,
            compact_threshold=0.8,
            max_tool_output_chars=4096,
            keep_recent_turns=3,
            reserve_output_tokens=1024,
        ),
        memory=MemoryConfig(
            db_path=custom_data / "custom.db",
            max_preamble_chars=1200,
            enabled=True,
        ),
        agent=AgentIdentityConfig(
            name='Atlas "Σπίθα"',
            user_name="Alex\\Dev",
            role="Systems & GPU engineer",
            style='Concise, direct; no fluff\t"zero filler"',
            max_identity_chars=320,
        ),
        mcp_servers=[
            MCPServerConfig(
                name="fs",
                transport="stdio",
                command=["npx", "-y", "@mcp/server", r"C:\Users\Alex\proj"],
                env={"API_TOKEN": 'a"b\\c'},
            )
        ],
        workspace=tmp_path,
        data_dir=custom_data,
        theme="minimal",
        max_steps=45,
        temperature=0.5,
        top_p=0.9,
        extra_body={"repeat_penalty": 1.05},
    )

    out_path = save_config(cfg, tmp_path / "spitha.toml")
    assert out_path.is_file()

    monkeypatch.delenv("SPITHA_MAX_STEPS", raising=False)
    loaded = load_config(out_path, workspace=tmp_path)
    assert loaded.theme == "minimal"
    assert loaded.max_steps == 45
    assert loaded.temperature == pytest.approx(0.5)
    assert loaded.top_p == pytest.approx(0.9)
    assert loaded.server.base_url == "http://100.64.0.10:8081"
    assert loaded.server.api_key == 'tok-"quoted"\\secret'
    assert loaded.server.model == "qwen3.6-35b-a3b"
    assert loaded.context.n_ctx == 32768
    assert loaded.context.keep_recent_turns == 3
    assert loaded.memory.db_path == custom_data / "custom.db"
    assert loaded.agent.name == 'Atlas "Σπίθα"'
    assert loaded.agent.user_name == "Alex\\Dev"
    assert loaded.agent.role == "Systems & GPU engineer"
    assert loaded.agent.style == 'Concise, direct; no fluff\t"zero filler"'
    assert loaded.agent.max_identity_chars == 320
    assert loaded.extra_body == {"repeat_penalty": 1.05}
    assert len(loaded.mcp_servers) == 1
    assert loaded.mcp_servers[0].command == ["npx", "-y", "@mcp/server", r"C:\Users\Alex\proj"]
    assert loaded.mcp_servers[0].env == {"API_TOKEN": 'a"b\\c'}

    as_dict = config_to_dict(loaded)
    assert as_dict["agent"]["name"] == 'Atlas "Σπίθα"'
    assert as_dict["agent"]["user_name"] == "Alex\\Dev"

    # Env overrides for agent identity & max_steps
    monkeypatch.setenv("SPITHA_AGENT_NAME", "Nova")
    monkeypatch.setenv("SPITHA_USER_NAME", "Sam")
    monkeypatch.setenv("SPITHA_MAX_STEPS", "60")
    overridden = load_config(out_path, workspace=tmp_path)
    assert overridden.agent.name == "Nova"
    assert overridden.agent.user_name == "Sam"
    assert overridden.max_steps == 60

    # [agent].max_steps TOML alias is also supported
    monkeypatch.delenv("SPITHA_MAX_STEPS", raising=False)
    agent_steps_toml = tmp_path / "agent_steps.toml"
    agent_steps_toml.write_text("[agent]\nmax_steps = 22\n", encoding="utf-8")
    assert load_config(agent_steps_toml, workspace=tmp_path).max_steps == 22


def test_config_exists_helper(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from spitha import config as cfg_mod

    fake_user_cfg = tmp_path / "user_home" / "config.toml"
    monkeypatch.setattr(cfg_mod, "default_config_path", lambda: fake_user_cfg)

    ws = tmp_path / "workspace"
    ws.mkdir()
    assert config_exists(ws) is False

    # Local spitha.toml triggers True
    (ws / "spitha.toml").write_text('theme = "auto"\n', encoding="utf-8")
    assert config_exists(ws) is True

    # Removing local falls back to user config
    (ws / "spitha.toml").unlink()
    assert config_exists(ws) is False
    fake_user_cfg.parent.mkdir(parents=True)
    fake_user_cfg.write_text('theme = "auto"\n', encoding="utf-8")
    assert config_exists(ws) is True


def test_build_system_prompt_determinism_cap_and_kv_stability() -> None:
    # Default / None identity returns DEFAULT_SYSTEM_PROMPT byte-for-byte unchanged
    assert build_system_prompt(None) == DEFAULT_SYSTEM_PROMPT
    assert build_system_prompt(AgentIdentityConfig()) == DEFAULT_SYSTEM_PROMPT

    identity = AgentIdentityConfig(
        name="Atlas",
        user_name="Alex",
        role="Principal local-LLM engineer",
        style="Concise and technical",
        max_identity_chars=400,
    )
    p1 = build_system_prompt(identity)
    p2 = build_system_prompt(identity)
    assert p1 == p2
    assert p1.startswith(DEFAULT_SYSTEM_PROMPT + "\n\n")
    block = p1[len(DEFAULT_SYSTEM_PROMPT) + 2 :]
    assert len(block.splitlines()) <= 3
    assert "Atlas" in block
    assert "Alex" in block
    assert "Principal local-LLM engineer." in block
    assert "Concise and technical." in block
    assert len(block) <= 400

    # Strict character cap enforcement
    long_identity = AgentIdentityConfig(
        name="Atlas",
        user_name="Alex",
        role="x" * 300,
        style="y" * 300,
        max_identity_chars=80,
    )
    capped = build_system_prompt(long_identity)
    capped_block = capped[len(DEFAULT_SYSTEM_PROMPT) + 2 :]
    assert len(capped_block) <= 80
    assert capped_block.endswith("...")

    # Zero cap returns base prompt untouched
    assert (
        build_system_prompt(AgentIdentityConfig(name="Atlas", max_identity_chars=0))
        == DEFAULT_SYSTEM_PROMPT
    )

    # Zero KV-prefix invalidation across turns with custom identity
    cm = ContextManager(ContextConfig(n_ctx=16384), system_prompt=p1)
    fp0 = cm.prefix_fingerprint()
    cm.add_user("Turn 1")
    msgs1 = cm.to_openai_messages()
    cm.add_assistant("Reply 1")
    cm.add_user("Turn 2")
    msgs2 = cm.to_openai_messages()
    assert cm.prefix_fingerprint() == fp0
    assert msgs2[: len(msgs1)] == msgs1


# ---------------------------------------------------------------------------
# LLMClient tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_llm_client_llama_server_streaming_and_timings() -> None:
    captured_payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/props":
            return httpx.Response(
                200,
                json={
                    "default_generation_settings": {"n_ctx": 16384},
                    "total_slots": 1,
                },
            )
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if request.url.path == "/slots":
            return httpx.Response(200, json=[{"id": 0, "n_ctx": 16384}])
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "qwen3-30b-a3b"}]})
        if request.url.path == "/v1/chat/completions":
            captured_payloads.append(json.loads(request.content.decode("utf-8")))
            return _sse_response(
                [
                    {
                        "choices": [
                            {"index": 0, "delta": {"reasoning_content": "Let me check."}, "finish_reason": None}
                        ]
                    },
                    {
                        "choices": [
                            {"index": 0, "delta": {"content": "Hello "}, "finish_reason": None}
                        ]
                    },
                    {
                        "choices": [
                            {"index": 0, "delta": {"content": "world!"}, "finish_reason": None}
                        ]
                    },
                    {
                        "choices": [
                            {
                                "index": 0,
                                "delta": {
                                    "tool_calls": [
                                        {
                                            "index": 0,
                                            "id": "call_abc",
                                            "type": "function",
                                            "function": {"name": "read_", "arguments": '{"path": '},
                                        }
                                    ]
                                },
                                "finish_reason": None,
                            }
                        ]
                    },
                    {
                        "choices": [
                            {
                                "index": 0,
                                "delta": {
                                    "tool_calls": [
                                        {
                                            "index": 0,
                                            "function": {"name": "file", "arguments": '"README.md"}'},
                                        }
                                    ]
                                },
                                "finish_reason": "tool_calls",
                            }
                        ],
                        "timings": {
                            "cache_n": 3420,
                            "prompt_n": 128,
                            "prompt_ms": 42.0,
                            "prompt_per_second": 3047.6,
                            "predicted_n": 24,
                            "predicted_ms": 500.0,
                            "predicted_per_second": 48.0,
                        },
                    },
                    "[DONE]",
                ]
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    async with LLMClient(
        ServerConfig(base_url="http://mock-llama:8080", model="qwen3-30b-a3b", slot_id=0),
        transport=transport,
    ) as client:
        assert (await client.health())["status"] == "ok"
        assert (await client.props())["total_slots"] == 1
        assert await client.detect_n_ctx() == 16384
        assert (await client.slots())[0]["id"] == 0
        assert await client.list_models() == ["qwen3-30b-a3b"]

        events: list[StreamEvent] = []
        async for ev in client.stream_chat([{"role": "user", "content": "hi"}]):
            events.append(ev)

    assert len(captured_payloads) == 1
    req = captured_payloads[0]
    assert req["cache_prompt"] is True
    assert req["id_slot"] == 0
    assert req["timings_per_token"] is False
    assert req["stream"] is True
    assert req["stream_options"] == {"include_usage": True}

    reasoning = "".join(e.text for e in events if e.kind == "reasoning")
    tokens = "".join(e.text for e in events if e.kind == "token")
    assert reasoning == "Let me check."
    assert tokens == "Hello world!"

    timings_events = [e for e in events if e.kind == "timings"]
    assert len(timings_events) == 1
    t = timings_events[0].timings
    assert t is not None
    assert t.cached_tokens == 3420
    assert t.prompt_tokens == 3548
    assert t.generated_tokens == 24
    assert t.gen_tps == pytest.approx(48.0)
    assert t.prompt_tps == pytest.approx(3047.6)
    assert t.cache_hit_ratio == pytest.approx(3420 / 3548, abs=1e-3)

    done_events = [e for e in events if e.kind == "done"]
    assert len(done_events) == 1
    tool_calls = done_events[0].metadata["tool_calls"]
    assert len(tool_calls) == 1
    assert tool_calls[0].id == "call_abc"
    assert tool_calls[0].name == "read_file"
    assert tool_calls[0].arguments == {"path": "README.md"}


@pytest.mark.asyncio
async def test_llm_client_falls_back_when_server_rejects_llama_fields() -> None:
    attempts: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if request.url.path == "/props":
            return httpx.Response(404)
        if request.url.path == "/v1/chat/completions":
            body = json.loads(request.content.decode("utf-8"))
            attempts.append(body)
            if "cache_prompt" in body or "id_slot" in body:
                return httpx.Response(400, json={"error": "unknown field cache_prompt"})
            return _sse_response(
                [
                    {"choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": "stop"}]},
                    {
                        "choices": [],
                        "usage": {
                            "prompt_tokens": 100,
                            "completion_tokens": 12,
                            "prompt_tokens_details": {"cached_tokens": 80},
                        },
                    },
                    "[DONE]",
                ]
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    async with LLMClient(
        ServerConfig(base_url="http://mock-openai:8080", backend="auto"),
        transport=transport,
    ) as client:
        events = [e async for e in client.stream_chat([{"role": "user", "content": "ping"}])]
        assert client.backend == "openai"

    assert len(attempts) == 2
    assert "cache_prompt" in attempts[0]
    assert "cache_prompt" not in attempts[1]
    assert "id_slot" not in attempts[1]

    done = [e for e in events if e.kind == "done"][0]
    assert done.timings is not None
    assert done.timings.prompt_tokens == 100
    assert done.timings.cached_tokens == 80
    assert done.timings.cache_hit_ratio == pytest.approx(0.8)
    assert done.timings.generated_tokens == 12
    assert done.timings.gen_tps > 0


# ---------------------------------------------------------------------------
# ContextManager KV-prefix stability & epoch compaction tests
# ---------------------------------------------------------------------------


def test_context_manager_prefix_stability_and_immutable_preamble() -> None:
    cm = ContextManager(
        ContextConfig(n_ctx=16384, compact_threshold=0.75),
        system_prompt="STATIC SYSTEM PROMPT",
    )
    cm.set_initial_preamble("Pinned fact: user prefers Python 3.12.")

    fp_init = cm.prefix_fingerprint()

    cm.add_user("Turn 1 question")
    msgs_t1 = cm.to_openai_messages()
    assert cm.prefix_fingerprint() == fp_init

    # Attempting to mutate preamble mid-epoch must raise
    with pytest.raises(RuntimeError):
        cm.set_initial_preamble("Mutated memory")

    tc = ToolCall(id="call_1", name="read_file", arguments={"b": 2, "a": 1})
    cm.add_assistant("Reading file.", tool_calls=[tc])
    cm.add_tool_result(ToolResult(tool_call_id="call_1", name="read_file", content="file data"))
    msgs_t2 = cm.to_openai_messages()

    # Exact byte-for-byte prefix check: msgs_t1 is an exact prefix of msgs_t2
    assert msgs_t2[: len(msgs_t1)] == msgs_t1
    assert cm.prefix_fingerprint() == fp_init
    assert cm.prefix_fingerprint(len(msgs_t1)) == cm.prefix_fingerprint(len(msgs_t1))

    cm.add_assistant("Done with turn 1.")
    cm.add_user("Turn 2 question")
    msgs_t3 = cm.to_openai_messages()
    assert msgs_t3[: len(msgs_t2)] == msgs_t2
    assert cm.prefix_fingerprint() == fp_init


def test_context_manager_discrete_epoch_compaction() -> None:
    cm = ContextManager(
        ContextConfig(
            n_ctx=600,
            compact_threshold=0.5,  # triggers at 300 tokens
            keep_recent_turns=1,
            reserve_output_tokens=100,
        ),
        system_prompt="SYS",
        epoch_preamble="Base memory.",
    )
    assert cm.epoch == 1
    assert not cm.needs_compaction()

    # Add 3 turns with enough text to exceed 300 tokens
    for i in range(1, 4):
        cm.add_user(f"User turn {i}: " + ("alpha " * 55))
        cm.add_assistant(f"Assistant turn {i}: " + ("beta " * 55))

    assert cm.needs_compaction()
    to_drop = cm.messages_to_summarize()
    assert len(to_drop) == 4  # Turns 1 and 2 dropped; Turn 3 kept

    stats = cm.compact(
        summary="- Discussed turns 1 and 2.",
        new_preamble="Refreshed memory.",
    )
    assert stats["old_epoch"] == 1
    assert stats["new_epoch"] == 2
    assert stats["dropped_messages"] == 4
    assert stats["kept_messages"] == 2
    assert stats["after_tokens"] < stats["before_tokens"]
    assert cm.epoch == 2

    msgs = cm.to_openai_messages()
    assert msgs[0] == {"role": "system", "content": "SYS"}
    assert "Refreshed memory." in msgs[1]["content"]
    assert "Discussed turns 1 and 2." in msgs[1]["content"]
    assert msgs[2]["role"] == "user"
    assert "User turn 3" in msgs[2]["content"]

    # Prefix stays frozen again in Epoch 2
    fp_epoch2 = cm.prefix_fingerprint()
    cm.add_user("Turn 4 in epoch 2")
    assert cm.prefix_fingerprint() == fp_epoch2


# ---------------------------------------------------------------------------
# Fallback <tool_call> parser tests
# ---------------------------------------------------------------------------


def test_parse_fallback_tool_calls() -> None:
    raw = (
        "I will inspect the files.\n"
        '<tool_call>\n{"name": "read_file", "arguments": {"path": "a.py"}}\n</tool_call>\n'
        '<tool_call>```json\n{"name": "search_files", "args": {"pattern": "TODO"}}\n```</tool_call>'
    )
    cleaned, calls = parse_fallback_tool_calls(raw)
    assert cleaned == "I will inspect the files."
    assert len(calls) == 2
    assert calls[0].name == "read_file"
    assert calls[0].arguments == {"path": "a.py"}
    assert calls[1].name == "search_files"
    assert calls[1].arguments == {"pattern": "TODO"}


def test_parse_fallback_tool_calls_ignores_malformed_json() -> None:
    raw = "Oops <tool_call>{not valid json}</tool_call> text."
    cleaned, calls = parse_fallback_tool_calls(raw)
    assert calls == []
    assert cleaned == raw


# ---------------------------------------------------------------------------
# AgentLoop end-to-end tests
# ---------------------------------------------------------------------------


class _FakeTools:
    def specs(self) -> list[ToolSpec]:
        return [
            ToolSpec(
                name="echo",
                description="Echo text",
                parameters={"type": "object", "properties": {"msg": {"type": "string"}}},
            ),
            ToolSpec(
                name="boom",
                description="Always fails",
                parameters={"type": "object", "properties": {}},
            ),
        ]

    async def execute(self, call: ToolCall) -> ToolResult:
        if call.name == "boom":
            raise RuntimeError("kaboom")
        return ToolResult(
            tool_call_id=call.id,
            name=call.name,
            content=f"echo:{call.arguments.get('msg', '')}",
        )


class _FakeMemory:
    def __init__(self) -> None:
        self.preamble_calls = 0
        self.recorded_turns: list[tuple[str, str]] = []
        self.recorded_episodes: list[tuple[str, int, str]] = []

    def build_epoch_preamble(self, max_chars: int = 1600) -> str:
        self.preamble_calls += 1
        return "Pinned: target GPU is RTX 4070 SUPER 12GB."[:max_chars]

    def record_turn(self, user_input: str, assistant_output: str) -> None:
        self.recorded_turns.append((user_input, assistant_output))

    def record_episode(self, session_id: str, epoch: int, summary: str) -> None:
        self.recorded_episodes.append((session_id, epoch, summary))


@pytest.mark.asyncio
async def test_agent_loop_multiturn_tool_calls_preserve_exact_kv_prefix() -> None:
    sent_requests: list[dict[str, Any]] = []
    turn_counter = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal turn_counter
        if request.url.path == "/props":
            return httpx.Response(200, json={"default_generation_settings": {"n_ctx": 16384}})
        if request.url.path == "/v1/chat/completions":
            body = json.loads(request.content.decode("utf-8"))
            sent_requests.append(body)
            turn_counter += 1
            if turn_counter == 1:
                # Native tool call
                return _sse_response(
                    [
                        {
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {
                                        "tool_calls": [
                                            {
                                                "index": 0,
                                                "id": "call_1",
                                                "function": {
                                                    "name": "echo",
                                                    "arguments": '{"msg": "hi"}',
                                                },
                                            }
                                        ]
                                    },
                                    "finish_reason": "tool_calls",
                                }
                            ],
                            "timings": {"cache_n": 0, "prompt_n": 200, "predicted_n": 10, "predicted_per_second": 55.0},
                        },
                        "[DONE]",
                    ]
                )
            if turn_counter == 2:
                # Fallback <tool_call> XML block for local models
                return _sse_response(
                    [
                        {
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {
                                        "content": '<tool_call>{"name": "boom", "arguments": {}}</tool_call>'
                                    },
                                    "finish_reason": "stop",
                                }
                            ],
                            "timings": {"cache_n": 210, "prompt_n": 25, "predicted_n": 12, "predicted_per_second": 52.0},
                        },
                        "[DONE]",
                    ]
                )
            return _sse_response(
                [
                    {
                        "choices": [
                            {"index": 0, "delta": {"content": "All done!"}, "finish_reason": "stop"}
                        ],
                        "timings": {"cache_n": 247, "prompt_n": 18, "predicted_n": 5, "predicted_per_second": 50.0},
                    },
                    "[DONE]",
                ]
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    memory = _FakeMemory()
    ctx = ContextManager(ContextConfig(n_ctx=16384))

    async with LLMClient(ServerConfig(base_url="http://mock:8080"), transport=transport) as client:
        loop = AgentLoop(client=client, context=ctx, tools=_FakeTools(), memory=memory)
        events = [e async for e in loop.run_turn("Run echo then boom")]

    # Memory preamble built ONCE at init — never invalidated mid-epoch!
    assert memory.preamble_calls == 1
    assert len(memory.recorded_turns) == 1
    assert memory.recorded_turns[0][1] == "All done!"

    # Verify 3 LLM calls happened and message prefixes are strictly byte-for-byte identical
    assert len(sent_requests) == 3
    m1 = sent_requests[0]["messages"]
    m2 = sent_requests[1]["messages"]
    m3 = sent_requests[2]["messages"]

    assert json.dumps(m2[: len(m1)], sort_keys=True) == json.dumps(m1, sort_keys=True)
    assert json.dumps(m3[: len(m2)], sort_keys=True) == json.dumps(m2, sort_keys=True)

    # Verify tools stayed deterministically sorted across every call
    assert [t["function"]["name"] for t in sent_requests[0]["tools"]] == ["boom", "echo"]
    assert sent_requests[0]["tools"] == sent_requests[1]["tools"] == sent_requests[2]["tools"]

    # Verify tool_end captured both success and graceful error
    tool_ends = [e for e in events if e.kind == "tool_end"]
    assert len(tool_ends) == 2
    assert tool_ends[0].tool_result is not None
    assert tool_ends[0].tool_result.content == "echo:hi"
    assert tool_ends[0].tool_result.is_error is False
    assert tool_ends[1].tool_result is not None
    assert tool_ends[1].tool_result.is_error is True
    assert "kaboom" in tool_ends[1].tool_result.content

    done = [e for e in events if e.kind == "done"][-1]
    assert done.text == "All done!"
    assert done.timings is not None
    assert done.timings.cache_hit_ratio > 0.9


@pytest.mark.asyncio
async def test_agent_loop_auto_compaction_triggers_and_records_episode() -> None:
    call_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        if request.url.path == "/props":
            return httpx.Response(200, json={"default_generation_settings": {"n_ctx": 500}})
        if request.url.path == "/v1/chat/completions":
            body = json.loads(request.content.decode("utf-8"))
            call_count += 1
            if "Summarize the conversation transcript" in body["messages"][0]["content"]:
                return _sse_response(
                    [
                        {
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {"content": "- User asked big questions."},
                                    "finish_reason": "stop",
                                }
                            ]
                        },
                        "[DONE]",
                    ]
                )
            return _sse_response(
                [
                    {
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"content": "Reply " + ("word " * 40)},
                                "finish_reason": "stop",
                            }
                        ],
                        "timings": {"cache_n": 0, "prompt_n": 120, "predicted_n": 50},
                    },
                    "[DONE]",
                ]
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    memory = _FakeMemory()
    ctx = ContextManager(
        ContextConfig(
            n_ctx=500,
            compact_threshold=0.55,
            keep_recent_turns=1,
            reserve_output_tokens=100,
        ),
        system_prompt="SYS",
    )

    async with LLMClient(ServerConfig(base_url="http://mock:8080"), transport=transport) as client:
        loop = AgentLoop(client=client, context=ctx, memory=memory)
        _ = [e async for e in loop.run_turn("Turn 1 " + ("hello " * 40))]
        _ = [e async for e in loop.run_turn("Turn 2 " + ("world " * 40))]
        events_t3 = [e async for e in loop.run_turn("Turn 3 short")]

    compaction_events = [e for e in events_t3 if e.kind == "compaction"]
    assert len(compaction_events) == 1
    assert compaction_events[0].metadata["old_epoch"] == 1
    assert compaction_events[0].metadata["new_epoch"] == 2
    assert ctx.epoch == 2
    assert len(memory.recorded_episodes) == 1
    assert memory.preamble_calls == 2  # Once at init, once at compaction!
    assert estimate_tokens("hello world") > 0


@pytest.mark.asyncio
async def test_agent_loop_handles_server_error_gracefully() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/props":
            return httpx.Response(200, json={"default_generation_settings": {"n_ctx": 4096}})
        if request.url.path == "/v1/chat/completions":
            return httpx.Response(500, text="internal server failure")
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    ctx = ContextManager(ContextConfig(n_ctx=4096))
    async with LLMClient(ServerConfig(base_url="http://mock:8080"), transport=transport) as client:
        loop = AgentLoop(client=client, context=ctx)
        events = [e async for e in loop.run_turn("trigger error")]

    errors = [e for e in events if e.kind == "error"]
    assert len(errors) == 1
    assert "500" in errors[0].text
    assert events[-1].kind == "done"


def test_context_manager_reset_and_single_turn_compaction() -> None:
    cm = ContextManager(ContextConfig(n_ctx=500, keep_recent_turns=2), system_prompt="SYS")
    cm.add_user("Big task")
    for i in range(4):
        tc = ToolCall(id=f"c{i}", name="read_file", arguments={"p": f"f{i}.py"})
        cm.add_assistant("Reading", tool_calls=[tc])
        cm.add_tool_result(ToolResult(tool_call_id=f"c{i}", name="read_file", content="x" * 200))

    stats = cm.compact("Read four files.")
    assert stats["dropped_messages"] == 8
    assert stats["kept_messages"] == 1
    assert cm.epoch == 2

    cm.reset(new_preamble="Clean start")
    assert cm.epoch == 3
    assert len(cm.messages) == 0
    assert cm.epoch_preamble == "Clean start"


# ---------------------------------------------------------------------------
# Self-updater tests
# ---------------------------------------------------------------------------


def test_updater_detect_install_mode_variants(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from spitha import updater

    # 1. git_editable inside repo checkout
    repo = tmp_path / "spitha-repo"
    pkg_file = repo / "src" / "spitha" / "updater.py"
    pkg_file.parent.mkdir(parents=True)
    pkg_file.write_text("", encoding="utf-8")
    (repo / ".git").mkdir()
    (repo / "pyproject.toml").write_text('[project]\nname = "spitha"\n', encoding="utf-8")
    monkeypatch.setattr(updater, "_git_short_head", lambda _root, _r=None: "abc1234")

    info_git = updater.detect_install_mode(package_file=pkg_file)
    assert info_git.mode == "git_editable"
    assert info_git.repo_root == repo.resolve()
    assert info_git.current_commit == "abc1234"
    assert info_git.config_path.name == "config.toml"
    assert info_git.memory_db_path.name == "memory.db"

    # 2. uv_tool layout
    uv_pkg = (
        tmp_path
        / "home"
        / ".local"
        / "share"
        / "uv"
        / "tools"
        / "spitha"
        / "lib"
        / "python3.12"
        / "site-packages"
        / "spitha"
        / "updater.py"
    )
    uv_pkg.parent.mkdir(parents=True)
    uv_pkg.write_text("", encoding="utf-8")
    info_uv = updater.detect_install_mode(
        package_file=uv_pkg,
        executable_path=tmp_path / "uv" / "tools" / "spitha" / "bin" / "python",
    )
    assert info_uv.mode == "uv_tool"
    assert info_uv.repo_root is None

    # 3. plain pip / venv install
    pip_pkg = tmp_path / "venv" / "lib" / "site-packages" / "spitha" / "updater.py"
    pip_pkg.parent.mkdir(parents=True)
    pip_pkg.write_text("", encoding="utf-8")
    info_pip = updater.detect_install_mode(
        package_file=pip_pkg,
        executable_path=tmp_path / "venv" / "bin" / "python",
    )
    assert info_pip.mode == "pip"
    assert info_pip.repo_root is None


@pytest.mark.asyncio
async def test_updater_check_for_update_mocked_github_api(tmp_path: Path) -> None:
    from spitha.updater import InstallInfo, check_for_update

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/commits/main"):
            return httpx.Response(
                200,
                json={
                    "sha": "9f8e7d6c5b4a32109876543210fedcba98765432",
                    "commit": {
                        "message": "Add spitha scan & update\n\nDetailed body",
                        "committer": {"date": "2026-12-24T01:00:00Z"},
                    },
                },
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    install = InstallInfo(
        mode="git_editable",
        repo_root=tmp_path,
        current_version="0.1.0",
        current_commit="b580fb5",
        config_path=tmp_path / "config.toml",
        memory_db_path=tmp_path / "memory.db",
    )

    async with httpx.AsyncClient(transport=transport) as client:
        res = await check_for_update(install, client=client)
        assert res.error == ""
        assert res.remote_commit == "9f8e7d6"
        assert res.remote_message == "Add spitha scan & update"
        assert res.remote_date == "2026-12-24T01:00:00Z"
        assert res.update_available is True

        # Up-to-date commit returns False
        install_same = InstallInfo(
            mode="git_editable",
            repo_root=tmp_path,
            current_version="0.1.0",
            current_commit="9f8e7d6",
            config_path=tmp_path / "config.toml",
            memory_db_path=tmp_path / "memory.db",
        )
        res_same = await check_for_update(install_same, client=client)
        assert res_same.update_available is False


def test_updater_editable_clean_pull_dirty_refusal_and_preserves_user_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess

    from spitha import updater
    from spitha.updater import InstallInfo, run_update

    cfg_file = tmp_path / "user_config" / "config.toml"
    cfg_file.parent.mkdir(parents=True)
    cfg_file.write_text('theme = "amber"\n', encoding="utf-8")

    mem_file = tmp_path / "user_data" / "memory.db"
    mem_file.parent.mkdir(parents=True)
    mem_file.write_bytes(b"SQLITE_USER_MEMORIES_SENTINEL")

    install = InstallInfo(
        mode="git_editable",
        repo_root=tmp_path / "repo",
        current_version="0.1.0",
        current_commit="1111111",
        config_path=cfg_file,
        memory_db_path=mem_file,
    )

    # 1. Dirty working tree refusal when force=False
    dirty_calls: list[list[str]] = []

    def dirty_runner(cmd: list[str], cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
        dirty_calls.append(cmd)
        if cmd == ["git", "status", "--porcelain"]:
            return subprocess.CompletedProcess(cmd, 0, stdout=" M src/spitha/config.py\n", stderr="")
        raise AssertionError(f"Unexpected command on dirty tree: {cmd}")

    res_dirty = run_update(install, force=False, runner=dirty_runner)
    assert res_dirty.success is False
    assert res_dirty.updated is False
    assert "uncommitted changes" in res_dirty.message.lower()
    assert dirty_calls == [["git", "status", "--porcelain"]]

    # 2. Clean editable pull + uv sync
    monkeypatch.setattr(updater.shutil, "which", lambda name: "/usr/bin/uv" if name == "uv" else None)
    clean_calls: list[list[str]] = []

    def clean_runner(cmd: list[str], cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
        clean_calls.append(cmd)
        if cmd == ["git", "status", "--porcelain"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if cmd == ["git", "pull", "--ff-only", "origin", "main"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="Updating 1111111..2222222\n", stderr="")
        if cmd == ["git", "rev-parse", "--short", "HEAD"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="2222222\n", stderr="")
        if cmd == ["uv", "sync"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="Audited 31 packages\n", stderr="")
        raise AssertionError(f"Unexpected command: {cmd}")

    res_clean = run_update(install, force=False, runner=clean_runner)
    assert res_clean.success is True
    assert res_clean.updated is True
    assert res_clean.previous_commit == "1111111"
    assert res_clean.new_commit == "2222222"
    assert res_clean.command_run == ["git", "pull", "--ff-only", "origin", "main"]
    assert clean_calls == [
        ["git", "status", "--porcelain"],
        ["git", "pull", "--ff-only", "origin", "main"],
        ["git", "rev-parse", "--short", "HEAD"],
        ["uv", "sync"],
    ]
    assert res_clean.preserved_paths == [cfg_file, mem_file]

    # Verify user config & SQLite memory files were completely untouched!
    assert cfg_file.read_text(encoding="utf-8") == 'theme = "amber"\n'
    assert mem_file.read_bytes() == b"SQLITE_USER_MEMORIES_SENTINEL"


def test_updater_uv_tool_and_pip_upgrade(tmp_path: Path) -> None:
    import subprocess

    from spitha.updater import REPO_GIT_URL, InstallInfo, run_update

    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text('theme = "minimal"\n', encoding="utf-8")
    mem_file = tmp_path / "memory.db"
    mem_file.write_bytes(b"MEMORY_OK")

    # uv_tool upgrade
    uv_calls: list[list[str]] = []

    def uv_runner(cmd: list[str], cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
        uv_calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="Installed 1 executable: spitha\n", stderr="")

    uv_install = InstallInfo(
        mode="uv_tool",
        repo_root=None,
        current_version="0.1.0",
        current_commit="b580fb5",
        config_path=cfg_file,
        memory_db_path=mem_file,
    )
    res_uv = run_update(uv_install, runner=uv_runner)
    assert res_uv.success is True
    assert res_uv.updated is True
    assert uv_calls == [["uv", "tool", "install", "--force", "--upgrade", f"git+{REPO_GIT_URL}"]]
    assert res_uv.preserved_paths == [cfg_file, mem_file]

    # pip upgrade
    pip_calls: list[list[str]] = []

    def pip_runner(cmd: list[str], cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
        pip_calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="Successfully installed spitha\n", stderr="")

    pip_install = InstallInfo(
        mode="pip",
        repo_root=None,
        current_version="0.1.0",
        current_commit="",
        config_path=cfg_file,
        memory_db_path=mem_file,
    )
    res_pip = run_update(pip_install, runner=pip_runner)
    assert res_pip.success is True
    assert res_pip.updated is True
    assert pip_calls[0][1:] == ["-m", "pip", "install", "--upgrade", f"git+{REPO_GIT_URL}"]

    # User data untouched
    assert cfg_file.read_text(encoding="utf-8") == 'theme = "minimal"\n'
    assert mem_file.read_bytes() == b"MEMORY_OK"


@pytest.mark.asyncio
async def test_agent_loop_graceful_step_limit_wrapup_preserves_kv_prefix() -> None:
    assert "edit_file" in DEFAULT_SYSTEM_PROMPT
    assert "relative paths" in DEFAULT_SYSTEM_PROMPT

    sent_requests: list[dict[str, Any]] = []
    call_idx = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_idx
        if request.url.path == "/props":
            return httpx.Response(200, json={"default_generation_settings": {"n_ctx": 16384}})
        if request.url.path == "/v1/chat/completions":
            body = json.loads(request.content.decode("utf-8"))
            sent_requests.append(body)
            call_idx += 1
            if call_idx <= 2:
                return _sse_response(
                    [
                        {
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {
                                        "tool_calls": [
                                            {
                                                "index": 0,
                                                "id": f"call_{call_idx}",
                                                "function": {
                                                    "name": "echo",
                                                    "arguments": json.dumps({"msg": f"step-{call_idx}"}),
                                                },
                                            }
                                        ]
                                    },
                                    "finish_reason": "tool_calls",
                                }
                            ],
                            "timings": {
                                "cache_n": 180 if call_idx == 2 else 0,
                                "prompt_n": 20 if call_idx == 2 else 180,
                                "predicted_n": 8,
                                "predicted_per_second": 55.0,
                            },
                        },
                        "[DONE]",
                    ]
                )
            # Final tool-free wrap-up pass
            return _sse_response(
                [
                    {
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"content": "Completed steps 1 and 2; ready to continue."},
                                "finish_reason": "stop",
                            }
                        ],
                        "timings": {
                            "cache_n": 235,
                            "prompt_n": 18,
                            "predicted_n": 10,
                            "predicted_per_second": 58.0,
                        },
                    },
                    "[DONE]",
                ]
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    memory = _FakeMemory()
    ctx = ContextManager(ContextConfig(n_ctx=16384))

    async with LLMClient(ServerConfig(base_url="http://mock:8080"), transport=transport) as client:
        default_loop = AgentLoop(client=client, context=ContextManager())
        assert default_loop.max_steps == 30

        loop = AgentLoop(client=client, context=ctx, tools=_FakeTools(), memory=memory, max_steps=2)
        events = [e async for e in loop.run_turn("Build multi-file game")]

    # 2 tool steps + 1 graceful tool-free wrap-up pass
    assert len(sent_requests) == 3
    assert "tools" in sent_requests[0]
    assert "tools" in sent_requests[1]
    assert "tools" not in sent_requests[2]

    # Exact byte-for-byte KV prefix stability through the wrap-up pass!
    m1 = sent_requests[0]["messages"]
    m2 = sent_requests[1]["messages"]
    m3 = sent_requests[2]["messages"]
    assert json.dumps(m2[: len(m1)], sort_keys=True) == json.dumps(m1, sort_keys=True)
    assert json.dumps(m3[: len(m2)], sort_keys=True) == json.dumps(m2, sort_keys=True)
    assert m3[-1]["role"] == "user"
    assert "Step limit reached" in m3[-1]["content"]

    # Zero error events, streamed wrap-up text, and done metadata flags step_limit_reached
    assert [e for e in events if e.kind == "error"] == []
    streamed_text = "".join(e.text for e in events if e.kind == "token")
    assert "Completed steps 1 and 2" in streamed_text

    done = [e for e in events if e.kind == "done"][-1]
    assert done.text == "Completed steps 1 and 2; ready to continue."
    assert done.metadata == {"step_limit_reached": True, "max_steps": 2}
    assert done.timings is not None
    assert done.timings.cache_hit_ratio > 0.9
    assert len(memory.recorded_turns) == 1



