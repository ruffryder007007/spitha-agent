"""Tests for Spitha CLI commands and interactive TUI telemetry HUD."""

from __future__ import annotations

import io
import json
import re
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from prompt_toolkit.completion import CompleteEvent
from prompt_toolkit.document import Document
from rich.console import Console
from typer.testing import CliRunner

from spitha.cli.app import app
from spitha.cli.banner import (
    SPITHA_LOGO_LINES,
    render_connection_card,
    render_welcome_banner,
    render_wordmark,
)
from spitha.cli.init_wizard import (
    DetectedServer,
    probe_local_servers,
    run_init_wizard,
)
from spitha.cli.themes import BUILTIN_THEMES, SpithaTheme, list_themes, resolve_theme
from spitha.cli.tui import (
    SessionStats,
    SpithaSlashCompleter,
    SpithaTUI,
    _SparkSpinner,
    _StreamingFooter,
    _ThinkTagSplitter,
    copy_to_clipboard,
    format_context_bar,
    format_telemetry_bar,
)
from spitha.config import AgentIdentityConfig, MCPServerConfig, SpithaConfig, load_config
from spitha.memory.store import MemoryStore
from spitha.tuner.benchmark import BenchmarkResult, ServerInfo, TurnBenchResult
from spitha.tuner.hardware import RTX_4070_SUPER_64GB, plan_launch
from spitha.tuner.hf import HFLaunchRecommendation, HFModelCandidate, HFQuantOption
from spitha.tuner.scan import DetectedHardware
from spitha.types import Message, StreamEvent, ToolCall, ToolResult, TurnTimings
from spitha.updater import InstallInfo, UpdateCheckResult, UpdateResult

runner = CliRunner()

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def _strip_ansi(text: str) -> str:
    """Remove ANSI SGR escape sequences so CLI assertions work under FORCE_COLOR / CI."""
    return _ANSI_RE.sub("", text)


# ---------------------------------------------------------------------------
# Telemetry bar & TUI unit tests
# ---------------------------------------------------------------------------


def test_format_telemetry_bar_high_kv_hit_green() -> None:
    timings = TurnTimings(
        ttft_ms=180.0,
        prompt_tokens=3548,
        cached_tokens=3420,
        generated_tokens=120,
        gen_tps=48.2,
        cache_hit_ratio=3420 / 3548,
        context_used_tokens=3548,
        context_limit_tokens=16384,
        epoch=1,
    )
    bar = format_telemetry_bar(timings)
    plain = bar.plain
    assert "⚡ 48.2 tok/s" in plain
    assert "TTFT 180ms" in plain
    assert "KV hit 96.4% (3,420/3,548)" in plain
    assert "Ctx 22% (3.5k/16k)" in plain
    assert "Epoch 1" in plain
    assert "cache miss" not in plain

    # Verify green styling applied to the KV hit span
    kv_spans = [s for s in bar.spans if "KV hit" in plain[s.start : s.end]]
    assert kv_spans and "green" in str(kv_spans[0].style)


def test_format_telemetry_bar_medium_kv_hit_yellow() -> None:
    timings = TurnTimings(
        ttft_ms=420.0,
        prompt_tokens=2000,
        cached_tokens=1400,
        gen_tps=36.0,
        cache_hit_ratio=0.70,
        context_used_tokens=2000,
        context_limit_tokens=16384,
        epoch=2,
    )
    bar = format_telemetry_bar(timings)
    plain = bar.plain
    assert "KV hit 70.0% (1,400/2,000)" in plain
    assert "Epoch 2" in plain
    kv_spans = [s for s in bar.spans if "KV hit" in plain[s.start : s.end]]
    assert kv_spans and "yellow" in str(kv_spans[0].style)


def test_format_telemetry_bar_low_kv_hit_red_warning() -> None:
    timings = TurnTimings(
        ttft_ms=1250.0,
        prompt_tokens=4000,
        cached_tokens=400,
        gen_tps=28.5,
        cache_hit_ratio=0.10,
        context_used_tokens=4000,
        context_limit_tokens=16384,
        epoch=1,
    )
    bar = format_telemetry_bar(timings, ascii_only=True)
    plain = bar.plain
    assert "* 28.5 tok/s" in plain
    assert "KV hit 10.0% (400/4,000) ! cache miss" in plain
    kv_spans = [s for s in bar.spans if "KV hit" in plain[s.start : s.end]]
    assert kv_spans and "red" in str(kv_spans[0].style)


def test_think_tag_splitter_across_chunk_boundaries() -> None:
    splitter = _ThinkTagSplitter()
    chunks = ["Hello ", "<thi", "nk>secret ", "plan</th", "ink> done!"]
    segments: list[tuple[bool, str]] = []
    for ch in chunks:
        segments.extend(splitter.feed(ch))
    segments.extend(splitter.flush())

    normal = "".join(t for is_r, t in segments if not is_r)
    reasoning = "".join(t for is_r, t in segments if is_r)
    assert normal == "Hello  done!"
    assert reasoning == "secret plan"


class _FakeContext:
    def __init__(self) -> None:
        self.epoch = 1

    def estimate_context_tokens(self) -> int:
        return 1234


class _FakeAgent:
    def __init__(self) -> None:
        self.context = _FakeContext()
        self.cleared = False
        self.compacted = False

    def clear(self) -> None:
        self.cleared = True
        self.context.epoch += 1

    async def compact(self) -> AsyncIterator[StreamEvent]:
        self.compacted = True
        self.context.epoch += 1
        yield StreamEvent(kind="compaction", text="Compacted 4 turns into Epoch 2.")

    async def run_turn(self, user_text: str) -> AsyncIterator[StreamEvent]:
        yield StreamEvent(kind="reasoning", text="checking files")
        call = ToolCall(id="call_1", name="read_file", arguments={"path": "README.md"})
        yield StreamEvent(kind="tool_start", tool_call=call)
        yield StreamEvent(
            kind="tool_end",
            tool_call=call,
            tool_result=ToolResult(
                tool_call_id="call_1",
                name="read_file",
                content="preview...",
                spilled_id="abc12345",
                original_chars=9500,
            ),
        )
        yield StreamEvent(kind="token", text=f"Answer to: {user_text}")
        timings = TurnTimings(
            ttft_ms=150.0,
            prompt_tokens=2000,
            cached_tokens=1900,
            generated_tokens=25,
            gen_tps=52.0,
            cache_hit_ratio=0.95,
            context_used_tokens=2000,
            context_limit_tokens=16384,
            epoch=self.context.epoch,
        )
        yield StreamEvent(kind="timings", timings=timings)
        yield StreamEvent(kind="done", text=f"Answer to: {user_text}", timings=timings)


class _FakeMCP:
    def status(self) -> list[dict[str, Any]]:
        return [
            {
                "name": "docs",
                "transport": "stdio",
                "connected": False,
                "cached_tools": 0,
            }
        ]


@pytest.mark.asyncio
async def test_tui_turn_and_slash_commands(tmp_path: Path) -> None:
    buf = io.StringIO()
    test_console = Console(file=buf, force_terminal=False, width=120)
    store = MemoryStore(tmp_path / "mem.db")
    cfg = SpithaConfig(
        mcp_servers=[MCPServerConfig(name="docs", transport="stdio", command=["echo", "hi"])]
    )
    agent = _FakeAgent()
    tui = SpithaTUI(
        agent=agent,
        config=cfg,
        memory_store=store,
        mcp_manager=_FakeMCP(),
        console=test_console,
    )

    try:
        timings = await tui.run_turn("hello")
        assert timings is not None
        assert tui.stats.turns == 1
        assert tui.stats.spill_count == 1
        assert tui.last_thinking == "checking files"
        out = buf.getvalue()
        # Default show_thinking=False emits compact 1-line summary instead of dumping reasoning
        assert "Thought for" in out
        assert "/think last" in out
        assert "checking files" not in out
        assert "spilled=abc12345" in out
        assert "Answer to: hello" in out
        assert "52.0 tok/s" in out

        assert not await tui.handle_slash_command("/help")
        assert not await tui.handle_slash_command("/stats")
        assert not await tui.handle_slash_command("/remember RTX 4070 SUPER has 12GB VRAM")
        assert not await tui.handle_slash_command("/memory 4070")
        assert not await tui.handle_slash_command("/mcp")
        assert not await tui.handle_slash_command("/think last")
        assert not await tui.handle_slash_command("/think")
        assert tui.show_thinking is True
        assert not await tui.handle_slash_command("/theme")
        assert not await tui.handle_slash_command("/theme catppuccin")
        assert tui.theme.name == "catppuccin"
        assert not await tui.handle_slash_command("/compact")
        assert agent.compacted is True
        assert not await tui.handle_slash_command("/clear")
        assert agent.cleared is True
        assert tui.last_thinking == ""
        assert await tui.handle_slash_command("/quit") is True

        full_out = buf.getvalue()
        assert "Spitha Slash Commands" in full_out
        assert "Session Telemetry" in full_out
        assert "Pinned memory #1" in full_out
        assert "RTX 4070 SUPER has 12GB VRAM" in full_out
        assert "Configured MCP Servers" in full_out
        assert "Last Turn Reasoning" in full_out
        assert "checking files" in full_out
        assert "Switched theme to catppuccin" in full_out
        assert "Compacted 4 turns" in full_out
    finally:
        store.close()


def test_session_stats_aggregates() -> None:
    stats = SessionStats()
    stats.record_timings(
        TurnTimings(ttft_ms=400.0, prompt_tokens=1000, cached_tokens=0, gen_tps=40.0, generated_tokens=50)
    )
    stats.record_timings(
        TurnTimings(ttft_ms=100.0, prompt_tokens=1500, cached_tokens=1400, gen_tps=50.0, generated_tokens=60)
    )
    assert stats.turns == 2
    assert stats.avg_gen_tps == pytest.approx(45.0)
    assert stats.avg_ttft_ms == pytest.approx(250.0)
    assert stats.total_cached_tokens == 1400
    assert stats.total_prompt_tokens == 2500
    assert stats.overall_cache_hit_pct == pytest.approx(56.0)


# ---------------------------------------------------------------------------
# Typer CLI tests
# ---------------------------------------------------------------------------


def test_cli_help() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    out = _strip_ansi(result.output)
    for cmd in (
        "init",
        "scan",
        "update",
        "chat",
        "ask",
        "discover",
        "launch",
        "profiles",
        "bench",
        "doctor",
        "memory",
        "config",
    ):
        assert cmd in out


def test_cli_profiles() -> None:
    result = runner.invoke(app, ["profiles", "--vram", "12", "--ram", "64"])
    assert result.exit_code == 0
    out = _strip_ansi(result.output)
    assert "qwen3-coder-30b-a3b" in out
    assert "qwen3-30b-a3b" in out
    assert "gpt-oss-20b" in out
    assert "qwen3-14b" in out
    assert "qwen3-8b" in out
    assert "--n-cpu-moe" in out


def test_cli_launch_profile_and_scripts(tmp_path: Path) -> None:
    res = runner.invoke(
        app,
        ["launch", "qwen3-30b-a3b", "--vram", "12", "--ram", "64", "--threads", "8"],
    )
    assert res.exit_code == 0
    out = _strip_ansi(res.output)
    assert "Qwen3-30B-A3B" in out
    assert "--n-cpu-moe" in out
    assert "-fa on" in out
    assert "-ctk q8_0" in out
    assert "-np 1" in out
    assert "--cache-reuse 256" in out

    ps1_path = tmp_path / "start.ps1"
    res_ps1 = runner.invoke(
        app,
        [
            "launch",
            "qwen3-coder-30b-a3b",
            "--vram",
            "12",
            "--ram",
            "64",
            "--threads",
            "8",
            "--ctx",
            "16384",
            "--kv",
            "q8_0",
            "--write-script",
            "ps1",
            "--output",
            str(ps1_path),
        ],
    )
    assert res_ps1.exit_code == 0
    assert ps1_path.is_file()
    ps1_text = ps1_path.read_text(encoding="utf-8")
    assert "--n-cpu-moe" in ps1_text
    assert "-fa" in ps1_text and "on" in ps1_text
    assert "-ctk" in ps1_text and "q8_0" in ps1_text
    assert "-np" in ps1_text and "1" in ps1_text
    assert "--cache-reuse" in ps1_text

    sh_path = tmp_path / "start.sh"
    res_sh = runner.invoke(
        app,
        [
            "launch",
            "qwen3-coder-30b-a3b",
            "--vram",
            "12",
            "--ram",
            "64",
            "--threads",
            "8",
            "--write-script",
            "sh",
            "--output",
            str(sh_path),
        ],
    )
    assert res_sh.exit_code == 0
    assert sh_path.is_file()
    sh_text = sh_path.read_text(encoding="utf-8")
    assert sh_text.startswith("#!/usr/bin/env bash")
    assert "--n-cpu-moe" in sh_text


def test_cli_config_init_and_show(tmp_path: Path) -> None:
    cfg_file = tmp_path / "spitha.toml"
    res_init = runner.invoke(app, ["config", "init", "--path", str(cfg_file)])
    assert res_init.exit_code == 0
    assert cfg_file.is_file()

    # Refuses overwrite without --force
    res_dup = runner.invoke(app, ["config", "init", "--path", str(cfg_file)])
    assert res_dup.exit_code == 1

    # Succeeds with --force
    res_force = runner.invoke(app, ["config", "init", "--path", str(cfg_file), "--force"])
    assert res_force.exit_code == 0

    res_show = runner.invoke(app, ["config", "show", "--path", str(cfg_file), "--json"])
    assert res_show.exit_code == 0
    parsed = json.loads(res_show.output)
    assert parsed["server"]["base_url"] == "http://127.0.0.1:8080"
    assert parsed["context"]["n_ctx"] == 16384


def test_cli_memory_crud_and_stats(tmp_path: Path) -> None:
    db = tmp_path / "test_memory.db"

    res_add = runner.invoke(
        app,
        [
            "memory",
            "add",
            "Gaming PC has RTX 4070 SUPER 12GB and 64GB DDR5",
            "--category",
            "project",
            "--tags",
            "hardware,gpu",
            "--pinned",
            "--db",
            str(db),
        ],
    )
    assert res_add.exit_code == 0
    add_out = _strip_ansi(res_add.output)
    assert "Saved memory #1" in add_out
    assert "[pinned]" in add_out

    res_search = runner.invoke(app, ["memory", "search", "4070", "--db", str(db)])
    assert res_search.exit_code == 0
    assert "RTX 4070 SUPER" in _strip_ansi(res_search.output)

    res_list = runner.invoke(app, ["memory", "list", "--db", str(db)])
    assert res_list.exit_code == 0
    assert "RTX 4070 SUPER" in _strip_ansi(res_list.output)

    res_stats = runner.invoke(app, ["memory", "stats", "--db", str(db)])
    assert res_stats.exit_code == 0
    assert "Spitha Memory Stats" in _strip_ansi(res_stats.output)

    res_del = runner.invoke(app, ["memory", "delete", "1", "--db", str(db)])
    assert res_del.exit_code == 0
    assert "Deleted memory #1" in _strip_ansi(res_del.output)


def test_cli_doctor_mocked_optimal_and_multi_slot_warning(monkeypatch: pytest.MonkeyPatch) -> None:
    def _make_mock_client(total_slots: int, n_ctx: int = 16384) -> Any:
        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/health":
                return httpx.Response(200, json={"status": "ok"})
            if request.url.path == "/props":
                return httpx.Response(
                    200,
                    json={
                        "model_alias": "qwen3-coder-30b-a3b",
                        "model_path": "D:\\Models\\Qwen3-Coder-30B-A3B-Q4_K_M.gguf",
                        "build_info": "b5432-abcdef0",
                        "total_slots": total_slots,
                        "default_generation_settings": {"n_ctx": n_ctx},
                    },
                )
            if request.url.path == "/slots":
                return httpx.Response(
                    200,
                    json=[{"id": i, "n_ctx": n_ctx} for i in range(total_slots)],
                )
            return httpx.Response(404)

        transport = httpx.MockTransport(handler)
        from spitha.llm.client import LLMClient as RealLLMClient

        def _factory(cfg: SpithaConfig) -> RealLLMClient:
            return RealLLMClient(cfg, transport=transport)

        return _factory

    # 1. Optimal single-slot server
    monkeypatch.setattr("spitha.cli.app.LLMClient", _make_mock_client(total_slots=1))
    res_ok = runner.invoke(app, ["doctor", "--url", "http://127.0.0.1:8080"])
    assert res_ok.exit_code == 0
    ok_out = _strip_ansi(res_ok.output)
    assert "qwen3-coder-30b-a3b" in ok_out
    assert "b5432-abcdef0" in ok_out
    assert "Qwen3-Coder-30B-A3B-Q4_K_M.gguf" in ok_out
    assert "winget upgrade ggml.llamacpp" in ok_out
    assert "16,384" in ok_out
    assert "optimal -np 1" in ok_out

    # 2. Misconfigured multi-slot server warns user
    monkeypatch.setattr("spitha.cli.app.LLMClient", _make_mock_client(total_slots=4))
    res_warn = runner.invoke(app, ["doctor", "--url", "http://127.0.0.1:8080"])
    assert res_warn.exit_code == 0
    warn_out = _strip_ansi(res_warn.output)
    assert "4 parallel slots" in warn_out
    assert "-np 1" in warn_out


def test_cli_bench_mocked(monkeypatch: pytest.MonkeyPatch) -> None:
    async def _fake_bench(**kwargs: Any) -> BenchmarkResult:
        return BenchmarkResult(
            base_url=kwargs["base_url"],
            model=kwargs["model"],
            slot_id=kwargs["slot_id"],
            server_info=ServerInfo(
                base_url=kwargs["base_url"],
                healthy=True,
                health_status="ok",
                is_llama_server=True,
                n_ctx=16384,
                total_slots=1,
                latency_ms=4.2,
            ),
            turns=[
                TurnBenchResult(
                    turn=1,
                    ttft_ms=650.0,
                    total_ms=1600.0,
                    prompt_tokens=300,
                    cached_tokens=0,
                    generated_tokens=50,
                    prompt_tps=460.0,
                    gen_tps=51.2,
                    cache_hit_ratio=0.0,
                ),
                TurnBenchResult(
                    turn=2,
                    ttft_ms=110.0,
                    total_ms=1050.0,
                    prompt_tokens=40,
                    cached_tokens=350,
                    generated_tokens=50,
                    prompt_tps=363.0,
                    gen_tps=52.0,
                    cache_hit_ratio=350 / 390,
                ),
            ],
            cold_ttft_ms=650.0,
            cold_prompt_tps=460.0,
            warm_avg_ttft_ms=110.0,
            warm_avg_cache_hit_ratio=350 / 390,
            avg_gen_tps=51.6,
            speedup_factor=5.91,
            suggestions=["Well-tuned! Warm KV cache hit is 89.7%."],
        )

    monkeypatch.setattr("spitha.cli.app.benchmark_server", _fake_bench)
    res = runner.invoke(app, ["bench", "--url", "http://127.0.0.1:8080", "--turns", "2"])
    assert res.exit_code == 0
    bench_out = _strip_ansi(res.output)
    assert "KV-Cache Multi-Turn Benchmark" in bench_out
    assert "5.91x speedup" in bench_out
    assert "Well-tuned!" in bench_out


def test_cli_ask_json_mocked(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    sse_body = (
        'data: {"choices":[{"delta":{"content":"Spitha is fast!"}}]}\n\n'
        'data: {"choices":[{"delta":{},"finish_reason":"stop"}],"timings":{"cache_n":200,"prompt_n":20,"predicted_n":4,"predicted_per_second":55.0,"prompt_ms":40.0}}\n\n'
        "data: [DONE]\n\n"
    )

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/props":
            return httpx.Response(200, json={"default_generation_settings": {"n_ctx": 16384}})
        if request.url.path == "/v1/chat/completions":
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=sse_body.encode("utf-8"),
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    from spitha.llm.client import LLMClient as RealLLMClient

    monkeypatch.setattr(
        "spitha.cli.app.LLMClient",
        lambda cfg: RealLLMClient(cfg, transport=transport),
    )

    res = runner.invoke(
        app,
        [
            "ask",
            "Say hi",
            "--url",
            "http://127.0.0.1:8080",
            "--workspace",
            str(tmp_path),
            "--no-memory",
            "--json",
        ],
    )
    assert res.exit_code == 0
    data = json.loads(res.output)
    assert data["response"] == "Spitha is fast!"
    assert data["timings"]["gen_tps"] == pytest.approx(55.0)
    assert data["timings"]["cached_tokens"] == 200


def test_cli_discover_mocked(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    async def _fake_search(**kwargs: Any) -> list[HFModelCandidate]:
        captured.update(kwargs)
        return [
            HFModelCandidate(
                repo_id="unsloth/Qwen3.5-35B-A3B-GGUF",
                author="unsloth",
                downloads=12500,
                likes=420,
                trending_score=98.5,
                last_modified="2026-12-20T00:00:00Z",
                is_moe=True,
                is_trusted_quantizer=True,
                gguf_architecture="qwen3moe",
                gguf_total_params_b=35.0,
                estimated_size_gb=19.8,
                recommended_quant="UD-Q4_K_XL",
                fit_summary="MoE VRAM+RAM (~19.8GB)",
            ),
            HFModelCandidate(
                repo_id="bartowski/MiniMoE-20B-A3B-GGUF",
                author="bartowski",
                downloads=8400,
                likes=210,
                trending_score=74.0,
                last_modified="2026-12-19T00:00:00Z",
                is_moe=True,
                is_trusted_quantizer=True,
                gguf_architecture="qwen3moe",
                gguf_total_params_b=20.0,
                estimated_size_gb=11.6,
                recommended_quant="Q4_K_M",
                fit_summary="MoE VRAM+RAM (~11.6GB)",
            ),
        ]

    monkeypatch.setattr("spitha.cli.app.search_hf_gguf", _fake_search)
    res = runner.invoke(app, ["discover", "qwen3.5", "--new", "--moe", "--limit", "5"])
    assert res.exit_code == 0
    assert captured["query"] == "qwen3.5"
    assert captured["sort"] == "lastModified"
    assert captured["moe_only"] is True
    assert captured["limit"] == 5
    # Verify key content appears (strip ANSI and handle line-folding in narrow test terminal)
    clean_out = _strip_ansi(res.output)
    flat = clean_out.replace("\n", "")
    assert "unsloth/Qwen3.5-35B-A3B-GGUF" in flat
    assert "UD-Q4_K_XL" in clean_out
    assert "spitha launch hf:unsloth/Qwen3.5-35B-A3B-GGUF" in flat


def test_cli_launch_hf_mocked_and_scripts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    captured: dict[str, Any] = {}

    async def _fake_inspect(repo_id: str, **kwargs: Any) -> HFLaunchRecommendation:
        captured["repo_id"] = repo_id
        captured.update(kwargs)
        hf_spec = "unsloth/Qwen3.5-35B-A3B-GGUF:UD-Q4_K_XL"
        plan = plan_launch(
            "qwen3-coder-30b-a3b",
            hardware=kwargs.get("hardware", RTX_4070_SUPER_64GB),
            n_ctx=kwargs.get("n_ctx", 16384),
            kv_quant=kwargs.get("kv_quant", "q8_0"),
            host=kwargs.get("host", "0.0.0.0"),
            port=kwargs.get("port", 8080),
            hf_spec=hf_spec,
        )
        sel = HFQuantOption(
            quant="UD-Q4_K_XL",
            files=["Qwen3.5-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", "Qwen3.5-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"],
            primary_file="Qwen3.5-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
            total_size_bytes=int(19.5 * (1024**3)),
            total_size_gb=19.5,
            shard_count=2,
            fits_vram_only=False,
            fits_system=True,
        )
        alt = HFQuantOption(
            quant="IQ4_XS",
            files=["Qwen3.5-35B-A3B-IQ4_XS.gguf"],
            primary_file="Qwen3.5-35B-A3B-IQ4_XS.gguf",
            total_size_bytes=int(16.8 * (1024**3)),
            total_size_gb=16.8,
            shard_count=1,
            fits_vram_only=False,
            fits_system=True,
        )
        return HFLaunchRecommendation(
            repo_id="unsloth/Qwen3.5-35B-A3B-GGUF",
            selected_quant="UD-Q4_K_XL",
            hf_spec=hf_spec,
            selected_option=sel,
            available_quants=[alt, sel],
            gguf_info=None,
            metadata_source="gguf_range",
            plan=plan,
            notes=["Day-0 models may require latest llama.cpp (`winget upgrade ggml.llamacpp`)."],
        )

    monkeypatch.setattr("spitha.cli.app.inspect_hf_repo", _fake_inspect)

    ps1_out = tmp_path / "hf-start.ps1"
    res_ps1 = runner.invoke(
        app,
        [
            "launch",
            "hf:unsloth/Qwen3.5-35B-A3B-GGUF",
            "--vram",
            "12",
            "--ram",
            "64",
            "--threads",
            "8",
            "--write-script",
            "ps1",
            "--output",
            str(ps1_out),
        ],
    )
    assert res_ps1.exit_code == 0
    assert captured["repo_id"] == "hf:unsloth/Qwen3.5-35B-A3B-GGUF"
    ps1_out_clean = _strip_ansi(res_ps1.output)
    assert "UD-Q4_K_XL" in ps1_out_clean
    assert "IQ4_XS" in ps1_out_clean
    assert "-hf" in ps1_out_clean
    assert ps1_out.is_file()
    ps1_text = ps1_out.read_text(encoding="utf-8")
    assert "'-hf'" in ps1_text
    assert "'unsloth/Qwen3.5-35B-A3B-GGUF:UD-Q4_K_XL'" in ps1_text
    assert "'--n-cpu-moe'" in ps1_text

    sh_out = tmp_path / "hf-start.sh"
    res_sh = runner.invoke(
        app,
        [
            "launch",
            "unsloth/Qwen3.5-35B-A3B-GGUF:UD-Q4_K_XL",
            "--vram",
            "12",
            "--ram",
            "64",
            "--threads",
            "8",
            "--write-script",
            "sh",
            "--output",
            str(sh_out),
        ],
    )
    assert res_sh.exit_code == 0
    assert sh_out.is_file()
    sh_text = sh_out.read_text(encoding="utf-8")
    assert sh_text.startswith("#!/usr/bin/env bash")
    assert "-hf" in sh_text
    assert "unsloth/Qwen3.5-35B-A3B-GGUF:UD-Q4_K_XL" in sh_text


# ---------------------------------------------------------------------------
# Themes, Omarchy auto-detection, completer, toolbar & live Markdown tests
# ---------------------------------------------------------------------------


def test_themes_presets_and_omarchy_parsing(tmp_path: Path) -> None:
    themes = list_themes()
    for expected in ("auto", "omarchy", "tokyo-night", "catppuccin", "minimal", "amber"):
        assert expected in themes

    for preset in BUILTIN_THEMES:
        resolved = resolve_theme(preset)
        assert resolved.name == preset
        assert resolved.accent
        assert resolved.code_theme

    with pytest.raises(ValueError, match="Unknown theme"):
        resolve_theme("nonexistent-theme")

    # Dark Omarchy colors.toml
    dark_toml = tmp_path / "dark_colors.toml"
    dark_toml.write_text(
        'accent = "#89b4fa"\n'
        'background = "#11111b"\n'
        'foreground = "#cdd6f4"\n'
        'color1 = "#f38ba8"\n'
        'color2 = "#a6e3a1"\n'
        'color3 = "#f9e2af"\n'
        'color6 = "#94e2d5"\n'
        'color8 = "#585b70"\n',
        encoding="utf-8",
    )
    omarchy_dark = resolve_theme("auto", omarchy_path=dark_toml)
    assert omarchy_dark.name == "omarchy"
    assert omarchy_dark.accent == "#89b4fa"
    assert omarchy_dark.accent_dim == "#94e2d5"
    assert omarchy_dark.error == "#f38ba8"
    assert omarchy_dark.success == "#a6e3a1"
    assert omarchy_dark.warning == "#f9e2af"
    assert omarchy_dark.muted == "#585b70"
    assert omarchy_dark.toolbar_bg == "#11111b"
    assert omarchy_dark.toolbar_fg == "#cdd6f4"
    assert omarchy_dark.code_theme == "monokai"

    # Light Omarchy colors.toml selects light syntax theme
    light_toml = tmp_path / "light_colors.toml"
    light_toml.write_text(
        'accent = "#1e66f5"\nbackground = "#eff1f5"\nforeground = "#4c4f69"\n',
        encoding="utf-8",
    )
    omarchy_light = resolve_theme("omarchy", omarchy_path=light_toml)
    assert omarchy_light.name == "omarchy"
    assert omarchy_light.code_theme == "friendly"

    # Missing or malformed Omarchy file falls back cleanly to tokyo-night
    missing = resolve_theme("auto", omarchy_path=tmp_path / "missing.toml")
    assert missing.name == "tokyo-night"
    bad_toml = tmp_path / "bad.toml"
    bad_toml.write_text("not = [valid toml", encoding="utf-8")
    assert resolve_theme("omarchy", omarchy_path=bad_toml).name == "tokyo-night"


def test_slash_completer_commands_and_themes() -> None:
    completer = SpithaSlashCompleter()
    ev = CompleteEvent()

    # Non-slash text yields nothing
    assert list(completer.get_completions(Document("hello world"), ev)) == []

    # Prefix `/th` matches /think and /theme with descriptions
    th_comps = list(completer.get_completions(Document("/th"), ev))
    th_texts = {c.text: c.display_meta_text for c in th_comps}
    assert "/think" in th_texts
    assert "/theme" in th_texts
    assert th_texts["/theme"]

    # `/theme ` offers all theme names
    theme_comps = list(completer.get_completions(Document("/theme "), ev))
    theme_names = [c.text for c in theme_comps]
    assert "tokyo-night" in theme_names
    assert "catppuccin" in theme_names
    assert "omarchy" in theme_names

    # `/theme cat` narrows to catppuccin
    cat_comps = list(completer.get_completions(Document("/theme cat"), ev))
    assert [c.text for c in cat_comps] == ["catppuccin"]

    # `/think l` completes to `last`
    think_comps = list(completer.get_completions(Document("/think l"), ev))
    assert [c.text for c in think_comps] == ["last"]


def test_context_progress_bar_and_bottom_toolbar() -> None:
    assert format_context_bar(0, 16384, width=10) == "[░░░░░░░░░░]"
    assert format_context_bar(4915, 16384, width=10) == "[███░░░░░░░]"
    assert format_context_bar(16384, 16384, width=10) == "[██████████]"
    assert format_context_bar(8192, 16384, width=10, ascii_only=True) == "[#####.....]"

    cfg = SpithaConfig()
    cfg.server.model = "qwen3-coder-30b"
    agent = _FakeAgent()
    tui = SpithaTUI(
        agent=agent,
        config=cfg,
        console=Console(file=io.StringIO(), force_terminal=False, width=120),
        theme="tokyo-night",
    )

    # Every built-in theme compiles to a valid prompt_toolkit Style (including minimal ANSI names)
    for name in BUILTIN_THEMES:
        tui.theme = resolve_theme(name)
        pt_style = tui._build_pt_style()
        assert pt_style is not None

    tui.theme = resolve_theme("amber")
    # Before first turn
    frags_initial = tui._render_bottom_toolbar()
    text_initial = "".join(txt for _, txt in frags_initial)
    assert "spitha" in text_initial
    assert "qwen3-coder-30b" in text_initial
    assert "KV --" in text_initial
    assert "E1" in text_initial
    assert "amber" in text_initial

    # After a high-hit turn
    tui._last_timings = TurnTimings(
        ttft_ms=120.0,
        prompt_tokens=4000,
        cached_tokens=3800,
        gen_tps=54.3,
        cache_hit_ratio=0.95,
        context_used_tokens=4915,
        context_limit_tokens=16384,
        epoch=2,
    )
    frags_after = tui._render_bottom_toolbar()
    text_after = "".join(txt for _, txt in frags_after)
    styles_after = {cls: txt for cls, txt in frags_after}
    assert "54.3 tok/s" in text_after
    assert "KV 95.0%" in text_after
    assert styles_after.get("class:toolbar.kv.good") == "KV 95.0%"
    assert "[███░░░░░░░] 30% (4.9k/16k)" in text_after
    assert "E2" in text_after


@pytest.mark.asyncio
async def test_tui_live_markdown_and_thinking_spinner_tty() -> None:
    class _MarkdownAgent:
        def __init__(self) -> None:
            self.context = _FakeContext()

        async def run_turn(self, user_text: str) -> AsyncIterator[StreamEvent]:
            yield StreamEvent(kind="token", text="<think>Analyzing request carefully.</think>")
            yield StreamEvent(kind="token", text="# Result\n\n```python\nprint('spitha')\n```\n")
            timings = TurnTimings(
                ttft_ms=95.0,
                prompt_tokens=1000,
                cached_tokens=920,
                generated_tokens=20,
                gen_tps=61.5,
                cache_hit_ratio=0.92,
                context_used_tokens=1000,
                context_limit_tokens=16384,
                epoch=1,
            )
            yield StreamEvent(kind="timings", timings=timings)
            yield StreamEvent(kind="done", timings=timings)

    buf = io.StringIO()
    tty_console = Console(file=buf, force_terminal=True, width=100, color_system="truecolor")
    tui = SpithaTUI(
        agent=_MarkdownAgent(),
        config=SpithaConfig(),
        console=tty_console,
        theme="catppuccin",
    )
    tui.render_banner()
    timings = await tui.run_turn("show code")
    assert timings is not None
    assert tui.last_thinking == "Analyzing request carefully."

    rendered = buf.getvalue()
    assert "Spitha" in rendered
    assert "catppuccin" in rendered
    assert "Thought for" in rendered
    assert "Result" in rendered
    assert "print" in rendered
    assert "61.5 tok/s" in rendered


def test_cli_chat_theme_option_and_validation() -> None:
    res_help = runner.invoke(app, ["chat", "--help"])
    assert res_help.exit_code == 0
    assert "--theme" in _strip_ansi(res_help.output)

    res_bad = runner.invoke(app, ["chat", "--theme", "does-not-exist"])
    assert res_bad.exit_code == 1
    assert "Unknown theme" in _strip_ansi(res_bad.output)


# ---------------------------------------------------------------------------
# Banner wordmark, connection card, spark spinners & power-user commands
# ---------------------------------------------------------------------------


def test_banner_wordmark_wide_narrow_ascii_and_gradient() -> None:
    theme = resolve_theme("tokyo-night")

    # Wide terminal renders full 6-line geometric Unicode wordmark with RGB hex gradient
    wide = render_wordmark(theme, width=100, ascii_only=False)
    assert SPITHA_LOGO_LINES[0].strip() in wide.plain
    assert "Σπίθα" in wide.plain
    assert "local spark agent" in wide.plain
    assert any("#" in str(span.style) for span in wide.spans)

    # Narrow terminal (<60 cols) auto-shrinks cleanly without multi-line block art
    narrow = render_wordmark(theme, width=50, ascii_only=False)
    assert "S P I T H A" in narrow.plain
    assert "███████╗" not in narrow.plain

    # ASCII fallback avoids Unicode box-drawing and spark emojis
    ascii_wm = render_wordmark(theme, width=100, ascii_only=True)
    assert "* S P I T H A" in ascii_wm.plain
    assert "* Spitha - local spark agent" in ascii_wm.plain

    # Named ANSI color theme still renders cleanly without error
    ansi_theme = SpithaTheme(
        name="ansi-custom",
        accent="cyan",
        accent_dim="magenta",
        success="green",
        warning="yellow",
        error="red",
        muted="bright_black",
        border="bright_black",
        prompt="cyan",
        code_theme="default",
        toolbar_bg="#111111",
        toolbar_fg="#eeeeee",
        toolbar_accent="cyan",
    )
    rendered_ansi = render_wordmark(ansi_theme, width=90)
    assert SPITHA_LOGO_LINES[0].strip() in rendered_ansi.plain


def test_banner_connection_card_connected_starting_offline(tmp_path: Path) -> None:
    cfg = SpithaConfig(workspace=tmp_path)
    theme = resolve_theme("catppuccin")

    def _render_to_str(renderable: Any) -> str:
        buf = io.StringIO()
        Console(file=buf, force_terminal=False, width=100).print(renderable)
        return buf.getvalue()

    # Connected healthy Gaming PC
    connected_info = ServerInfo(
        base_url="http://127.0.0.1:8080",
        healthy=True,
        health_status="ok",
        is_llama_server=True,
        model_alias="qwen3.6-35b-a3b",
        build_info="b12937",
        n_ctx=32768,
        total_slots=1,
        latency_ms=64.0,
    )
    welcome_str = _render_to_str(
        render_welcome_banner(cfg, theme, server_info=connected_info, width=100)
    )
    assert "● Connected (64ms)" in welcome_str
    assert "qwen3.6-35b-a3b" in welcome_str
    assert "llama-server b12937" in welcome_str
    assert "32,768" in welcome_str
    assert "1 slot · optimal" in welcome_str

    # Starting / loading model
    loading_info = ServerInfo(
        base_url="http://127.0.0.1:8080",
        healthy=False,
        health_status="loading model",
    )
    loading_str = _render_to_str(render_connection_card(cfg, theme, server_info=loading_info))
    assert "◐ Starting / Sleeping" in loading_str

    # Unreachable / offline
    offline_info = ServerInfo(
        base_url="http://127.0.0.1:8080",
        healthy=False,
        health_status="error: connection refused",
    )
    offline_str = _render_to_str(render_connection_card(cfg, theme, server_info=offline_info))
    assert "○ Unreachable" in offline_str

    # Standby (not yet probed)
    standby_str = _render_to_str(render_connection_card(cfg, theme, server_info=None))
    assert "○ Standby" in standby_str


def test_spark_spinner_streaming_footer_and_tree_tool_badges() -> None:
    theme = resolve_theme("amber")
    spin = _SparkSpinner("Igniting", theme, count_fn=lambda: 142, ascii_only=False)
    spin_text = spin.__rich__().plain
    assert "Igniting…" in spin_text
    assert "(142 chars)" in spin_text

    spin_ascii = _SparkSpinner("Thinking", theme, ascii_only=True)
    assert "Thinking..." in spin_ascii.__rich__().plain

    footer = _StreamingFooter(
        theme,
        started_at=0.0,
        chunk_count_fn=lambda: 20,
        char_count_fn=lambda: 120,
        ascii_only=False,
    )
    footer_text = footer.__rich__().plain
    assert "streaming" in footer_text
    assert "tok/s" in footer_text

    tui = SpithaTUI(
        agent=_FakeAgent(),
        config=SpithaConfig(),
        console=Console(file=io.StringIO(), force_terminal=False, width=120),
        theme=theme,
    )
    ok_badge = tui._format_tool_badge(
        ToolCall(id="1", name="read_file", arguments={"path": "src/main.py"}),
        ToolResult(tool_call_id="1", name="read_file", content="ok", spilled_id="sp1", original_chars=5000),
        42.0,
        is_last=False,
    )
    assert "├─ ✓ read_file(path='src/main.py')  42ms" in ok_badge.plain
    assert "spilled=sp1" in ok_badge.plain

    err_badge = tui._format_tool_badge(
        ToolCall(id="2", name="run_shell", arguments={"command": "false"}),
        ToolResult(tool_call_id="2", name="run_shell", content="exit code 1", is_error=True),
        12.0,
        is_last=True,
    )
    assert "└─ ✗ run_shell" in err_badge.plain
    assert "exit code 1" in err_badge.plain


@pytest.mark.asyncio
async def test_tui_power_user_commands_copy_export_doctor_and_interrupt(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # Completer includes /copy, /export, /doctor
    completer = SpithaSlashCompleter()
    ev = CompleteEvent()
    all_cmds = {c.text: c.display_meta_text for c in completer.get_completions(Document("/"), ev)}
    for cmd in ("/copy", "/export", "/doctor"):
        assert cmd in all_cmds
        assert all_cmds[cmd]

    class _ContextWithHistory(_FakeContext):
        def __init__(self) -> None:
            super().__init__()
            self.config = SpithaConfig().context
            self.messages = [
                Message(role="user", content="Explain KV caching."),
                Message(role="assistant", content="KV caching reuses prior token keys/values."),
            ]

    class _InterruptibleAgent(_FakeAgent):
        def __init__(self) -> None:
            super().__init__()
            self.context = _ContextWithHistory()

        async def run_turn(self, user_text: str) -> AsyncIterator[StreamEvent]:
            if user_text == "interrupt-me":
                yield StreamEvent(kind="token", text="Partial reply ")
                raise KeyboardInterrupt
            async for ev in super().run_turn(user_text):
                yield ev

    buf = io.StringIO()
    test_console = Console(file=buf, force_terminal=False, width=120)
    cfg = SpithaConfig(workspace=tmp_path)
    agent = _InterruptibleAgent()
    tui = SpithaTUI(agent=agent, config=cfg, console=test_console, theme="tokyo-night")

    # Run a normal turn so _last_response is populated
    tui.render_user_message("Explain KV caching.")
    await tui.run_turn("Explain KV caching.")
    assert tui._last_response == "Answer to: Explain KV caching."

    # /copy with mocked clipboard command
    copied_payloads: list[bytes] = []
    monkeypatch.setattr("spitha.cli.tui.shutil.which", lambda name: f"/usr/bin/{name}" if name in ("wl-copy", "clip", "pbcopy") else None)

    def _fake_subproc_run(cmd: list[str], **kwargs: Any) -> Any:
        copied_payloads.append(kwargs["input"])
        return None

    monkeypatch.setattr("spitha.cli.tui.subprocess.run", _fake_subproc_run)
    assert not await tui.handle_slash_command("/copy")
    assert copied_payloads == [b"Answer to: Explain KV caching."]
    assert "Copied" in buf.getvalue()

    # copy_to_clipboard gracefully reports missing binaries
    monkeypatch.setattr("spitha.cli.tui.shutil.which", lambda _name: None)
    ok, msg = copy_to_clipboard("hello")
    assert ok is False
    assert "No clipboard utility found" in msg

    # /export writes valid Markdown transcript + telemetry
    export_path = tmp_path / "transcript.md"
    assert not await tui.handle_slash_command(f"/export {export_path}")
    assert export_path.is_file()
    md = export_path.read_text(encoding="utf-8")
    assert "# Spitha Chat Transcript" in md
    assert "Explain KV caching." in md
    assert "KV caching reuses prior token keys/values." in md
    assert "Session Telemetry" in md

    # /export with default filename writes into workspace
    assert not await tui.handle_slash_command("/export")
    exported_defaults = list(tmp_path.glob("spitha-chat-*.md"))
    assert len(exported_defaults) == 1

    # /doctor probes live server & updates n_ctx
    async def _fake_inspect(base_url: str, **kwargs: Any) -> ServerInfo:
        return ServerInfo(
            base_url=base_url,
            healthy=True,
            health_status="ok",
            is_llama_server=True,
            model_alias="qwen3-coder-30b-a3b",
            model_path="D:\\Models\\qwen3-coder.gguf",
            build_info="b12999",
            n_ctx=32768,
            total_slots=1,
            latency_ms=18.5,
        )

    monkeypatch.setattr("spitha.cli.tui.inspect_server", _fake_inspect)
    assert not await tui.handle_slash_command("/doctor")
    assert cfg.context.n_ctx == 32768
    assert agent.context.config.n_ctx == 32768
    assert "Spitha Doctor" in buf.getvalue()
    assert "b12999" in buf.getvalue()

    # KeyboardInterrupt during turn prints [interrupted] cleanly without raising
    await tui.run_turn("interrupt-me")
    assert "[interrupted]" in buf.getvalue()
    assert tui._last_response == "Partial reply "


# ---------------------------------------------------------------------------
# Onboarding wizard (`spitha init`), local probe & custom `[agent]` identity
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_probe_local_servers_concurrent_mock() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        port = request.url.port
        if port == 8080 and request.url.path == "/props":
            return httpx.Response(
                200,
                json={
                    "model_alias": "qwen3-coder-30b-a3b",
                    "total_slots": 1,
                    "build_info": "b12937",
                    "default_generation_settings": {"n_ctx": 32768},
                },
            )
        if port == 1234 and request.url.path == "/v1/models":
            return httpx.Response(
                200,
                json={"data": [{"id": "lmstudio-qwen3-14b"}]},
            )
        raise httpx.ConnectError("connection refused")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        found = await probe_local_servers(timeout_s=0.5, client=client)

    assert len(found) == 2
    by_url = {s.base_url: s for s in found}
    assert by_url["http://127.0.0.1:8080"].backend == "llama-server"
    assert by_url["http://127.0.0.1:8080"].model == "qwen3-coder-30b-a3b"
    assert by_url["http://127.0.0.1:8080"].n_ctx == 32768
    assert by_url["http://127.0.0.1:1234"].label == "LM Studio"
    assert by_url["http://127.0.0.1:1234"].model == "lmstudio-qwen3-14b"


def test_cli_init_non_interactive_yes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    async def _fake_probe(timeout_s: float = 1.0, client: Any = None) -> list[DetectedServer]:
        return []

    async def _fake_custom(url: str, **kwargs: Any) -> DetectedServer | None:
        return DetectedServer(
            base_url=url,
            label="llama-server",
            backend="llama-server",
            model="qwen3.6-35b-a3b",
            n_ctx=32768,
            latency_ms=15.0,
        )

    monkeypatch.setattr("spitha.cli.init_wizard.probe_local_servers", _fake_probe)
    monkeypatch.setattr("spitha.cli.init_wizard._inspect_custom_url", _fake_custom)

    out_cfg = tmp_path / "custom-spitha.toml"
    res = runner.invoke(
        app,
        [
            "init",
            "--yes",
            "--url",
            "http://100.64.0.10:8081",
            "--name",
            "Atlas",
            "--user-name",
            "Alex",
            "--theme",
            "catppuccin",
            "--output",
            str(out_cfg),
        ],
    )
    assert res.exit_code == 0
    assert out_cfg.is_file()
    loaded = load_config(out_cfg)
    assert loaded.server.base_url == "http://100.64.0.10:8081"
    assert loaded.server.model == "qwen3.6-35b-a3b"
    assert loaded.context.n_ctx == 32768
    assert loaded.agent.name == "Atlas"
    assert loaded.agent.user_name == "Alex"
    assert loaded.theme == "catppuccin"


def test_init_wizard_interactive_detected_and_no_server_hardware_plan(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # 1. Interactive: pick detected local server + custom agent identity + amber theme
    async def _fake_detected(timeout_s: float = 1.0, client: Any = None) -> list[DetectedServer]:
        return [
            DetectedServer(
                base_url="http://127.0.0.1:8080",
                label="llama-server",
                backend="llama-server",
                model="qwen3-30b-a3b",
                n_ctx=16384,
                latency_ms=4.0,
            )
        ]

    monkeypatch.setattr("spitha.cli.init_wizard.probe_local_servers", _fake_detected)
    buf1 = io.StringIO()
    answers1 = iter(["1", "Atlas", "Alex", "1", "amber"])
    cfg1_path = tmp_path / "wiz1.toml"
    cfg1 = run_init_wizard(
        Console(file=buf1, force_terminal=False, width=100),
        output_path=cfg1_path,
        workspace=tmp_path,
        input_fn=lambda _p="": next(answers1),
    )
    assert cfg1.server.base_url == "http://127.0.0.1:8080"
    assert cfg1.server.model == "qwen3-30b-a3b"
    assert cfg1.agent.name == "Atlas"
    assert cfg1.agent.user_name == "Alex"
    assert "Concise" in cfg1.agent.style
    assert cfg1.theme == "amber"
    assert cfg1_path.is_file()
    assert "~40 tokens, frozen in KV cache" in buf1.getvalue()

    # 2. Interactive: "No server running yet" path -> prints tuned llama-server launch command
    async def _fake_none(timeout_s: float = 1.0, client: Any = None) -> list[DetectedServer]:
        return []

    monkeypatch.setattr("spitha.cli.init_wizard.probe_local_servers", _fake_none)
    monkeypatch.setattr(
        "spitha.cli.init_wizard.scan_hardware",
        lambda: DetectedHardware(
            os_name="Linux",
            cpu_name="AMD Ryzen 7",
            cpu_cores=16,
            recommended_threads=8,
            ram_total_gb=64.0,
            ram_available_gb=48.0,
            gpu_name="NVIDIA GeForce RTX 4070",
            vram_gb=12.0,
            gpu_vendor="nvidia",
        ),
    )
    buf2 = io.StringIO()
    # Options when 0 detected: 1=remote URL, 2=No server running yet
    answers2 = iter(["2", "12", "64", "", "", "", "auto"])
    cfg2_path = tmp_path / "wiz2.toml"
    cfg2 = run_init_wizard(
        Console(file=buf2, force_terminal=False, width=100),
        output_path=cfg2_path,
        workspace=tmp_path,
        input_fn=lambda _p="": next(answers2),
    )
    out2 = buf2.getvalue()
    assert "Tuned llama-server Launch Command" in out2
    assert "llama-server" in out2
    assert cfg2.agent.name == "Spitha"
    assert cfg2_path.is_file()


def test_custom_agent_identity_in_banner_tui_and_runtime(tmp_path: Path) -> None:
    from spitha.cli.app import _build_runtime

    cfg = SpithaConfig(
        workspace=tmp_path,
        data_dir=tmp_path / "data",
        agent=AgentIdentityConfig(
            name="Atlas",
            user_name="Alex",
            role="Systems architect",
            style="Direct and concise",
        ),
    )
    cfg.memory.enabled = False

    # Banner connection card displays custom agent/user identity
    buf_card = io.StringIO()
    Console(file=buf_card, force_terminal=False, width=100).print(
        render_connection_card(cfg, resolve_theme("tokyo-night"))
    )
    card_out = buf_card.getvalue()
    assert "agent: Atlas" in card_out
    assert "user: Alex" in card_out

    # TUI rails and toolbar reflect custom agent & user names
    buf_tui = io.StringIO()
    tui = SpithaTUI(
        agent=_FakeAgent(),
        config=cfg,
        console=Console(file=buf_tui, force_terminal=False, width=100),
        theme="tokyo-night",
    )
    tui.render_user_message("Status report")
    tui.render_assistant_header()
    tui_out = buf_tui.getvalue()
    assert "┃ Alex" in tui_out
    assert "┃ ⚡ Atlas" in tui_out
    toolbar_text = "".join(txt for _, txt in tui._render_bottom_toolbar())
    assert "Atlas" in toolbar_text

    # _build_runtime injects build_system_prompt(cfg.agent) into ContextManager
    agent, client, mem, mcp, _ = _build_runtime(cfg)
    assert "Atlas" in agent.context.system_prompt
    assert "Alex" in agent.context.system_prompt
    assert mem is None and mcp is None
    import asyncio

    asyncio.run(client.close())


def test_cli_chat_first_run_auto_prompt_triggers_wizard(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    wizard_called: list[bool] = []
    tui_ran: list[bool] = []

    monkeypatch.delenv("SPITHA_URL", raising=False)
    monkeypatch.setattr("spitha.cli.app.config_exists", lambda _ws=None: False)
    monkeypatch.setattr("spitha.cli.app._is_interactive_tty", lambda: True)
    monkeypatch.setattr("spitha.cli.app.typer.confirm", lambda *a, **kw: True)

    def _fake_wizard(cons: Any, **kwargs: Any) -> SpithaConfig:
        wizard_called.append(True)
        return SpithaConfig(workspace=tmp_path)

    async def _fake_tui_run(self: Any) -> None:
        tui_ran.append(True)

    monkeypatch.setattr("spitha.cli.app.run_init_wizard", _fake_wizard)
    monkeypatch.setattr("spitha.cli.tui.SpithaTUI.run", _fake_tui_run)

    res = runner.invoke(app, ["chat", "--workspace", str(tmp_path), "--no-memory"])
    assert res.exit_code == 0
    assert wizard_called == [True]
    assert tui_ran == [True]


# ---------------------------------------------------------------------------
# Hardware scan (`spitha scan`), self-updater (`spitha update`) & auto-detect
# ---------------------------------------------------------------------------


def test_cli_scan_mocked_and_json(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_hw = DetectedHardware(
        os_name="Linux 6.12",
        cpu_name="AMD Ryzen 9 7900X",
        cpu_cores=24,
        recommended_threads=12,
        ram_total_gb=64.0,
        ram_available_gb=50.0,
        gpu_name="NVIDIA GeForce RTX 4080",
        vram_gb=16.0,
        gpu_vendor="nvidia",
    )
    monkeypatch.setattr("spitha.cli.app.scan_hardware", lambda: fake_hw)

    res = runner.invoke(app, ["scan"])
    assert res.exit_code == 0
    out = _strip_ansi(res.output)
    assert "Hardware Summary" in out
    assert "NVIDIA GeForce RTX 4080" in out
    assert "16.0 GB VRAM" in out
    assert "Models Your PC Can Run" in out
    assert "qwen3.6-35b-a3b" in out
    assert "spitha discover --new --moe" in out

    res_json = runner.invoke(app, ["scan", "--json"])
    assert res_json.exit_code == 0
    parsed = json.loads(res_json.output)
    assert parsed["hardware"]["gpu_name"] == "NVIDIA GeForce RTX 4080"
    assert parsed["hardware"]["vram_gb"] == pytest.approx(16.0)
    assert len(parsed["recommendations"]) >= 8
    assert any(r["key"] == "qwen3.6-35b-a3b" for r in parsed["recommendations"])


def test_cli_update_check_and_run_mocked(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    cfg_path = tmp_path / "config.toml"
    db_path = tmp_path / "memory.db"
    fake_install = InstallInfo(
        mode="uv_tool",
        repo_root=None,
        current_version="0.1.0",
        current_commit="1111111111aaaa",
        config_path=cfg_path,
        memory_db_path=db_path,
    )
    monkeypatch.setattr("spitha.cli.app.detect_install_mode", lambda: fake_install)

    async def _fake_check(install: InstallInfo, **kwargs: Any) -> UpdateCheckResult:
        return UpdateCheckResult(
            install=install,
            remote_commit="2222222222bbbb",
            remote_message="Add spitha scan and update",
            remote_date="2026-12-24T01:00:00Z",
            update_available=True,
        )

    monkeypatch.setattr("spitha.cli.app.check_for_update", _fake_check)

    # --check mode reports update available without running updater
    called_run: list[bool] = []
    monkeypatch.setattr(
        "spitha.cli.app.run_update",
        lambda install, force=False: (
            called_run.append(True)
            or UpdateResult(
                success=True,
                updated=True,
                message="Updated Spitha via uv tool.",
                previous_commit="1111111111",
                new_commit="2222222222",
                command_run=["uv", "tool", "install", "--force", "--upgrade"],
                preserved_paths=[cfg_path, db_path],
            )
        ),
    )

    res_check = runner.invoke(app, ["update", "--check"])
    assert res_check.exit_code == 0
    check_out = _strip_ansi(res_check.output)
    assert "uv_tool" in check_out
    assert "Update available" in check_out
    assert "untouched" in check_out
    assert called_run == []

    # Full update runs updater and confirms config & memory DB untouched
    res_up = runner.invoke(app, ["update"])
    assert res_up.exit_code == 0
    up_out = _strip_ansi(res_up.output)
    assert "Update Complete" in up_out
    assert "were not modified" in up_out
    assert called_run == [True]

    # Failed update exits non-zero
    monkeypatch.setattr(
        "spitha.cli.app.run_update",
        lambda install, force=False: UpdateResult(
            success=False,
            updated=False,
            message="Working tree has uncommitted changes.",
            previous_commit="1111111111",
            new_commit="1111111111",
            command_run=[],
            preserved_paths=[cfg_path, db_path],
        ),
    )
    res_fail = runner.invoke(app, ["update"])
    assert res_fail.exit_code == 1
    assert "uncommitted changes" in _strip_ansi(res_fail.output)


def test_cli_launch_auto_detected_hardware_vs_explicit(monkeypatch: pytest.MonkeyPatch) -> None:
    scan_calls: list[bool] = []

    def _cpu_only_scan() -> DetectedHardware:
        scan_calls.append(True)
        return DetectedHardware(
            os_name="Linux",
            cpu_name="Intel Core i7",
            cpu_cores=8,
            recommended_threads=4,
            ram_total_gb=32.0,
            ram_available_gb=24.0,
            gpu_name="CPU only (no discrete GPU detected)",
            vram_gb=0.0,
            gpu_vendor="cpu",
        )

    monkeypatch.setattr("spitha.cli.app.scan_hardware", _cpu_only_scan)

    # Omitting --vram/--ram/--threads auto-detects CPU-only hardware -> -ngl 0
    res_auto = runner.invoke(app, ["launch", "gemma-4-e4b"])
    assert res_auto.exit_code == 0
    auto_out = _strip_ansi(res_auto.output)
    assert "-ngl 0" in auto_out
    assert "CPU-only" in auto_out
    assert len(scan_calls) == 1

    # Passing explicit --vram/--ram/--threads skips scan_hardware()
    res_explicit = runner.invoke(
        app,
        ["launch", "qwen3-coder-30b-a3b", "--vram", "16", "--ram", "64", "--threads", "8"],
    )
    assert res_explicit.exit_code == 0
    exp_out = _strip_ansi(res_explicit.output)
    assert "16.0GB VRAM" in exp_out
    assert "--n-cpu-moe" in exp_out
    assert len(scan_calls) == 1


# ---------------------------------------------------------------------------
# PR #3: Compact write/edit badges, shell exit=N errors, step-limit & --max-steps
# ---------------------------------------------------------------------------


def test_compact_write_and_edit_file_tool_badges() -> None:
    tui = SpithaTUI(
        agent=_FakeAgent(),
        config=SpithaConfig(),
        console=Console(file=io.StringIO(), force_terminal=False, width=120),
        theme="tokyo-night",
    )

    source = '"""Main Pygame entry."""\nimport pygame\n\ndef main():\n    pass\n'
    write_badge = tui._format_tool_badge(
        ToolCall(id="w1", name="write_file", arguments={"path": "main.py", "content": source}),
        ToolResult(tool_call_id="w1", name="write_file", content="Wrote 66 bytes"),
        18.0,
    )
    assert "write_file(path='main.py', 5 lines," in write_badge.plain
    assert "B)" in write_badge.plain
    assert "import pygame" not in write_badge.plain
    assert "content=" not in write_badge.plain

    # Larger write_file shows KB
    big_source = "x = 1\n" * 400
    big_badge = tui._format_tool_badge(
        ToolCall(id="w2", name="write_file", arguments={"path": "level.py", "content": big_source}),
        ToolResult(tool_call_id="w2", name="write_file", content="ok"),
        25.0,
    )
    assert "write_file(path='level.py', 400 lines, 2.3 KB)" in big_badge.plain

    # edit_file shows -old/+new lines instead of raw old_text/new_text
    edit_badge = tui._format_tool_badge(
        ToolCall(
            id="e1",
            name="edit_file",
            arguments={
                "path": "sprites.py",
                "old_text": "a = 1\nb = 2\nc = 3",
                "new_text": "a = 10\nb = 20\nc = 30\nd = 40\ne = 50",
            },
        ),
        ToolResult(tool_call_id="e1", name="edit_file", content="Edited sprites.py"),
        11.0,
    )
    assert "edit_file(path='sprites.py', -3/+5 lines)" in edit_badge.plain
    assert "old_text" not in edit_badge.plain
    assert "new_text" not in edit_badge.plain


def test_shell_error_badge_extracts_exit_code() -> None:
    tui = SpithaTUI(
        agent=_FakeAgent(),
        config=SpithaConfig(),
        console=Console(file=io.StringIO(), force_terminal=False, width=120),
        theme="tokyo-night",
    )

    fail_badge = tui._format_tool_badge(
        ToolCall(id="s1", name="run_shell", arguments={"command": "python -m pygame"}),
        ToolResult(
            tool_call_id="s1",
            name="run_shell",
            content="[exit_code: 1]\nModuleNotFoundError: No module named 'pygame'",
            is_error=True,
        ),
        55.0,
    )
    plain = fail_badge.plain
    assert "✗ run_shell(command='python -m pygame')  exit=1  55ms" in plain
    assert "ModuleNotFoundError: No module named 'pygame'" in plain
    assert "[exit_code: 1]" not in plain


@pytest.mark.asyncio
async def test_tui_step_limit_hint_and_no_duplicate_assistant_headers() -> None:
    class _MultiToolStepLimitAgent:
        def __init__(self) -> None:
            self.context = _FakeContext()

        async def run_turn(self, user_text: str) -> AsyncIterator[StreamEvent]:
            yield StreamEvent(kind="token", text="Starting work.")
            for idx in range(2):
                call = ToolCall(
                    id=f"c{idx}",
                    name="write_file",
                    arguments={"path": f"file{idx}.py", "content": "pass\n"},
                )
                yield StreamEvent(kind="tool_start", tool_call=call)
                yield StreamEvent(
                    kind="tool_end",
                    tool_call=call,
                    tool_result=ToolResult(
                        tool_call_id=f"c{idx}",
                        name="write_file",
                        content="ok",
                    ),
                )
            yield StreamEvent(kind="token", text="Completed files 0 and 1; tests remain.")
            timings = TurnTimings(
                ttft_ms=110.0,
                prompt_tokens=3000,
                cached_tokens=2900,
                generated_tokens=12,
                gen_tps=50.0,
                cache_hit_ratio=2900 / 3000,
                context_used_tokens=3000,
                context_limit_tokens=16384,
                epoch=1,
            )
            yield StreamEvent(kind="timings", timings=timings)
            yield StreamEvent(
                kind="done",
                text="Completed files 0 and 1; tests remain.",
                timings=timings,
                metadata={"step_limit_reached": True, "max_steps": 30},
            )

    buf = io.StringIO()
    tui = SpithaTUI(
        agent=_MultiToolStepLimitAgent(),
        config=SpithaConfig(),
        console=Console(file=buf, force_terminal=False, width=120),
        theme="tokyo-night",
    )
    await tui.run_turn("build game")
    out = buf.getvalue()
    assert out.count("┃ ⚡ Spitha") == 1
    assert "ℹ Reached step limit (30) — type 'continue' to keep going." in out
    assert "write_file(path='file0.py', 1 lines, 5 B)" in out


def test_cli_max_steps_option_and_runtime_wiring(tmp_path: Path) -> None:
    from spitha.cli.app import _build_runtime

    chat_help = runner.invoke(app, ["chat", "--help"])
    assert chat_help.exit_code == 0
    assert "--max-steps" in _strip_ansi(chat_help.output)

    ask_help = runner.invoke(app, ["ask", "--help"])
    assert ask_help.exit_code == 0
    assert "--max-steps" in _strip_ansi(ask_help.output)

    cfg = SpithaConfig(workspace=tmp_path, data_dir=tmp_path / "data", max_steps=45)
    cfg.memory.enabled = False
    agent, client, _, _, _ = _build_runtime(cfg)
    assert agent.max_steps == 45
    import asyncio

    asyncio.run(client.close())






