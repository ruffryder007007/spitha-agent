"""Comprehensive tests for spitha.tuner (hardware planner, GGUF inspector, launcher, benchmark)."""

from __future__ import annotations

import ctypes
import json
import struct
from pathlib import Path
from typing import Any

import httpx
import pytest

from spitha.tuner import (
    MODEL_PROFILES,
    OVERRIDE_ALL_EXPERTS_EXPR,
    RTX_4070_SUPER_64GB,
    BenchmarkResult,
    DetectedHardware,
    GGUFError,
    ServerInfo,
    TurnBenchResult,
    benchmark_server,
    build_llama_server_argv,
    compute_recommended_threads,
    custom_hardware,
    estimate_kv_cache_gb,
    get_profile,
    inspect_gguf,
    inspect_hf_repo,
    is_hf_target,
    list_profiles,
    parse_gguf_bytes,
    parse_hf_quants,
    parse_hf_target,
    plan_launch,
    recommend_models,
    render_bash_command,
    render_bash_script,
    render_powershell_command,
    render_powershell_script,
    scan_hardware,
    search_hf_gguf,
    select_best_quant,
    suggest_tuning,
    write_launch_script,
)
from spitha.tuner import scan as scan_mod

# ---------------------------------------------------------------------------
# Helpers for building synthetic GGUF v2/v3 binaries in tests
# ---------------------------------------------------------------------------


def _pack_gguf_str(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _pack_kv_uint32(key: str, val: int) -> bytes:
    return _pack_gguf_str(key) + struct.pack("<II", 4, val)


def _pack_kv_float32(key: str, val: float) -> bytes:
    return _pack_gguf_str(key) + struct.pack("<If", 6, val)


def _pack_kv_bool(key: str, val: bool) -> bytes:
    return _pack_gguf_str(key) + struct.pack("<IB", 7, 1 if val else 0)


def _pack_kv_str(key: str, val: str) -> bytes:
    return _pack_gguf_str(key) + struct.pack("<I", 8) + _pack_gguf_str(val)


def _pack_kv_str_array(key: str, items: list[str]) -> bytes:
    header = _pack_gguf_str(key) + struct.pack("<IIQ", 9, 8, len(items))
    return header + b"".join(_pack_gguf_str(s) for s in items)


def _pack_kv_f32_array(key: str, items: list[float]) -> bytes:
    header = _pack_gguf_str(key) + struct.pack("<IIQ", 9, 6, len(items))
    return header + b"".join(struct.pack("<f", x) for x in items)


def _pack_kv_u32_array(key: str, items: list[int]) -> bytes:
    header = _pack_gguf_str(key) + struct.pack("<IIQ", 9, 4, len(items))
    return header + b"".join(struct.pack("<I", x) for x in items)


def _build_synthetic_gguf(
    *,
    version: int = 3,
    tensor_count: int = 512,
    kvs: list[bytes],
    pad_bytes: int = 0,
) -> bytes:
    header = b"GGUF" + struct.pack("<IQQ", version, tensor_count, len(kvs))
    return header + b"".join(kvs) + (b"\x00" * pad_bytes)


# ---------------------------------------------------------------------------
# Hardware & VRAM budget planner tests
# ---------------------------------------------------------------------------


def test_rtx_4070_super_default_profile_and_catalog() -> None:
    assert RTX_4070_SUPER_64GB.vram_gb == 12.0
    assert RTX_4070_SUPER_64GB.ram_gb == 64.0
    assert RTX_4070_SUPER_64GB.cpu_threads == 8
    assert "4070 SUPER" in RTX_4070_SUPER_64GB.gpu_name

    keys = {p.key for p in list_profiles()}
    assert {
        "qwen3.6-35b-a3b",
        "qwen3-30b-a3b",
        "qwen3-coder-30b-a3b",
        "gpt-oss-20b",
        "nemotron-30b-a3b",
        "qwen3-14b",
        "qwen3.5-9b",
        "qwen3-8b",
        "glm-4-9b",
        "gemma-4-e4b",
    }.issubset(keys)
    assert get_profile("QWEN3-CODER-30B-A3B") == MODEL_PROFILES["qwen3-coder-30b-a3b"]

    with pytest.raises(ValueError, match="Unknown model profile"):
        get_profile("nonexistent-model-xyz")


def test_kv_cache_quant_scaling() -> None:
    kv_f16 = estimate_kv_cache_gb(48, 4, 128, 16384, kv_quant="f16")
    kv_q8 = estimate_kv_cache_gb(48, 4, 128, 16384, kv_quant="q8_0")
    kv_q4 = estimate_kv_cache_gb(48, 4, 128, 16384, kv_quant="q4_0")

    # 2 * 48 * 4 * 128 * 16384 * 2 bytes / 1024^3 = 1.50 GiB exact for f16
    assert kv_f16 == pytest.approx(1.5, rel=1e-4)
    # q8_0 is 34/32 bytes/elem (~0.7969 GiB), q4_0 is 18/32 (~0.4219 GiB)
    assert kv_q8 == pytest.approx(1.5 * (34.0 / 64.0), rel=1e-4)
    assert kv_q4 == pytest.approx(1.5 * (18.0 / 64.0), rel=1e-4)
    assert kv_q4 < kv_q8 < kv_f16

    with pytest.raises(ValueError, match="Unsupported kv_quant"):
        estimate_kv_cache_gb(48, 4, 128, 16384, kv_quant="int2")


def test_plan_launch_qwen3_30b_moe_on_rtx_4070_super() -> None:
    plan = plan_launch(
        "qwen3-coder-30b-a3b",
        hardware=RTX_4070_SUPER_64GB,
        n_ctx=16384,
        kv_quant="q8_0",
        host="0.0.0.0",
        port=8080,
    )

    assert plan.is_moe is True
    assert plan.n_gpu_layers == 99
    assert plan.flash_attn is True
    assert plan.n_parallel == 1
    assert plan.cache_reuse == 256
    assert plan.jinja is True
    assert plan.batch_size == 2048
    assert plan.ubatch_size == 512
    assert plan.metrics is True
    assert plan.slots is True

    # On 12GB VRAM, ~21 of 48 routed MoE expert layers fit in VRAM, ~27 spill to 64GB DDR5.
    assert plan.use_override_tensor is False
    assert 15 <= plan.gpu_moe_layers <= 28
    assert plan.n_cpu_moe == 48 - plan.gpu_moe_layers
    assert plan.n_cpu_moe > 0
    assert plan.fits_vram is True
    assert plan.fits_ram is True
    assert 9.5 <= plan.estimated_vram_gb <= 11.4
    assert plan.vram_headroom_gb >= 0.6
    assert plan.estimated_kv_cache_gb == pytest.approx(0.80, abs=0.05)
    assert plan.estimated_ram_gb < 15.0
    assert "4070 SUPER" in plan.explanation
    assert "--n-cpu-moe" in plan.explanation
    assert OVERRIDE_ALL_EXPERTS_EXPR in plan.explanation


def test_plan_launch_gpt_oss_20b_and_nemotron_30b_on_4070_super() -> None:
    gpt_plan = plan_launch("gpt-oss-20b", hardware=RTX_4070_SUPER_64GB, n_ctx=16384)
    assert gpt_plan.is_moe is True
    assert gpt_plan.fits_vram is True
    assert gpt_plan.fits_ram is True
    # 20B MoE needs far fewer offloaded layers than 30B MoE
    assert 1 <= gpt_plan.n_cpu_moe < 12

    nem_plan = plan_launch("nemotron-30b-a3b", hardware=RTX_4070_SUPER_64GB, n_ctx=32768)
    assert nem_plan.is_moe is True
    assert nem_plan.fits_vram is True
    assert nem_plan.total_moe_layers == 23
    assert nem_plan.gpu_moe_layers + nem_plan.n_cpu_moe == 23


def test_plan_launch_dense_8b_14b_100_percent_vram() -> None:
    plan_8b = plan_launch("qwen3-8b", hardware=RTX_4070_SUPER_64GB, n_ctx=16384, kv_quant="q8_0")
    assert plan_8b.is_moe is False
    assert plan_8b.n_gpu_layers == 99
    assert plan_8b.n_cpu_moe == 0
    assert plan_8b.use_override_tensor is False
    assert plan_8b.fits_vram is True
    assert plan_8b.vram_headroom_gb >= 4.0

    plan_14b = plan_launch("qwen3-14b", hardware=RTX_4070_SUPER_64GB, n_ctx=16384, kv_quant="q8_0")
    assert plan_14b.is_moe is False
    assert plan_14b.n_gpu_layers == 99
    assert plan_14b.n_cpu_moe == 0
    assert plan_14b.fits_vram is True
    assert plan_14b.estimated_vram_gb <= 11.4


def test_plan_launch_override_tensor_when_vram_tight_or_requested() -> None:
    # Explicit override for 32k context
    plan_explicit = plan_launch(
        "qwen3-30b-a3b",
        hardware=RTX_4070_SUPER_64GB,
        n_ctx=32768,
        override_all_experts=True,
    )
    assert plan_explicit.use_override_tensor is True
    assert plan_explicit.override_tensor_expr == OVERRIDE_ALL_EXPERTS_EXPR
    assert plan_explicit.gpu_moe_layers == 0
    assert plan_explicit.n_cpu_moe == 48
    assert plan_explicit.estimated_vram_gb < 6.0

    # Automatic fallback to -ot on tight 6GB VRAM with 32k context
    small_gpu = custom_hardware(vram_gb=6.0, ram_gb=64.0, cpu_threads=8, gpu_name="RTX 3060 6GB")
    plan_tight = plan_launch("qwen3-30b-a3b", hardware=small_gpu, n_ctx=32768, kv_quant="f16")
    assert plan_tight.use_override_tensor is True
    assert plan_tight.override_tensor_expr == OVERRIDE_ALL_EXPERTS_EXPR
    assert any(OVERRIDE_ALL_EXPERTS_EXPR in w for w in plan_tight.warnings)


def test_custom_hardware_validation() -> None:
    hw = custom_hardware(vram_gb=24.0, ram_gb=64.0, cpu_threads=12, gpu_name="RTX 4090")
    plan = plan_launch("qwen3-30b-a3b", hardware=hw, n_ctx=16384)
    # 24GB VRAM fits the entire 18.5GB 30B MoE model + KV cache with 0 CPU MoE layers!
    assert plan.n_cpu_moe == 0
    assert plan.gpu_moe_layers == 48
    assert plan.fits_vram is True

    # vram_gb=0 is valid for CPU-only machines; negative VRAM is rejected
    cpu_hw = custom_hardware(vram_gb=0, ram_gb=32, cpu_threads=8)
    assert cpu_hw.vram_gb == 0.0
    assert "CPU" in cpu_hw.gpu_name

    with pytest.raises(ValueError, match="vram_gb"):
        custom_hardware(vram_gb=-1, ram_gb=32)


# ---------------------------------------------------------------------------
# Pure-Python GGUF v2/v3 binary header parser tests
# ---------------------------------------------------------------------------


def test_inspect_gguf_v3_moe_and_plan_launch(tmp_path: Path) -> None:
    kvs = [
        _pack_kv_str("general.architecture", "qwen3moe"),
        _pack_kv_str("general.name", "Qwen3-30B-A3B-Test"),
        _pack_kv_uint32("general.file_type", 15),  # Q4_K_M
        _pack_kv_uint32("general.quantization_version", 2),
        _pack_kv_uint32("qwen3moe.block_count", 48),
        _pack_kv_uint32("qwen3moe.context_length", 40960),
        _pack_kv_uint32("qwen3moe.embedding_length", 2048),
        _pack_kv_uint32("qwen3moe.attention.head_count", 32),
        _pack_kv_uint32("qwen3moe.attention.head_count_kv", 4),
        _pack_kv_uint32("qwen3moe.attention.key_length", 128),
        _pack_kv_uint32("qwen3moe.attention.value_length", 128),
        _pack_kv_uint32("qwen3moe.expert_count", 128),
        _pack_kv_uint32("qwen3moe.expert_used_count", 8),
        _pack_kv_float32("qwen3moe.rope.freq_base", 1_000_000.0),
        _pack_kv_bool("tokenizer.ggml.add_bos_token", False),
        # Large tokenizer arrays should be skipped cleanly without blowing up memory
        _pack_kv_str_array("tokenizer.ggml.tokens", [f"tok_{i}" for i in range(256)]),
        _pack_kv_f32_array("tokenizer.ggml.scores", [0.1] * 256),
    ]
    gguf_bytes = _build_synthetic_gguf(version=3, tensor_count=579, kvs=kvs, pad_bytes=4096)
    gguf_file = tmp_path / "Qwen3-30B-A3B-Q4_K_M.gguf"
    gguf_file.write_bytes(gguf_bytes)

    info = inspect_gguf(gguf_file)
    assert info.version == 3
    assert info.tensor_count == 579
    assert info.kv_count == len(kvs)
    assert info.architecture == "qwen3moe"
    assert info.name == "Qwen3-30B-A3B-Test"
    assert info.block_count == 48
    assert info.context_length == 40960
    assert info.embedding_length == 2048
    assert info.head_count == 32
    assert info.head_count_kv == 4
    assert info.key_length == 128
    assert info.expert_count == 128
    assert info.expert_used_count == 8
    assert info.is_moe is True
    assert info.quant_label == "Q4_K_M"
    assert info.file_size_bytes == len(gguf_bytes)
    assert "tokenizer.ggml.tokens" not in info.metadata

    # Feed both Path and GGUFInfo directly into plan_launch
    plan_from_path = plan_launch(gguf_file, hardware=RTX_4070_SUPER_64GB, n_ctx=16384)
    plan_from_info = plan_launch(info, hardware=RTX_4070_SUPER_64GB, n_ctx=16384)
    assert plan_from_path.is_moe is True
    assert plan_from_path.model_path == str(gguf_file)
    assert plan_from_info.profile.architecture == "qwen3moe"
    assert plan_from_info.profile.num_layers == 48
    assert plan_from_info.profile.kv_heads == 4


def test_inspect_gguf_dense_and_errors(tmp_path: Path) -> None:
    dense_kvs = [
        _pack_kv_str("general.architecture", "llama"),
        _pack_kv_uint32("llama.block_count", 32),
        _pack_kv_uint32("llama.embedding_length", 4096),
        _pack_kv_uint32("llama.attention.head_count", 32),
        _pack_kv_uint32("llama.attention.head_count_kv", 8),
    ]
    dense_file = tmp_path / "dense-8b.gguf"
    dense_file.write_bytes(_build_synthetic_gguf(version=2, tensor_count=291, kvs=dense_kvs))

    info = inspect_gguf(dense_file)
    assert info.version == 2
    assert info.is_moe is False
    assert info.expert_count == 0
    assert info.key_length == 128  # derived from 4096 // 32

    bad_magic = tmp_path / "bad.gguf"
    bad_magic.write_bytes(b"NOPE" + b"\x00" * 32)
    with pytest.raises(GGUFError, match="Invalid GGUF magic"):
        inspect_gguf(bad_magic)

    bad_ver = tmp_path / "bad_ver.gguf"
    bad_ver.write_bytes(b"GGUF" + struct.pack("<IQQ", 99, 0, 0))
    with pytest.raises(GGUFError, match="Unsupported GGUF version"):
        inspect_gguf(bad_ver)

    with pytest.raises(FileNotFoundError):
        inspect_gguf(tmp_path / "missing.gguf")


# ---------------------------------------------------------------------------
# Launcher argv & PowerShell / Bash script rendering tests
# ---------------------------------------------------------------------------


def test_launcher_argv_commands_and_scripts(tmp_path: Path) -> None:
    plan = plan_launch(
        "qwen3-coder-30b-a3b",
        hardware=RTX_4070_SUPER_64GB,
        n_ctx=16384,
        kv_quant="q8_0",
        host="0.0.0.0",
        port=8080,
        model_path="/models/My Models/Qwen3-Coder-30B-A3B-Q4_K_M.gguf",
    )

    argv = build_llama_server_argv(plan)
    assert argv[0] == "llama-server"
    assert "-ngl" in argv and argv[argv.index("-ngl") + 1] == "99"
    assert "--n-cpu-moe" in argv and argv[argv.index("--n-cpu-moe") + 1] == str(plan.n_cpu_moe)
    assert "-fa" in argv and argv[argv.index("-fa") + 1] == "on"
    assert "-ctk" in argv and argv[argv.index("-ctk") + 1] == "q8_0"
    assert "-ctv" in argv and argv[argv.index("-ctv") + 1] == "q8_0"
    assert "-np" in argv and argv[argv.index("-np") + 1] == "1"
    assert "--cache-reuse" in argv and argv[argv.index("--cache-reuse") + 1] == "256"
    assert "--jinja" in argv
    assert "--batch-size" in argv and argv[argv.index("--batch-size") + 1] == "2048"
    assert "--ubatch-size" in argv and argv[argv.index("--ubatch-size") + 1] == "512"
    assert "--host" in argv and argv[argv.index("--host") + 1] == "0.0.0.0"
    assert "--port" in argv and argv[argv.index("--port") + 1] == "8080"
    assert "--metrics" in argv
    assert "--slots" in argv

    bash_cmd = render_bash_command(plan)
    assert "'/models/My Models/Qwen3-Coder-30B-A3B-Q4_K_M.gguf'" in bash_cmd
    assert "--n-cpu-moe" in bash_cmd
    assert "-fa on" in bash_cmd

    ps_cmd = render_powershell_command(plan)
    assert ps_cmd.startswith("llama-server.exe ")
    assert "'/models/My Models/Qwen3-Coder-30B-A3B-Q4_K_M.gguf'" in ps_cmd
    assert "--n-cpu-moe" in ps_cmd

    # Test -ot rendering in PowerShell & Bash
    ot_plan = plan_launch("qwen3-30b-a3b", override_all_experts=True)
    ot_argv = build_llama_server_argv(ot_plan)
    assert "-ot" in ot_argv and ot_argv[ot_argv.index("-ot") + 1] == OVERRIDE_ALL_EXPERTS_EXPR
    assert "--n-cpu-moe" not in ot_argv
    assert f"'{OVERRIDE_ALL_EXPERTS_EXPR}'" in render_powershell_command(ot_plan)

    # Write and inspect .sh and .ps1 scripts
    sh_path = write_launch_script(plan, "sh", output_path=tmp_path / "start-llama-server.sh")
    ps_path = write_launch_script(plan, "ps1", output_path=tmp_path / "start-llama-server.ps1")

    sh_text = sh_path.read_text(encoding="utf-8")
    ps_text = ps_path.read_text(encoding="utf-8")

    assert sh_text.startswith("#!/usr/bin/env bash\n")
    assert "set -euo pipefail" in sh_text
    assert "Tailscale" in sh_text
    assert "--n-cpu-moe" in sh_text
    assert sh_text == render_bash_script(plan)

    assert "param(" in ps_text
    assert "[string]$Model = '/models/My Models/Qwen3-Coder-30B-A3B-Q4_K_M.gguf'," in ps_text
    assert "[string]$HostAddr = '0.0.0.0'," in ps_text
    assert "[string]$LlamaServer = 'llama-server.exe'" in ps_text
    assert "    '-ngl',\n    '99'," in ps_text
    assert f"    '--n-cpu-moe',\n    '{plan.n_cpu_moe}'," in ps_text
    assert "    '-fa',\n    'on'," in ps_text
    assert "    '-ctk',\n    'q8_0'," in ps_text
    assert "    '--metrics',\n    '--slots'\n)" in ps_text
    assert "New-NetFirewallRule" in ps_text
    assert "Tailscale" in ps_text
    assert "& $LlamaServer @ServerArgs" in ps_text
    assert ps_text == render_powershell_script(plan)

    # Also verify bareword model filenames (no spaces) are single-quoted in param()
    bare_plan = plan_launch("qwen3-coder-30b-a3b", hardware=RTX_4070_SUPER_64GB)
    bare_ps = render_powershell_script(bare_plan)
    assert "[string]$Model = 'Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf'," in bare_ps
    assert "[string]$HostAddr = '0.0.0.0'," in bare_ps
    assert "[string]$LlamaServer = 'llama-server.exe'" in bare_ps


# ---------------------------------------------------------------------------
# Async live benchmark & auto-tuner tests against mock transport
# ---------------------------------------------------------------------------


async def test_benchmark_server_streaming_kv_cache_mock() -> None:
    captured_payloads: list[dict[str, Any]] = []
    turn_counter = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal turn_counter
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if request.url.path == "/props":
            return httpx.Response(
                200,
                json={
                    "total_slots": 1,
                    "model_alias": "Qwen3-Coder-30B-A3B-Q4_K_M",
                    "default_generation_settings": {"n_ctx": 16384},
                },
            )
        if request.url.path == "/v1/chat/completions":
            body = json.loads(request.content.decode("utf-8"))
            captured_payloads.append(body)
            turn_counter += 1

            if turn_counter == 1:
                timings = {
                    "cache_n": 0,
                    "prompt_n": 320,
                    "prompt_ms": 640.0,
                    "prompt_per_second": 500.0,
                    "predicted_n": 48,
                    "predicted_ms": 1000.0,
                    "predicted_per_second": 48.0,
                }
            else:
                cached = 320 + (turn_counter - 2) * 90 + 48
                timings = {
                    "cache_n": cached,
                    "prompt_n": 35,
                    "prompt_ms": 80.0,
                    "prompt_per_second": 437.5,
                    "predicted_n": 50,
                    "predicted_ms": 1000.0,
                    "predicted_per_second": 50.0,
                }

            sse_lines = [
                f"data: {json.dumps({'choices': [{'delta': {'content': 'Fast '}}]})}\n\n",
                f"data: {json.dumps({'choices': [{'delta': {'content': f'reply {turn_counter}.'}}]})}\n\n",
                f"data: {json.dumps({'choices': [{'delta': {}}], 'timings': timings})}\n\n",
                "data: [DONE]\n\n",
            ]
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content="".join(sse_lines).encode("utf-8"),
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        res = await benchmark_server(
            "http://192.168.1.50:8080",
            model="local",
            slot_id=0,
            turns=4,
            client=client,
        )

    assert len(res.turns) == 4
    assert res.server_info.healthy is True
    assert res.server_info.is_llama_server is True
    assert res.server_info.n_ctx == 16384
    assert res.server_info.total_slots == 1

    # Turn 1 cold vs Turns 2-4 warm KV cache
    assert res.cold_ttft_ms == pytest.approx(640.0)
    assert res.cold_prompt_tps == pytest.approx(500.0)
    assert res.warm_avg_ttft_ms == pytest.approx(80.0)
    assert res.speedup_factor == pytest.approx(8.0)
    assert res.warm_avg_cache_hit_ratio > 0.90
    assert res.avg_gen_tps == pytest.approx(49.5)
    assert any("Well-tuned" in s for s in res.suggestions)

    # Verify KV-cache-safe append-only prefix invariant across turns
    assert len(captured_payloads) == 4
    for payload in captured_payloads:
        assert payload["cache_prompt"] is True
        assert payload["id_slot"] == 0
    assert captured_payloads[2]["messages"][: len(captured_payloads[1]["messages"])] == (
        captured_payloads[1]["messages"]
    )


async def test_benchmark_server_non_streaming_fallback() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if request.url.path == "/props":
            return httpx.Response(404)
        if request.url.path == "/v1/chat/completions":
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": "Non-streaming answer."}}],
                    "usage": {
                        "prompt_tokens": 200,
                        "completion_tokens": 20,
                        "prompt_tokens_details": {"cached_tokens": 160},
                    },
                },
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        res = await benchmark_server("http://127.0.0.1:8080", turns=2, client=client)

    assert len(res.turns) == 2
    assert res.turns[1].cached_tokens == 160
    assert res.turns[1].prompt_tokens == 40
    assert res.turns[1].cache_hit_ratio == pytest.approx(0.8)


def test_suggest_tuning_actionable_warnings() -> None:
    bad_info = ServerInfo(
        base_url="http://100.64.0.5:8080",
        healthy=True,
        health_status="ok",
        is_llama_server=True,
        n_ctx=32768,
        total_slots=4,
        latency_ms=120.0,
    )
    bad_bench = BenchmarkResult(
        base_url=bad_info.base_url,
        model="local",
        slot_id=0,
        server_info=bad_info,
        turns=[
            TurnBenchResult(1, 6000.0, 9000.0, 500, 0, 40, 83.3, 12.0, 0.0),
            TurnBenchResult(2, 2500.0, 5500.0, 400, 100, 40, 160.0, 14.0, 0.2),
        ],
        cold_ttft_ms=6000.0,
        cold_prompt_tps=83.3,
        warm_avg_ttft_ms=2500.0,
        warm_avg_cache_hit_ratio=0.20,
        avg_gen_tps=13.0,
        speedup_factor=2.4,
    )

    advice = suggest_tuning(bad_bench, current_n_ctx=32768)
    combined = "\n".join(advice)
    assert "-np 1" in combined
    assert "--cache-reuse" in combined
    assert "--n-cpu-moe" in combined
    assert "IQ4_XS" in combined
    assert "-fa on" in combined
    assert "32768" in combined
    assert "Tailscale" in combined


# ---------------------------------------------------------------------------
# Partial GGUF Range parsing, -hf launcher, and Hugging Face discovery tests
# ---------------------------------------------------------------------------


def test_parse_gguf_bytes_partial_truncated_and_hybrid_architecture() -> None:
    # Hybrid SSM+Attention 40-layer MoE (e.g. Qwen3.5 / Nemotron-H style: 10 attention layers)
    per_layer_kv = [4 if (i + 1) % 4 == 0 else 0 for i in range(40)]
    kvs = [
        _pack_kv_str("general.architecture", "qwen35moe"),
        _pack_kv_str("general.name", "Qwen3.5-35B-A3B"),
        _pack_kv_uint32("general.file_type", 15),
        _pack_kv_uint32("qwen35moe.block_count", 40),
        _pack_kv_uint32("qwen35moe.context_length", 262144),
        _pack_kv_uint32("qwen35moe.embedding_length", 2048),
        _pack_kv_uint32("qwen35moe.attention.head_count", 16),
        _pack_kv_u32_array("qwen35moe.attention.head_count_kv", per_layer_kv),
        _pack_kv_uint32("qwen35moe.attention.key_length", 256),
        _pack_kv_uint32("qwen35moe.expert_count", 256),
        _pack_kv_uint32("qwen35moe.expert_used_count", 8),
        _pack_kv_uint32("qwen35moe.expert_shared_count", 1),
        _pack_kv_uint32("qwen35moe.leading_dense_block_count", 2),
        # Large tokenizer array that gets truncated mid-stream by HTTP Range
        _pack_kv_str_array("tokenizer.ggml.tokens", [f"token_{i:06d}" for i in range(5000)]),
    ]
    full_bytes = _build_synthetic_gguf(version=3, tensor_count=800, kvs=kvs)
    # Truncate right in the middle of the tokenizer array (simulate 4KB Range slice)
    partial_slice = full_bytes[:4096]
    total_model_bytes = int(20.5 * (1024**3))

    info = parse_gguf_bytes(
        partial_slice,
        file_size_bytes=total_model_bytes,
        name="Qwen3.5-35B-A3B-UD-Q4_K_XL.gguf",
    )
    assert info.truncated is True
    assert info.architecture == "qwen35moe"
    assert info.block_count == 40
    assert info.expert_count == 256
    assert info.expert_used_count == 8
    assert info.expert_shared_count == 1
    assert info.leading_dense_block_count == 2
    assert info.head_count_kv == 4
    assert info.attention_layers == 10
    assert info.file_size_gb == pytest.approx(20.5, rel=1e-3)

    profile = info.to_model_profile(quant_override="UD-Q4_K_XL")
    assert profile.kv_cache_layers == 10
    assert profile.moe_layers == 38  # 40 - 2 leading dense blocks
    assert profile.default_quant == "UD-Q4_K_XL"

    plan = plan_launch(profile, hardware=RTX_4070_SUPER_64GB, n_ctx=32768, kv_quant="q8_0")
    assert plan.fits_vram is True
    # Only 10 attention layers => tiny KV cache even at 32k context (~0.66 GB)
    assert plan.estimated_kv_cache_gb < 0.8


def test_hf_spec_launcher_argv_and_scripts(tmp_path: Path) -> None:
    hf_spec = "unsloth/Qwen3.5-35B-A3B-GGUF:UD-Q4_K_XL"
    plan = plan_launch(
        "qwen3-coder-30b-a3b",
        hardware=RTX_4070_SUPER_64GB,
        n_ctx=16384,
        kv_quant="q8_0",
        hf_spec=hf_spec,
    )

    argv = build_llama_server_argv(plan)
    assert "-hf" in argv and argv[argv.index("-hf") + 1] == hf_spec
    assert "-m" not in argv

    bash_cmd = render_bash_command(plan)
    assert f"-hf {hf_spec}" in bash_cmd
    assert " -m " not in bash_cmd

    ps_cmd = render_powershell_command(plan)
    assert f"-hf {hf_spec}" in ps_cmd
    assert " -m " not in ps_cmd

    sh_path = write_launch_script(plan, "sh", output_path=tmp_path / "start-hf.sh")
    ps_path = write_launch_script(plan, "ps1", output_path=tmp_path / "start-hf.ps1")

    sh_text = sh_path.read_text(encoding="utf-8")
    ps_text = ps_path.read_text(encoding="utf-8")

    assert f'HF_MODEL="${{1:-{hf_spec}}}"' in sh_text
    assert '-hf "$HF_MODEL"' in sh_text
    assert 'if [[ ! -f "$MODEL" ]]' not in sh_text

    assert f"[string]$HfModel = '{hf_spec}'," in ps_text
    assert "[string]$HostAddr = '0.0.0.0'," in ps_text
    assert "[string]$LlamaServer = 'llama-server.exe'" in ps_text
    assert "    '-hf', $HfModel," in ps_text
    assert "    '-ngl',\n    '99'," in ps_text
    assert "Test-Path" not in ps_text


def test_is_hf_target_and_parse_hf_target() -> None:
    assert is_hf_target("hf:unsloth/Qwen3.5-35B-A3B-GGUF:UD-Q4_K_XL") is True
    assert is_hf_target("hf:bartowski/Llama-4-Scout-GGUF") is True
    assert is_hf_target("unsloth/Qwen3-30B-A3B-GGUF") is True
    assert is_hf_target("unsloth/Qwen3-30B-A3B-GGUF:IQ4_XS") is True

    assert is_hf_target("qwen3-coder-30b-a3b") is False
    assert is_hf_target("/models/model.gguf") is False
    assert is_hf_target("./model.gguf") is False
    assert is_hf_target("C:\\Models\\model.gguf") is False
    assert is_hf_target("C:/Models/model.gguf") is False

    assert parse_hf_target("hf:unsloth/Qwen3.5-35B-A3B-GGUF:UD-Q4_K_XL") == (
        "unsloth/Qwen3.5-35B-A3B-GGUF",
        "UD-Q4_K_XL",
    )
    assert parse_hf_target("unsloth/Qwen3.5-35B-A3B-GGUF") == (
        "unsloth/Qwen3.5-35B-A3B-GGUF",
        None,
    )
    with pytest.raises(ValueError, match="Invalid Hugging Face repo_id"):
        parse_hf_target("hf:just-one-segment")


def test_parse_hf_quants_multishard_and_selection() -> None:
    gib = 1024**3
    siblings = [
        {"rfilename": "README.md", "size": 4096},
        {"rfilename": "mmproj-F16.gguf", "size": int(0.8 * gib)},
        {"rfilename": "imatrix.gguf", "size": int(0.01 * gib)},
        {"rfilename": "UD-Q4_K_XL/Qwen3.5-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf", "size": int(10.2 * gib)},
        {"rfilename": "UD-Q4_K_XL/Qwen3.5-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", "size": int(10.8 * gib)},
        {"rfilename": "Qwen3.5-35B-A3B-Q4_K_M.gguf", "size": int(20.5 * gib)},
        {"rfilename": "Qwen3.5-35B-A3B-IQ4_XS.gguf", "size": int(18.4 * gib)},
        {"rfilename": "Qwen3.5-35B-A3B-Q8_0.gguf", "size": int(36.0 * gib)},
    ]

    opts = parse_hf_quants(siblings, hardware=RTX_4070_SUPER_64GB)
    by_quant = {o.quant: o for o in opts}
    assert set(by_quant.keys()) == {"UD-Q4_K_XL", "Q4_K_M", "IQ4_XS", "Q8_0"}

    # Multi-shard UD-Q4_K_XL sums both shards and puts shard 00001 first
    ud = by_quant["UD-Q4_K_XL"]
    assert ud.shard_count == 2
    assert ud.primary_file.endswith("00001-of-00002.gguf")
    assert ud.total_size_gb == pytest.approx(21.0, abs=0.05)

    # Auto-selection for 35B MoE on 12GB VRAM + 64GB DDR5 prefers UD-Q4_K_XL
    best = select_best_quant(opts, hardware=RTX_4070_SUPER_64GB)
    assert best.quant == "UD-Q4_K_XL"

    # Explicit override works case-insensitively
    explicit = select_best_quant(opts, hardware=RTX_4070_SUPER_64GB, requested_quant="iq4_xs")
    assert explicit.quant == "IQ4_XS"

    # Small dense 8B model selects highest-quality quant fitting 100% VRAM
    small_siblings = [
        {"rfilename": "Model-8B-Q4_K_M.gguf", "size": int(5.0 * gib)},
        {"rfilename": "Model-8B-Q6_K.gguf", "size": int(6.7 * gib)},
        {"rfilename": "Model-8B-BF16.gguf", "size": int(16.0 * gib)},
    ]
    small_opts = parse_hf_quants(small_siblings, hardware=RTX_4070_SUPER_64GB)
    best_small = select_best_quant(small_opts, hardware=RTX_4070_SUPER_64GB)
    assert best_small.quant == "Q6_K"
    assert best_small.fits_vram_only is True


async def test_search_hf_gguf_mocked() -> None:
    seen_params: list[dict[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_params.append(dict(request.url.params))
        return httpx.Response(
            200,
            json=[
                {
                    "id": "random-user/Small-Dense-7B-GGUF",
                    "downloads": 500,
                    "likes": 10,
                    "trendingScore": 12.0,
                    "lastModified": "2026-12-22T10:00:00.000Z",
                    "tags": ["gguf"],
                    "gguf": {"architecture": "llama", "total": 7_500_000_000},
                },
                {
                    "id": "unsloth/Qwen3.5-35B-A3B-GGUF",
                    "downloads": 45000,
                    "likes": 620,
                    "trendingScore": 98.5,
                    "lastModified": "2026-12-23T08:00:00.000Z",
                    "tags": ["gguf", "moe"],
                    "gguf": {"architecture": "qwen35moe", "total": 35_000_000_000},
                },
                {
                    "id": "bartowski/Nemotron-3-Nano-30B-A3B-GGUF",
                    "downloads": 21000,
                    "likes": 240,
                    "trendingScore": 72.0,
                    "lastModified": "2026-12-21T08:00:00.000Z",
                    "tags": ["gguf"],
                    "gguf": {"architecture": "nemotron_h_moe", "total": 30_000_000_000},
                },
            ],
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        all_results = await search_hf_gguf(
            "qwen3.5", sort="trending", limit=5, moe_only=False, client=client
        )
        moe_results = await search_hf_gguf(
            "", sort="lastModified", limit=5, moe_only=True, client=client
        )

    assert seen_params[0]["filter"] == "gguf"
    assert seen_params[0]["sort"] == "trendingScore"
    assert seen_params[0]["search"] == "qwen3.5"
    assert seen_params[1]["sort"] == "lastModified"

    assert len(all_results) == 3
    assert all_results[0].repo_id == "unsloth/Qwen3.5-35B-A3B-GGUF"
    assert all_results[0].is_trusted_quantizer is True
    assert all_results[0].is_moe is True
    assert all_results[0].recommended_quant == "UD-Q4_K_XL"
    assert "MoE" in all_results[0].fit_summary

    assert len(moe_results) == 2
    assert all(r.is_moe for r in moe_results)


async def test_inspect_hf_repo_range_and_fallbacks() -> None:
    gib = 1024**3
    per_layer_kv = [4 if (i + 1) % 4 == 0 else 0 for i in range(40)]
    gguf_header = _build_synthetic_gguf(
        version=3,
        tensor_count=750,
        kvs=[
            _pack_kv_str("general.architecture", "qwen35moe"),
            _pack_kv_str("general.name", "Qwen3.5-35B-A3B"),
            _pack_kv_uint32("general.file_type", 15),
            _pack_kv_uint32("qwen35moe.block_count", 40),
            _pack_kv_uint32("qwen35moe.context_length", 131072),
            _pack_kv_uint32("qwen35moe.embedding_length", 2048),
            _pack_kv_uint32("qwen35moe.attention.head_count", 16),
            _pack_kv_u32_array("qwen35moe.attention.head_count_kv", per_layer_kv),
            _pack_kv_uint32("qwen35moe.attention.key_length", 128),
            _pack_kv_uint32("qwen35moe.expert_count", 256),
            _pack_kv_uint32("qwen35moe.expert_used_count", 8),
            _pack_kv_str_array("tokenizer.ggml.tokens", [f"t{i}" for i in range(2000)]),
        ],
    )

    captured_ranges: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/models/unsloth/Qwen3.5-35B-A3B-GGUF":
            return httpx.Response(
                200,
                json={
                    "id": "unsloth/Qwen3.5-35B-A3B-GGUF",
                    "tags": ["gguf", "moe"],
                    "gguf": {"architecture": "qwen35moe", "total": 35_000_000_000},
                    "siblings": [
                        {
                            "rfilename": "UD-Q4_K_XL/Qwen3.5-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
                            "size": int(10.5 * gib),
                        },
                        {
                            "rfilename": "UD-Q4_K_XL/Qwen3.5-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf",
                            "size": int(9.5 * gib),
                        },
                        {"rfilename": "Qwen3.5-35B-A3B-IQ4_XS.gguf", "size": int(17.5 * gib)},
                    ],
                },
            )
        if request.url.path.endswith("00001-of-00002.gguf"):
            captured_ranges.append(request.headers.get("range", ""))
            return httpx.Response(206, content=gguf_header[:2048])

        # Fallback repo where Range fails (403), using HF API gguf metadata
        if request.url.path == "/api/models/bartowski/NewModel-30B-A3B-GGUF":
            return httpx.Response(
                200,
                json={
                    "id": "bartowski/NewModel-30B-A3B-GGUF",
                    "tags": ["gguf"],
                    "gguf": {
                        "architecture": "qwen3moe",
                        "context_length": 32768,
                        "total": 30_000_000_000,
                    },
                    "siblings": [
                        {"rfilename": "NewModel-30B-A3B-Q4_K_M.gguf", "lfs": {"size": int(18.0 * gib)}},
                    ],
                },
            )
        if request.url.path.endswith("NewModel-30B-A3B-Q4_K_M.gguf"):
            return httpx.Response(403)
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        rec = await inspect_hf_repo(
            "hf:unsloth/Qwen3.5-35B-A3B-GGUF",
            hardware=RTX_4070_SUPER_64GB,
            n_ctx=16384,
            client=client,
        )
        fallback_rec = await inspect_hf_repo(
            "bartowski/NewModel-30B-A3B-GGUF",
            hardware=RTX_4070_SUPER_64GB,
            client=client,
        )

    # Primary Range path
    assert captured_ranges == ["bytes=0-524287"]
    assert rec.metadata_source == "gguf_range"
    assert rec.selected_quant == "UD-Q4_K_XL"
    assert rec.hf_spec == "unsloth/Qwen3.5-35B-A3B-GGUF:UD-Q4_K_XL"
    assert rec.selected_option.shard_count == 2
    assert rec.selected_option.total_size_gb == pytest.approx(20.0, abs=0.05)
    assert rec.gguf_info is not None
    assert rec.gguf_info.architecture == "qwen35moe"
    assert rec.gguf_info.attention_layers == 10
    assert rec.plan.hf_spec == rec.hf_spec
    assert rec.plan.is_moe is True
    assert rec.plan.fits_vram is True
    assert rec.plan.n_cpu_moe > 0
    assert len(rec.available_quants) == 2

    # Graceful fallback to HF API gguf metadata when Range returns 403
    assert fallback_rec.metadata_source == "hf_api"
    assert fallback_rec.gguf_info is None
    assert fallback_rec.hf_spec == "bartowski/NewModel-30B-A3B-GGUF:Q4_K_M"
    assert fallback_rec.plan.is_moe is True
    assert fallback_rec.plan.fits_vram is True


async def test_inspect_hf_repo_skips_mtp_draft_and_tiny_auxiliary_outliers() -> None:
    """Regression test mirroring live `unsloth/Qwen4-35B-A3B-GGUF` with MTP/ draft GGUFs."""
    gib = 1024**3
    per_layer_kv = [4 if (i + 1) % 4 == 0 else 0 for i in range(40)]
    main_gguf_header = _build_synthetic_gguf(
        version=3,
        tensor_count=820,
        kvs=[
            _pack_kv_str("general.architecture", "qwen4moe"),
            _pack_kv_str("general.name", "Qwen4-35B-A3B"),
            _pack_kv_uint32("general.file_type", 15),
            _pack_kv_uint32("qwen4moe.block_count", 40),
            _pack_kv_uint32("qwen4moe.context_length", 131072),
            _pack_kv_uint32("qwen4moe.embedding_length", 2048),
            _pack_kv_uint32("qwen4moe.attention.head_count", 16),
            _pack_kv_u32_array("qwen4moe.attention.head_count_kv", per_layer_kv),
            _pack_kv_uint32("qwen4moe.attention.key_length", 128),
            _pack_kv_uint32("qwen4moe.expert_count", 256),
            _pack_kv_uint32("qwen4moe.expert_used_count", 8),
        ],
    )

    siblings = [
        {"rfilename": "README.md", "size": 8192},
        # Auxiliary / speculative / multimodal files that MUST be skipped
        {"rfilename": "mmproj-BF16.gguf", "size": int(0.95 * gib)},
        {"rfilename": "MTP/mtp-Qwen4-35B-A3B-Q6_K.gguf", "size": int(1.68 * gib)},
        {"rfilename": "MTP/dflash-Qwen4-35B-A3B-Q4_K_M.gguf", "size": int(1.12 * gib)},
        {"rfilename": "draft/draft-Qwen4-Q8_0.gguf", "size": int(0.90 * gib)},
        {"rfilename": "lora/Qwen4-tool-lora-F16.gguf", "size": int(0.45 * gib)},
        {"rfilename": "adapter/adapter-Q8_0.gguf", "size": int(0.30 * gib)},
        {"rfilename": "eagle-Qwen4-35B-Q5_K_M.gguf", "size": int(1.20 * gib)},
        {"rfilename": "Qwen4-audio-vocoder-F16.gguf", "size": int(0.60 * gib)},
        {"rfilename": "Qwen4-vision-Q8_0.gguf", "size": int(0.70 * gib)},
        {"rfilename": "Qwen4-tokenizer-F16.gguf", "size": int(0.10 * gib)},
        # Real Unsloth folder-structured main model quants
        {
            "rfilename": "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
            "size": int(11.4 * gib),
        },
        {
            "rfilename": "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf",
            "size": int(10.6 * gib),
        },
        {
            "rfilename": "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
            "size": int(9.8 * gib),
        },
        {
            "rfilename": "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf",
            "size": int(9.1 * gib),
        },
        {"rfilename": "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M.gguf", "size": int(20.9 * gib)},
    ]

    # 1. Verify parse_hf_quants strips all MTP/draft/lora/adapter/mmproj/audio/vision/tokenizer files
    opts = parse_hf_quants(siblings, hardware=RTX_4070_SUPER_64GB)
    assert {o.quant for o in opts} == {"UD-Q4_K_XL", "UD-IQ4_XS", "UD-Q4_K_M"}

    # 2. Verify sanity guard rejects an unknown tiny (<15%) stray auxiliary GGUF even if not name-filtered
    stray_siblings = siblings + [
        {"rfilename": "unknown-medusa-head-Q6_K.gguf", "size": int(1.50 * gib)},
    ]
    opts_with_stray = parse_hf_quants(stray_siblings, hardware=RTX_4070_SUPER_64GB)
    stray_opt = next(o for o in opts_with_stray if o.quant == "Q6_K")
    assert stray_opt.fits_vram_only is False
    best_with_stray = select_best_quant(opts_with_stray, hardware=RTX_4070_SUPER_64GB)
    assert best_with_stray.quant == "UD-Q4_K_XL"
    assert best_with_stray.total_size_gb == pytest.approx(22.0, abs=0.05)

    # 3. Full inspect_hf_repo end-to-end check on mocked unsloth/Qwen4-35B-A3B-GGUF
    requested_paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested_paths.append(request.url.path)
        if request.url.path == "/api/models/unsloth/Qwen4-35B-A3B-GGUF":
            return httpx.Response(
                200,
                json={
                    "id": "unsloth/Qwen4-35B-A3B-GGUF",
                    "tags": ["gguf", "moe"],
                    "siblings": siblings,
                },
            )
        if request.url.path.endswith("UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"):
            return httpx.Response(206, content=main_gguf_header)
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        rec = await inspect_hf_repo(
            "hf:unsloth/Qwen4-35B-A3B-GGUF",
            hardware=RTX_4070_SUPER_64GB,
            n_ctx=16384,
            client=client,
        )

    assert rec.selected_quant == "UD-Q4_K_XL"
    assert rec.hf_spec == "unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL"
    assert rec.selected_option.shard_count == 2
    assert rec.selected_option.total_size_gb == pytest.approx(22.0, abs=0.05)
    assert rec.metadata_source == "gguf_range"
    assert rec.plan.is_moe is True
    assert rec.plan.n_cpu_moe > 0
    assert rec.plan.fits_vram is True
    assert not any("MTP/" in p for p in requested_paths)


def test_select_best_quant_never_downgrades_to_sub4bit_for_vram_only() -> None:
    """Regression test mirroring `unsloth/Qwen3.6-35B-A3B-GGUF` & `unsloth/GLM-4.7-Flash-GGUF`.

    Must NEVER pick 1-bit/2-bit/3-bit (`UD-IQ1_M`, `UD-IQ2_XXS`, `TQ1_0`, `UD-Q3_K_XL`)
    just because they squeeze under 12GB VRAM when a >=4-bit quant fits in VRAM + 64GB RAM.
    """
    gib = 1024**3

    # Case 1: unsloth/Qwen3.6-35B-A3B-GGUF style (1-bit/2-bit fit <9.8GB VRAM, 4-bit fits VRAM+RAM)
    qwen36_siblings = [
        {"rfilename": "Qwen3.6-35B-A3B-TQ1_0.gguf", "size": int(7.80 * gib)},
        {"rfilename": "Qwen3.6-35B-A3B-UD-IQ1_M.gguf", "size": int(9.36 * gib)},
        {"rfilename": "Qwen3.6-35B-A3B-UD-IQ2_XXS.gguf", "size": int(9.79 * gib)},
        {"rfilename": "Qwen3.6-35B-A3B-UD-Q3_K_XL.gguf", "size": int(14.5 * gib)},
        {"rfilename": "Qwen3.6-35B-A3B-UD-IQ4_XS.gguf", "size": int(16.5 * gib)},
        {"rfilename": "Qwen3.6-35B-A3B-MXFP4_MOE.gguf", "size": int(20.2 * gib)},
        {"rfilename": "Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf", "size": int(21.4 * gib)},
        {"rfilename": "Qwen3.6-35B-A3B-Q8_0.gguf", "size": int(36.0 * gib)},
    ]
    qwen36_opts = parse_hf_quants(qwen36_siblings, hardware=RTX_4070_SUPER_64GB)
    best_qwen36 = select_best_quant(qwen36_opts, hardware=RTX_4070_SUPER_64GB)
    assert best_qwen36.quant == "UD-Q4_K_XL"

    # Case 2: GLM-4.7-Flash style without UD-Q4_K_XL (only IQ1/IQ2/Q3 + MXFP4_MOE & UD-IQ4_XS)
    glm_siblings = [
        {"rfilename": "GLM-4.7-Flash-UD-IQ1_M.gguf", "size": int(8.9 * gib)},
        {"rfilename": "GLM-4.7-Flash-UD-IQ2_XXS.gguf", "size": int(9.5 * gib)},
        {"rfilename": "GLM-4.7-Flash-Q3_K_S.gguf", "size": int(9.7 * gib)},
        {"rfilename": "GLM-4.7-Flash-UD-IQ4_XS.gguf", "size": int(16.5 * gib)},
        {"rfilename": "GLM-4.7-Flash-MXFP4_MOE.gguf", "size": int(19.8 * gib)},
    ]
    glm_opts = parse_hf_quants(glm_siblings, hardware=RTX_4070_SUPER_64GB)
    best_glm = select_best_quant(glm_opts, hardware=RTX_4070_SUPER_64GB)
    assert best_glm.quant == "MXFP4_MOE"

    # Case 3: Small 14B model where Q4_K_M (9.0GB) DOES fit 100% VRAM -> still picks Q4_K_M (>=4-bit)
    dense14b_siblings = [
        {"rfilename": "Model-14B-Q3_K_M.gguf", "size": int(7.2 * gib)},
        {"rfilename": "Model-14B-Q4_K_M.gguf", "size": int(9.0 * gib)},
        {"rfilename": "Model-14B-Q6_K.gguf", "size": int(12.2 * gib)},
    ]
    dense_opts = parse_hf_quants(dense14b_siblings, hardware=RTX_4070_SUPER_64GB)
    best_dense = select_best_quant(dense_opts, hardware=RTX_4070_SUPER_64GB)
    assert best_dense.quant == "Q4_K_M"
    assert best_dense.fits_vram_only is True


# ---------------------------------------------------------------------------
# Cross-platform hardware scanner, CPU-only planning, and universal recommendations
# ---------------------------------------------------------------------------


def test_plan_launch_cpu_only_graceful_no_negative_headroom() -> None:
    cpu_16 = custom_hardware(vram_gb=0.0, ram_gb=16.0, cpu_threads=6)
    plan_small = plan_launch("gemma-4-e4b", hardware=cpu_16, n_ctx=16384)
    assert plan_small.n_gpu_layers == 0
    assert plan_small.n_cpu_moe == 0
    assert plan_small.flash_attn is False
    assert plan_small.estimated_vram_gb == 0.0
    assert plan_small.vram_headroom_gb == 0.0
    assert plan_small.fits_vram is True
    assert plan_small.fits_ram is True
    assert plan_small.estimated_ram_gb > plan_small.profile.file_size_gb

    argv = build_llama_server_argv(plan_small)
    assert "-ngl" in argv and argv[argv.index("-ngl") + 1] == "0"
    assert "--n-cpu-moe" not in argv
    assert "-fa" not in argv
    assert "-ctk" not in argv

    # 35B MoE does not fit in 16GB CPU-only RAM, but DOES fit in 32GB CPU-only RAM
    plan_too_big = plan_launch("qwen3.6-35b-a3b", hardware=cpu_16, n_ctx=16384)
    assert plan_too_big.fits_vram is True
    assert plan_too_big.vram_headroom_gb == 0.0
    assert plan_too_big.fits_ram is False
    assert any("exceeds" in w for w in plan_too_big.warnings)

    cpu_32 = custom_hardware(vram_gb=0.0, ram_gb=32.0, cpu_threads=8)
    plan_moe_cpu = plan_launch("qwen3.6-35b-a3b", hardware=cpu_32, n_ctx=16384)
    assert plan_moe_cpu.n_gpu_layers == 0
    assert plan_moe_cpu.n_cpu_moe == 0
    assert plan_moe_cpu.fits_ram is True
    assert "--n-cpu-moe" not in build_llama_server_argv(plan_moe_cpu)


def test_scan_hardware_nvidia_single_and_multi_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    assert compute_recommended_threads(2) == 1
    assert compute_recommended_threads(4) == 2
    assert compute_recommended_threads(16) == 8
    assert compute_recommended_threads(32) == 12

    # Ensure x86 numeric `model : 142` does not shadow `model name`
    x86_cpuinfo = "processor\t: 0\nmodel\t\t: 142\nmodel name\t: Intel(R) Core(TM) i7-8650U CPU @ 1.90GHz\n"
    assert scan_mod._parse_proc_cpuinfo(x86_cpuinfo) == "Intel(R) Core(TM) i7-8650U CPU @ 1.90GHz"
    arm_cpuinfo = "Hardware\t: BCM2835\nModel\t\t: Raspberry Pi 5 Model B\n"
    assert scan_mod._parse_proc_cpuinfo(arm_cpuinfo) == "BCM2835"

    monkeypatch.setattr(scan_mod.platform, "system", lambda: "Linux")
    monkeypatch.setattr(scan_mod.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(scan_mod.os, "cpu_count", lambda: 16)
    monkeypatch.setattr(scan_mod, "_detect_cpu", lambda _s: ("AMD Ryzen 7 7800X3D", 16, 8))
    monkeypatch.setattr(scan_mod, "_detect_ram", lambda _s: (64.0, 52.3, []))
    monkeypatch.setattr(
        scan_mod,
        "_run_cmd",
        lambda args, **_kw: "NVIDIA GeForce RTX 4070 SUPER, 12282\n"
        if args[0] == "nvidia-smi"
        else None,
    )

    hw = scan_hardware()
    assert isinstance(hw, DetectedHardware)
    assert hw.os_name == "Linux"
    assert hw.cpu_name == "AMD Ryzen 7 7800X3D"
    assert hw.recommended_threads == 8
    assert hw.ram_total_gb == 64.0
    assert hw.gpu_vendor == "nvidia"
    assert hw.vram_gb == pytest.approx(12.0, abs=0.1)
    assert hw.is_unified_memory is False
    profile = hw.to_hardware_profile()
    assert profile.vram_gb == hw.vram_gb
    assert profile.ram_gb == 64.0
    assert hw.to_dict()["gpu_vendor"] == "nvidia"

    # Multi-GPU parsing
    multi = scan_mod._parse_nvidia_smi_output(
        "NVIDIA GeForce RTX 3090, 24576\nNVIDIA GeForce RTX 3090, 24576\n"
    )
    assert multi is not None
    assert multi[0] == "2x NVIDIA GeForce RTX 3090"
    assert multi[1] == 48.0
    assert any("Multi-GPU" in n for n in multi[2])


def test_scan_hardware_amd_linux_sysfs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    card_dir = tmp_path / "card0" / "device"
    card_dir.mkdir(parents=True)
    (card_dir / "mem_info_vram_total").write_text(str(16 * (1024**3)), encoding="utf-8")
    (card_dir / "product_name").write_text("AMD Radeon RX 7800 XT\n", encoding="utf-8")

    amd = scan_mod._detect_gpu_amd_linux(drm_root=tmp_path)
    assert amd is not None
    assert amd[0] == "AMD Radeon RX 7800 XT"
    assert amd[1] == 16.0

    monkeypatch.setattr(scan_mod.platform, "system", lambda: "Linux")
    monkeypatch.setattr(scan_mod.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(scan_mod, "_detect_cpu", lambda _s: ("AMD Ryzen 9 7900X", 24, 12))
    monkeypatch.setattr(scan_mod, "_detect_ram", lambda _s: (32.0, 24.0, []))
    monkeypatch.setattr(scan_mod, "_detect_gpu_nvidia", lambda: None)
    monkeypatch.setattr(scan_mod, "_detect_gpu_amd_linux", lambda: amd)

    hw = scan_hardware()
    assert hw.gpu_vendor == "amd"
    assert hw.gpu_name == "AMD Radeon RX 7800 XT"
    assert hw.vram_gb == 16.0


def test_scan_hardware_apple_silicon(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_cmd(args: list[str], **_kw: Any) -> str | None:
        if args == ["sysctl", "-n", "machdep.cpu.brand_string"]:
            return "Apple M3 Max"
        if args == ["sysctl", "-n", "hw.memsize"]:
            return str(64 * (1024**3))
        if args == ["vm_stat"]:
            return (
                "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
                "Pages free:                             1000000.\n"
                "Pages inactive:                          500000.\n"
                "Pages speculative:                       100000.\n"
            )
        return None

    monkeypatch.setattr(scan_mod.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(scan_mod.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(scan_mod.os, "cpu_count", lambda: 16)
    monkeypatch.setattr(scan_mod, "_run_cmd", fake_cmd)

    hw = scan_hardware()
    assert hw.os_name == "macOS"
    assert hw.cpu_name == "Apple M3 Max"
    assert hw.ram_total_gb == 64.0
    assert hw.is_unified_memory is True
    assert hw.gpu_vendor == "apple"
    assert hw.vram_gb == 48.0  # 75% of 64GB unified memory


def test_scan_hardware_windows_global_memory_status_and_cim(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FakeMemoryStatusEx(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    class _FakeKernel32:
        def GlobalMemoryStatusEx(self, ptr: Any) -> int:
            struct_ptr = ctypes.cast(ptr, ctypes.POINTER(_FakeMemoryStatusEx))
            struct_ptr.contents.ullTotalPhys = 32 * (1024**3)
            struct_ptr.contents.ullAvailPhys = 22 * (1024**3)
            return 1

    class _FakeWinDLL:
        kernel32 = _FakeKernel32()

    monkeypatch.setattr(scan_mod.ctypes, "windll", _FakeWinDLL(), raising=False)
    win_ram = scan_mod._detect_ram_windows()
    assert win_ram == (32.0, 22.0)

    def fake_cmd(args: list[str], **_kw: Any) -> str | None:
        if args[0] == "nvidia-smi":
            return None
        if args[0] == "powershell" and "Win32_Processor" in args[-1]:
            return "Intel Core i7-14700K"
        if args[0] == "powershell" and "Win32_VideoController" in args[-1]:
            return json.dumps(
                [
                    {"Name": "Microsoft Basic Display Adapter", "AdapterRAM": 0},
                    {"Name": "AMD Radeon RX 7900 XTX", "AdapterRAM": 4293918720},
                ]
            )
        return None

    monkeypatch.setattr(scan_mod.platform, "system", lambda: "Windows")
    monkeypatch.setattr(scan_mod.platform, "machine", lambda: "AMD64")
    monkeypatch.setattr(scan_mod.os, "cpu_count", lambda: 20)
    monkeypatch.setattr(scan_mod, "_run_cmd", fake_cmd)

    hw = scan_hardware()
    assert hw.os_name == "Windows"
    assert hw.cpu_name == "Intel Core i7-14700K"
    assert hw.ram_total_gb == 32.0
    assert hw.ram_available_gb == 22.0
    assert hw.gpu_vendor == "amd"
    assert hw.gpu_name == "AMD Radeon RX 7900 XTX"
    assert any("caps at 4 GB" in note for note in hw.detection_notes)


def test_scan_hardware_cpu_only_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(scan_mod.platform, "system", lambda: "Linux")
    monkeypatch.setattr(scan_mod.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(scan_mod, "_detect_cpu", lambda _s: ("Intel Core i5-1240P", 12, 6))
    monkeypatch.setattr(scan_mod, "_detect_ram", lambda _s: (16.0, 11.5, []))
    monkeypatch.setattr(scan_mod, "_detect_gpu_nvidia", lambda: None)
    monkeypatch.setattr(scan_mod, "_detect_gpu_amd_linux", lambda: None)

    hw = scan_hardware()
    assert hw.gpu_vendor == "cpu"
    assert hw.vram_gb == 0.0
    assert "CPU only" in hw.gpu_name
    assert hw.to_hardware_profile().vram_gb == 0.0


def test_recommend_models_across_all_hardware_tiers() -> None:
    # 1. 8GB VRAM + 16GB RAM laptop: 4B-9B dense models are blazing 100% VRAM; 30B+ MoEs too large/tight
    hw_8gb = custom_hardware(vram_gb=8.0, ram_gb=16.0, cpu_threads=6, gpu_name="RTX 4060 8GB")
    recs_8 = recommend_models(hw_8gb, n_ctx=16384)
    by_key_8 = {r.profile.key: r for r in recs_8}
    assert by_key_8["qwen3.5-9b"].tier == "blazing"
    assert by_key_8["gemma-4-e4b"].tier == "blazing"
    assert by_key_8["qwen3-8b"].tier == "blazing"
    assert by_key_8["qwen3-14b"].tier in ("tight", "too_large")
    assert recs_8[0].tier == "blazing"

    # 2. 12GB VRAM + 64GB RAM: 14B/9B/8B/4B blazing, 35B/30B/20B MoE fast_moe
    recs_12 = recommend_models(RTX_4070_SUPER_64GB, n_ctx=16384)
    by_key_12 = {r.profile.key: r for r in recs_12}
    assert by_key_12["qwen3-14b"].tier == "blazing"
    assert by_key_12["qwen3.6-35b-a3b"].tier == "fast_moe"
    assert by_key_12["qwen3-coder-30b-a3b"].tier == "fast_moe"
    assert by_key_12["gpt-oss-20b"].tier == "fast_moe"
    assert by_key_12["qwen3.6-35b-a3b"].to_dict()["launch_command"] == "spitha launch qwen3.6-35b-a3b"

    # 3. 16GB VRAM + 32GB RAM: 20B MoE fits 100% VRAM (blazing), 35B MoE fast_moe with few CPU layers
    hw_16gb = custom_hardware(vram_gb=16.0, ram_gb=32.0, cpu_threads=8, gpu_name="RTX 4080 16GB")
    recs_16 = recommend_models(hw_16gb, n_ctx=16384)
    by_key_16 = {r.profile.key: r for r in recs_16}
    assert by_key_16["gpt-oss-20b"].tier == "blazing"
    assert by_key_16["qwen3.6-35b-a3b"].tier == "fast_moe"
    assert by_key_16["qwen3.6-35b-a3b"].cpu_moe_layers < by_key_12["qwen3.6-35b-a3b"].cpu_moe_layers

    # 4. 24GB VRAM + 64GB RAM: 35B & 30B MoEs fit 100% VRAM (blazing)!
    hw_24gb = custom_hardware(vram_gb=24.0, ram_gb=64.0, cpu_threads=12, gpu_name="RTX 4090 24GB")
    recs_24 = recommend_models(hw_24gb, n_ctx=16384)
    by_key_24 = {r.profile.key: r for r in recs_24}
    assert by_key_24["qwen3.6-35b-a3b"].tier == "blazing"
    assert by_key_24["qwen3-coder-30b-a3b"].tier == "blazing"
    assert recs_24[0].profile.key == "qwen3.6-35b-a3b"

    # 5. CPU-only 16GB RAM: small 4B-9B runnable in CPU RAM, 30B+ MoEs too_large
    hw_cpu16 = custom_hardware(vram_gb=0.0, ram_gb=16.0, cpu_threads=6)
    recs_cpu16 = recommend_models(hw_cpu16, n_ctx=16384)
    by_key_cpu16 = {r.profile.key: r for r in recs_cpu16}
    assert by_key_cpu16["gemma-4-e4b"].tier == "cpu_only"
    assert by_key_cpu16["qwen3.5-9b"].tier == "cpu_only"
    assert by_key_cpu16["qwen3-coder-30b-a3b"].tier == "too_large"
    assert recs_cpu16[0].tier == "cpu_only"

    # 6. CPU-only 32GB RAM: 35B MoE (~3B active) is cpu_only and ranks ahead of 14B dense!
    hw_cpu32 = custom_hardware(vram_gb=0.0, ram_gb=32.0, cpu_threads=8)
    recs_cpu32 = recommend_models(hw_cpu32, n_ctx=16384)
    by_key_cpu32 = {r.profile.key: r for r in recs_cpu32}
    assert by_key_cpu32["qwen3.6-35b-a3b"].tier == "cpu_only"
    keys_cpu32 = [r.profile.key for r in recs_cpu32]
    assert keys_cpu32.index("qwen3.6-35b-a3b") < keys_cpu32.index("qwen3-14b")




