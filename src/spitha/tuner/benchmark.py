"""Live KV-cached multi-turn benchmark and auto-tuning advisor for llama-server."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any

import httpx

# Static, byte-for-byte immutable system prompt used during benchmarking to verify
# KV-cache prefix hits across turns (realistic size for an agent system prompt).
_BENCH_SYSTEM_PROMPT = (
    "You are Spitha, a fast local coding and systems engineering assistant running on llama-server.\n"
    "Rules:\n"
    "1. Always give concise, accurate, directly actionable technical answers.\n"
    "2. Prefer standard library solutions and cross-platform Linux/Windows compatibility.\n"
    "3. When analyzing performance, cite concrete memory, latency, and throughput numbers.\n"
    "4. Keep responses brief (2-4 sentences) so turn latency remains low.\n"
    "5. Follow deterministic formatting without unnecessary filler.\n"
    "Context: The user is benchmarking multi-turn KV prefix caching on a local RTX 4070 SUPER "
    "12GB VRAM + 64GB DDR5 RAM workstation running a 30B Mixture-of-Experts model via llama-server "
    "with Flash Attention, quantized KV cache, single slot allocation (-np 1), and prefix reuse."
)

_BENCH_USER_PROMPTS: tuple[str, ...] = (
    "Briefly explain in two sentences why keeping attention and KV cache in VRAM makes MoE CPU offloading fast.",
    "Building on that, why does -np 1 improve context capacity compared to -np 4?",
    "How does immutable system prompt prefixing avoid re-prefilling earlier turns?",
    "Summarize the three most important llama-server flags for a 12GB GPU in one concise bullet list.",
    "What metric confirms that llama-server reused the KV cache on warm turns?",
    "Give one tip for keeping tool outputs from blowing up the context window.",
)


@dataclass(slots=True)
class ServerInfo:
    """Server health, capabilities, and configuration inspected from llama-server."""

    base_url: str
    healthy: bool = False
    health_status: str = "unknown"
    is_llama_server: bool = False
    model_alias: str = ""
    model_path: str = ""
    build_info: str = ""
    n_ctx: int = 0
    total_slots: int = 0
    latency_ms: float = 0.0
    props: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class TurnBenchResult:
    """Measured telemetry for a single turn of the KV-cache benchmark."""

    turn: int
    ttft_ms: float
    total_ms: float
    prompt_tokens: int
    cached_tokens: int
    generated_tokens: int
    prompt_tps: float
    gen_tps: float
    cache_hit_ratio: float


@dataclass(slots=True)
class BenchmarkResult:
    """Aggregated multi-turn KV-cached benchmark metrics and tuning recommendations."""

    base_url: str
    model: str
    slot_id: int
    server_info: ServerInfo
    turns: list[TurnBenchResult]
    cold_ttft_ms: float
    cold_prompt_tps: float
    warm_avg_ttft_ms: float
    warm_avg_cache_hit_ratio: float
    avg_gen_tps: float
    speedup_factor: float
    suggestions: list[str] = field(default_factory=list)


def _normalize_base_url(base_url: str) -> str:
    return base_url.strip().rstrip("/")


def _auth_headers(api_key: str) -> dict[str, str]:
    headers: dict[str, str] = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


async def inspect_server(
    base_url: str,
    *,
    client: httpx.AsyncClient | None = None,
    api_key: str = "",
    timeout_s: float = 15.0,
) -> ServerInfo:
    """Inspect a running llama-server via `/health` and `/props`."""
    root = _normalize_base_url(base_url)
    headers = _auth_headers(api_key)
    owns_client = client is None
    http = client or httpx.AsyncClient(timeout=timeout_s)

    info = ServerInfo(base_url=root)
    try:
        t0 = time.perf_counter()
        try:
            health_resp = await http.get(f"{root}/health", headers=headers)
            info.latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            if health_resp.status_code == 200:
                info.healthy = True
                try:
                    hdata = health_resp.json()
                    info.health_status = str(hdata.get("status", "ok"))
                except ValueError:
                    info.health_status = "ok"
            else:
                info.health_status = f"http-{health_resp.status_code}"
        except httpx.HTTPError as exc:
            info.latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            info.health_status = f"error: {exc}"

        try:
            props_resp = await http.get(f"{root}/props", headers=headers)
            if props_resp.status_code == 200:
                pdata = props_resp.json()
                if isinstance(pdata, dict):
                    info.is_llama_server = True
                    info.props = pdata
                    info.total_slots = int(pdata.get("total_slots", 0) or 0)
                    info.model_path = str(pdata.get("model_path") or "")
                    info.build_info = str(pdata.get("build_info") or "")
                    info.model_alias = str(
                        pdata.get("model_alias") or pdata.get("model_path") or ""
                    )
                    default_gen = pdata.get("default_generation_settings")
                    if isinstance(default_gen, dict):
                        info.n_ctx = int(default_gen.get("n_ctx", 0) or 0)
                    if not info.healthy:
                        info.healthy = True
                        info.health_status = "ok"
        except (httpx.HTTPError, ValueError):
            pass

        # Fallback to /slots if n_ctx or total_slots was not reported in /props.
        if info.n_ctx == 0 or info.total_slots == 0:
            try:
                slots_resp = await http.get(f"{root}/slots", headers=headers)
                if slots_resp.status_code == 200:
                    sdata = slots_resp.json()
                    if isinstance(sdata, list) and sdata:
                        info.is_llama_server = True
                        if info.total_slots == 0:
                            info.total_slots = len(sdata)
                        if info.n_ctx == 0 and isinstance(sdata[0], dict):
                            info.n_ctx = int(sdata[0].get("n_ctx", 0) or 0)
            except (httpx.HTTPError, ValueError):
                pass
    finally:
        if owns_client:
            await http.aclose()

    return info


def _parse_turn_metrics(
    *,
    turn: int,
    timings: dict[str, Any] | None,
    usage: dict[str, Any] | None,
    text_chunks: int,
    ttft_ms_client: float,
    total_ms_client: float,
) -> TurnBenchResult:
    """Combine llama-server `timings` (when present) with client-side fallback measurements."""
    t = timings or {}
    u = usage or {}

    cached_tokens = int(t.get("cache_n", 0) or 0)
    prompt_tokens = int(t.get("prompt_n", 0) or 0)
    generated_tokens = int(t.get("predicted_n", 0) or 0)

    if cached_tokens == 0 and isinstance(u.get("prompt_tokens_details"), dict):
        cached_tokens = int(u["prompt_tokens_details"].get("cached_tokens", 0) or 0)

    if prompt_tokens == 0 and u.get("prompt_tokens") is not None:
        raw_prompt = int(u.get("prompt_tokens", 0) or 0)
        prompt_tokens = max(0, raw_prompt - cached_tokens)

    if generated_tokens == 0:
        if u.get("completion_tokens") is not None:
            generated_tokens = int(u.get("completion_tokens", 0) or 0)
        else:
            generated_tokens = text_chunks

    prompt_ms = float(t.get("prompt_ms", 0.0) or 0.0)
    predicted_ms = float(t.get("predicted_ms", 0.0) or 0.0)
    prompt_tps = float(t.get("prompt_per_second", 0.0) or 0.0)
    gen_tps = float(t.get("predicted_per_second", 0.0) or 0.0)

    # Prefer server prompt_ms for TTFT when available and plausible; else client TTFT.
    ttft_ms = prompt_ms if prompt_ms > 0.0 else ttft_ms_client

    if prompt_tps <= 0.0 and prompt_tokens > 0 and ttft_ms > 0.0:
        prompt_tps = prompt_tokens / (ttft_ms / 1000.0)

    if gen_tps <= 0.0 and generated_tokens > 0:
        gen_window_ms = predicted_ms if predicted_ms > 0.0 else max(1.0, total_ms_client - ttft_ms_client)
        gen_tps = generated_tokens / (gen_window_ms / 1000.0)

    denom = cached_tokens + prompt_tokens
    cache_hit_ratio = (cached_tokens / denom) if denom > 0 else 0.0

    return TurnBenchResult(
        turn=turn,
        ttft_ms=round(ttft_ms, 2),
        total_ms=round(total_ms_client, 2),
        prompt_tokens=prompt_tokens,
        cached_tokens=cached_tokens,
        generated_tokens=generated_tokens,
        prompt_tps=round(prompt_tps, 2),
        gen_tps=round(gen_tps, 2),
        cache_hit_ratio=round(cache_hit_ratio, 4),
    )


async def _run_single_turn(
    http: httpx.AsyncClient,
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    turn: int,
) -> tuple[TurnBenchResult, str]:
    """Execute one chat completion turn (streaming SSE or JSON fallback) and collect timings."""
    t_start = time.perf_counter()
    first_token_at: float | None = None
    content_parts: list[str] = []
    timings: dict[str, Any] | None = None
    usage: dict[str, Any] | None = None
    chunk_count = 0

    async with http.stream("POST", url, headers=headers, json=payload) as resp:
        resp.raise_for_status()
        content_type = resp.headers.get("content-type", "").lower()

        if "text/event-stream" in content_type:
            async for raw_line in resp.aiter_lines():
                line = raw_line.strip()
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    event = json.loads(data_str)
                except ValueError:
                    continue

                if isinstance(event.get("timings"), dict):
                    timings = event["timings"]
                if isinstance(event.get("usage"), dict):
                    usage = event["usage"]

                choices = event.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    piece = delta.get("content") or delta.get("reasoning_content") or ""
                    if piece:
                        if first_token_at is None:
                            first_token_at = time.perf_counter()
                        chunk_count += 1
                        if delta.get("content"):
                            content_parts.append(str(delta["content"]))
        else:
            raw_body = await resp.aread()
            first_token_at = time.perf_counter()
            data = json.loads(raw_body.decode("utf-8"))
            if isinstance(data.get("timings"), dict):
                timings = data["timings"]
            if isinstance(data.get("usage"), dict):
                usage = data["usage"]
            choices = data.get("choices") or []
            if choices:
                msg = choices[0].get("message") or {}
                text = str(msg.get("content") or "")
                if text:
                    content_parts.append(text)
                    chunk_count = max(1, len(text.split()))

    t_end = time.perf_counter()
    total_ms = (t_end - t_start) * 1000.0
    ttft_ms_client = ((first_token_at - t_start) * 1000.0) if first_token_at is not None else total_ms

    result = _parse_turn_metrics(
        turn=turn,
        timings=timings,
        usage=usage,
        text_chunks=chunk_count,
        ttft_ms_client=ttft_ms_client,
        total_ms_client=total_ms,
    )
    assistant_text = "".join(content_parts).strip() or "Acknowledged."
    return result, assistant_text


async def benchmark_server(
    base_url: str,
    model: str = "local",
    slot_id: int = 0,
    turns: int = 4,
    *,
    client: httpx.AsyncClient | None = None,
    api_key: str = "",
    max_tokens: int = 96,
    timeout_s: float = 120.0,
) -> BenchmarkResult:
    """Run a realistic multi-turn KV-cached agent benchmark against a live llama-server.

    Inspects `/health` and `/props`, then runs `turns` append-only conversation turns with a
    static system prompt, `cache_prompt: true`, and `id_slot: slot_id` to measure:
      - Turn 1 cold prefill tok/s & TTFT
      - Turns 2..N warm KV-cached TTFT & KV cache hit % (`cache_n / (cache_n + prompt_n)`)
      - Steady-state generation tok/s
    """
    if turns < 1:
        raise ValueError(f"turns must be >= 1, got {turns}")

    root = _normalize_base_url(base_url)
    headers = _auth_headers(api_key)
    owns_client = client is None
    http = client or httpx.AsyncClient(timeout=timeout_s)

    try:
        server_info = await inspect_server(root, client=http, api_key=api_key, timeout_s=timeout_s)
        messages: list[dict[str, str]] = [{"role": "system", "content": _BENCH_SYSTEM_PROMPT}]
        turn_results: list[TurnBenchResult] = []
        chat_url = f"{root}/v1/chat/completions"

        for idx in range(turns):
            prompt_text = _BENCH_USER_PROMPTS[idx % len(_BENCH_USER_PROMPTS)]
            if idx >= len(_BENCH_USER_PROMPTS):
                prompt_text = f"Follow-up #{idx + 1}: {prompt_text}"
            messages.append({"role": "user", "content": prompt_text})

            payload: dict[str, Any] = {
                "model": model,
                "messages": list(messages),
                "stream": True,
                "stream_options": {"include_usage": True},
                "temperature": 0.0,
                "max_tokens": max_tokens,
                "cache_prompt": True,
                "id_slot": slot_id,
                "timings_per_token": False,
            }

            turn_res, assistant_reply = await _run_single_turn(
                http=http,
                url=chat_url,
                headers=headers,
                payload=payload,
                turn=idx + 1,
            )
            turn_results.append(turn_res)
            messages.append({"role": "assistant", "content": assistant_reply})
    finally:
        if owns_client:
            await http.aclose()

    cold = turn_results[0]
    warm_turns = turn_results[1:] if len(turn_results) > 1 else turn_results

    warm_avg_ttft_ms = round(sum(t.ttft_ms for t in warm_turns) / len(warm_turns), 2)
    warm_avg_cache_hit = round(sum(t.cache_hit_ratio for t in warm_turns) / len(warm_turns), 4)
    avg_gen_tps = round(sum(t.gen_tps for t in turn_results) / len(turn_results), 2)
    speedup = round(cold.ttft_ms / warm_avg_ttft_ms, 2) if warm_avg_ttft_ms > 0.0 else 1.0

    bench = BenchmarkResult(
        base_url=root,
        model=model,
        slot_id=slot_id,
        server_info=server_info,
        turns=turn_results,
        cold_ttft_ms=cold.ttft_ms,
        cold_prompt_tps=cold.prompt_tps,
        warm_avg_ttft_ms=warm_avg_ttft_ms,
        warm_avg_cache_hit_ratio=warm_avg_cache_hit,
        avg_gen_tps=avg_gen_tps,
        speedup_factor=speedup,
    )
    bench.suggestions = suggest_tuning(bench, current_n_ctx=server_info.n_ctx or None)
    return bench


def suggest_tuning(
    bench_result: BenchmarkResult,
    current_n_ctx: int | None = None,
) -> list[str]:
    """Produce actionable llama-server tuning recommendations from benchmark telemetry."""
    advice: list[str] = []
    info = bench_result.server_info
    effective_ctx = current_n_ctx if current_n_ctx is not None else info.n_ctx

    if not info.healthy:
        advice.append(
            f"Server health check reported '{info.health_status}'. Verify llama-server is running "
            "and reachable over localhost, LAN, or Tailscale."
        )

    if info.total_slots > 1:
        advice.append(
            f"Server has {info.total_slots} parallel slots (`-np {info.total_slots}`), which splits "
            "your KV cache VRAM across idle slots and hurts cache locality. Restart with `-np 1`."
        )

    if len(bench_result.turns) >= 2 and bench_result.warm_avg_cache_hit_ratio < 0.80:
        pct = bench_result.warm_avg_cache_hit_ratio * 100.0
        advice.append(
            f"Warm KV cache hit ratio is low ({pct:.1f}% < 80%). Ensure llama-server is launched "
            "with `--cache-reuse 256` and `-np 1`, client sends `cache_prompt: true` + `id_slot: 0`, "
            "and no dynamic text (like timestamps) mutates the system prompt."
        )

    if bench_result.avg_gen_tps > 0.0 and bench_result.avg_gen_tps < 20.0:
        advice.append(
            f"Generation speed is low ({bench_result.avg_gen_tps:.1f} tok/s). Lower `--n-cpu-moe` "
            "to keep more MoE expert layers in VRAM, switch from Q4_K_M to `IQ4_XS` (~2GB smaller), "
            "or quantize KV cache with `-fa on -ctk q8_0 -ctv q8_0` (or `q4_0`)."
        )
    elif bench_result.avg_gen_tps > 0.0 and bench_result.avg_gen_tps < 35.0:
        advice.append(
            f"Generation speed is moderate ({bench_result.avg_gen_tps:.1f} tok/s). Try lowering "
            "`--n-cpu-moe` by 2-4 layers if VRAM headroom allows, or test `IQ4_XS` / `-ctk q4_0 -ctv q4_0`."
        )

    if bench_result.cold_ttft_ms > 5000.0 or (
        0.0 < bench_result.cold_prompt_tps < 200.0
    ):
        advice.append(
            f"Cold prefill is slow ({bench_result.cold_ttft_ms:.0f}ms, "
            f"{bench_result.cold_prompt_tps:.1f} tok/s). Verify `-fa on`, `-ngl 99`, "
            "`--batch-size 2048 --ubatch-size 512` so attention and prefill run on GPU."
        )

    if effective_ctx and effective_ctx >= 32768 and (
        bench_result.warm_avg_ttft_ms > 2000.0
        or (0.0 < bench_result.avg_gen_tps < 25.0)
    ):
        advice.append(
            f"Large context (`-c {effective_ctx}`) consumes extra VRAM on 12GB GPUs. "
            'Consider `-ctk q4_0 -ctv q4_0`, `-ot ".ffn_.*_exps.=CPU"`, or lowering `-c` to 16384.'
        )

    if info.latency_ms > 80.0:
        advice.append(
            f"Network RTT to {bench_result.base_url} is {info.latency_ms:.0f}ms. "
            "Prefer a direct LAN IP or direct Tailscale peer connection (avoid DERP relay)."
        )

    if not advice:
        advice.append(
            f"Well-tuned! Warm KV cache hit is {bench_result.warm_avg_cache_hit_ratio * 100:.1f}% "
            f"with {bench_result.avg_gen_tps:.1f} tok/s decode and {bench_result.warm_avg_ttft_ms:.0f}ms warm TTFT."
        )

    return advice


__all__ = [
    "BenchmarkResult",
    "ServerInfo",
    "TurnBenchResult",
    "benchmark_server",
    "inspect_server",
    "suggest_tuning",
]
