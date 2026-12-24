"""Async LLM client with first-class llama-server KV caching and OpenAI compatibility."""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator
from typing import Any

import httpx

from spitha.config import ServerConfig, SpithaConfig
from spitha.types import Message, StreamEvent, ToolCall, ToolSpec, TurnTimings

_LLAMA_ONLY_KEYS = ("cache_prompt", "id_slot", "timings_per_token", "stream_options")


class LLMError(RuntimeError):
    """Raised when the LLM server returns an unrecoverable error."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


def _safe_json_loads(raw: str) -> dict[str, Any]:
    """Parse tool-call JSON arguments robustly."""
    text = raw.strip()
    if not text:
        return {}
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
        return {"value": parsed}
    except json.JSONDecodeError:
        return {"_raw": text}


def _extract_n_ctx(data: Any) -> int | None:
    """Extract context length from llama-server /props or /slots payloads."""
    if isinstance(data, dict):
        dgs = data.get("default_generation_settings")
        if isinstance(dgs, dict) and isinstance(dgs.get("n_ctx"), int):
            return int(dgs["n_ctx"])
        if isinstance(data.get("n_ctx"), int):
            return int(data["n_ctx"])
    elif isinstance(data, list) and data:
        first = data[0]
        if isinstance(first, dict) and isinstance(first.get("n_ctx"), int):
            return int(first["n_ctx"])
    return None


class LLMClient:
    """Async httpx streaming client optimized for llama-server and OpenAI-compatible APIs."""

    def __init__(
        self,
        config: ServerConfig | SpithaConfig,
        *,
        temperature: float = 0.6,
        top_p: float = 0.95,
        extra_body: dict[str, Any] | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        if isinstance(config, SpithaConfig):
            self.config = config.server
            self.temperature = config.temperature
            self.top_p = config.top_p
            self.extra_body: dict[str, Any] = dict(config.extra_body)
            if extra_body:
                self.extra_body.update(extra_body)
        else:
            self.config = config
            self.temperature = temperature
            self.top_p = top_p
            self.extra_body = dict(extra_body) if extra_body else {}

        self.base_url = self.config.base_url.rstrip("/")
        self._detected_backend: str | None = (
            self.config.backend if self.config.backend in ("llama-server", "openai") else None
        )
        self._detected_n_ctx: int | None = None
        self._transport = transport

        headers: dict[str, str] = {"Accept": "application/json"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"

        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            headers=headers,
            timeout=httpx.Timeout(self.config.timeout_s, connect=15.0),
            transport=transport,
        )

    @property
    def backend(self) -> str:
        """Return currently detected or configured backend ('llama-server' or 'openai')."""
        return self._detected_backend or self.config.backend

    @property
    def detected_n_ctx(self) -> int | None:
        """Return context window size detected from the server, if known."""
        return self._detected_n_ctx

    async def __aenter__(self) -> LLMClient:
        return self

    async def __aexit__(self, *_: Any) -> None:
        await self.close()

    async def close(self) -> None:
        """Close the underlying async HTTP client."""
        await self._client.aclose()

    async def health(self) -> dict[str, Any]:
        """Query llama-server `/health` endpoint."""
        resp = await self._client.get("/health", timeout=10.0)
        if resp.status_code in (200, 503):
            try:
                data = resp.json()
                if isinstance(data, dict):
                    data.setdefault("http_status", resp.status_code)
                    return data
            except ValueError:
                pass
            return {"status": "ok" if resp.status_code == 200 else "loading", "http_status": resp.status_code}
        resp.raise_for_status()
        return {"status": "ok", "http_status": resp.status_code}

    async def props(self) -> dict[str, Any]:
        """Query llama-server `/props` endpoint and cache detected `n_ctx`."""
        resp = await self._client.get("/props", timeout=10.0)
        resp.raise_for_status()
        data = resp.json()
        if isinstance(data, dict):
            n_ctx = _extract_n_ctx(data)
            if n_ctx is not None:
                self._detected_n_ctx = n_ctx
            self._detected_backend = "llama-server"
            return data
        return {}

    async def slots(self) -> list[dict[str, Any]]:
        """Query llama-server `/slots` endpoint."""
        resp = await self._client.get("/slots", timeout=10.0)
        resp.raise_for_status()
        data = resp.json()
        if isinstance(data, list):
            n_ctx = _extract_n_ctx(data)
            if n_ctx is not None and self._detected_n_ctx is None:
                self._detected_n_ctx = n_ctx
            return [item for item in data if isinstance(item, dict)]
        return []

    async def list_models(self) -> list[str]:
        """Fetch available model IDs from `/v1/models`."""
        resp = await self._client.get("/v1/models", timeout=10.0)
        resp.raise_for_status()
        data = resp.json()
        items = data.get("data", []) if isinstance(data, dict) else []
        return [str(m["id"]) for m in items if isinstance(m, dict) and "id" in m]

    async def detect_backend(self) -> str:
        """Auto-detect whether the target server is `llama-server` or generic `openai`."""
        if self._detected_backend is not None:
            return self._detected_backend

        # 1. Try /props (definitive llama-server endpoint)
        try:
            resp = await self._client.get("/props", timeout=5.0)
            if resp.status_code == 200:
                data = resp.json()
                if isinstance(data, dict):
                    n_ctx = _extract_n_ctx(data)
                    if n_ctx is not None:
                        self._detected_n_ctx = n_ctx
                    self._detected_backend = "llama-server"
                    return self._detected_backend
        except (httpx.HTTPError, ValueError):
            pass

        # 2. Try /health (llama-server returns {"status": "ok" | "loading model"})
        try:
            resp = await self._client.get("/health", timeout=5.0)
            if resp.status_code in (200, 503):
                data = resp.json()
                if isinstance(data, dict) and "status" in data:
                    self._detected_backend = "llama-server"
                    return self._detected_backend
        except (httpx.HTTPError, ValueError):
            pass

        self._detected_backend = "openai"
        return self._detected_backend

    async def detect_n_ctx(self) -> int | None:
        """Query server for configured `n_ctx` via `/props` or `/slots`."""
        if self._detected_n_ctx is not None:
            return self._detected_n_ctx
        try:
            await self.props()
            if self._detected_n_ctx is not None:
                return self._detected_n_ctx
        except (httpx.HTTPError, ValueError):
            pass
        try:
            await self.slots()
        except (httpx.HTTPError, ValueError):
            pass
        return self._detected_n_ctx

    def _build_payload(
        self,
        messages: list[dict[str, Any]] | list[Message],
        tools: list[dict[str, Any]] | list[ToolSpec] | None,
        *,
        use_llama_fields: bool,
        temperature: float | None,
        top_p: float | None,
        max_tokens: int | None,
        extra_body: dict[str, Any] | None,
    ) -> dict[str, Any]:
        serialized_messages = [
            m.to_openai_dict() if isinstance(m, Message) else m for m in messages
        ]
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": serialized_messages,
            "stream": True,
            "temperature": self.temperature if temperature is None else temperature,
            "top_p": self.top_p if top_p is None else top_p,
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens

        if tools:
            serialized_tools = [
                t.to_openai_tool() if isinstance(t, ToolSpec) else t for t in tools
            ]
            payload["tools"] = serialized_tools
            payload["tool_choice"] = "auto"

        if use_llama_fields:
            payload["cache_prompt"] = self.config.cache_prompt
            payload["id_slot"] = self.config.slot_id
            payload["timings_per_token"] = False
            payload["stream_options"] = {"include_usage": True}

        if self.extra_body:
            payload.update(self.extra_body)
        if extra_body:
            payload.update(extra_body)

        return payload

    async def stream_chat(
        self,
        messages: list[dict[str, Any]] | list[Message],
        tools: list[dict[str, Any]] | list[ToolSpec] | None = None,
        *,
        temperature: float | None = None,
        top_p: float | None = None,
        max_tokens: int | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> AsyncIterator[StreamEvent]:
        """Stream a chat completion, yielding tokens, reasoning, timings, and done events."""
        backend = await self.detect_backend()
        use_llama = backend == "llama-server"

        payload = self._build_payload(
            messages,
            tools,
            use_llama_fields=use_llama,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            extra_body=extra_body,
        )

        # Retry once without llama-server-specific fields if a generic proxy rejects them (400/422).
        for attempt in range(2):
            t_start = time.perf_counter()
            t_first_token: float | None = None
            generated_chunks = 0
            finish_reason: str | None = None
            raw_timings: dict[str, Any] | None = None
            raw_usage: dict[str, Any] | None = None
            pending_tool_calls: dict[int, dict[str, str]] = {}

            async with self._client.stream(
                "POST", "/v1/chat/completions", json=payload
            ) as resp:
                if resp.status_code in (400, 422) and use_llama and attempt == 0:
                    await resp.aread()
                    use_llama = False
                    self._detected_backend = "openai"
                    for key in _LLAMA_ONLY_KEYS:
                        payload.pop(key, None)
                    continue

                if resp.status_code >= 400:
                    body = (await resp.aread()).decode("utf-8", errors="replace")
                    raise LLMError(
                        f"LLM server error ({resp.status_code}): {body[:500]}",
                        status_code=resp.status_code,
                    )

                async for line in resp.aiter_lines():
                    if not line:
                        continue
                    if line.startswith(":"):
                        continue
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if not data_str:
                        continue
                    if data_str == "[DONE]":
                        break

                    try:
                        chunk = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue

                    if not isinstance(chunk, dict):
                        continue

                    if isinstance(chunk.get("timings"), dict):
                        raw_timings = chunk["timings"]
                    if isinstance(chunk.get("usage"), dict):
                        raw_usage = chunk["usage"]

                    choices = chunk.get("choices")
                    if not isinstance(choices, list) or not choices:
                        continue

                    choice = choices[0]
                    if not isinstance(choice, dict):
                        continue

                    if choice.get("finish_reason") is not None:
                        finish_reason = str(choice["finish_reason"])

                    delta = choice.get("delta")
                    if not isinstance(delta, dict):
                        continue

                    reasoning = delta.get("reasoning_content") or delta.get("reasoning")
                    if isinstance(reasoning, str) and reasoning:
                        if t_first_token is None:
                            t_first_token = time.perf_counter()
                        generated_chunks += 1
                        yield StreamEvent(kind="reasoning", text=reasoning)

                    content = delta.get("content")
                    if isinstance(content, str) and content:
                        if t_first_token is None:
                            t_first_token = time.perf_counter()
                        generated_chunks += 1
                        yield StreamEvent(kind="token", text=content)

                    delta_tcs = delta.get("tool_calls")
                    if isinstance(delta_tcs, list):
                        if t_first_token is None:
                            t_first_token = time.perf_counter()
                        generated_chunks += 1
                        for tc_delta in delta_tcs:
                            if not isinstance(tc_delta, dict):
                                continue
                            idx = int(tc_delta.get("index", 0))
                            entry = pending_tool_calls.setdefault(
                                idx, {"id": "", "name": "", "arguments": ""}
                            )
                            if tc_delta.get("id"):
                                entry["id"] = str(tc_delta["id"])
                            func = tc_delta.get("function")
                            if isinstance(func, dict):
                                if func.get("name"):
                                    entry["name"] += str(func["name"])
                                if func.get("arguments"):
                                    entry["arguments"] += str(func["arguments"])

            t_end = time.perf_counter()
            timings = self._build_timings(
                raw_timings=raw_timings,
                raw_usage=raw_usage,
                t_start=t_start,
                t_first_token=t_first_token,
                t_end=t_end,
                generated_chunks=generated_chunks,
            )

            parsed_tool_calls: list[ToolCall] = []
            for idx in sorted(pending_tool_calls):
                entry = pending_tool_calls[idx]
                if not entry["name"]:
                    continue
                tc_id = entry["id"] or f"call_{idx}"
                parsed_tool_calls.append(
                    ToolCall(
                        id=tc_id,
                        name=entry["name"],
                        arguments=_safe_json_loads(entry["arguments"]),
                    )
                )

            yield StreamEvent(kind="timings", timings=timings)
            yield StreamEvent(
                kind="done",
                timings=timings,
                metadata={
                    "tool_calls": parsed_tool_calls,
                    "finish_reason": finish_reason,
                },
            )
            return

    @staticmethod
    def _build_timings(
        *,
        raw_timings: dict[str, Any] | None,
        raw_usage: dict[str, Any] | None,
        t_start: float,
        t_first_token: float | None,
        t_end: float,
        generated_chunks: int,
    ) -> TurnTimings:
        total_ms = max(0.0, (t_end - t_start) * 1000.0)
        client_ttft_ms = (
            max(0.0, (t_first_token - t_start) * 1000.0)
            if t_first_token is not None
            else total_ms
        )
        gen_elapsed_s = max(0.0, t_end - (t_first_token or t_start))

        cached_tokens = 0
        prompt_tokens = 0
        generated_tokens = 0
        prompt_tps = 0.0
        gen_tps = 0.0
        ttft_ms = client_ttft_ms

        if raw_timings:
            cache_n = int(raw_timings.get("cache_n", 0) or 0)
            prompt_n = int(raw_timings.get("prompt_n", 0) or 0)
            predicted_n = int(raw_timings.get("predicted_n", 0) or 0)
            prompt_ms = float(raw_timings.get("prompt_ms", 0.0) or 0.0)
            predicted_ms = float(raw_timings.get("predicted_ms", 0.0) or 0.0)

            cached_tokens = cache_n
            prompt_tokens = cache_n + prompt_n
            generated_tokens = predicted_n
            prompt_tps = float(raw_timings.get("prompt_per_second", 0.0) or 0.0)
            if prompt_tps <= 0.0 and prompt_n > 0 and prompt_ms > 0.0:
                prompt_tps = prompt_n / (prompt_ms / 1000.0)

            gen_tps = float(raw_timings.get("predicted_per_second", 0.0) or 0.0)
            if gen_tps <= 0.0 and predicted_n > 0 and predicted_ms > 0.0:
                gen_tps = predicted_n / (predicted_ms / 1000.0)

            if ttft_ms <= 0.0 and prompt_ms > 0.0:
                ttft_ms = prompt_ms

        if raw_usage:
            usage_prompt = int(raw_usage.get("prompt_tokens", 0) or 0)
            usage_completion = int(raw_usage.get("completion_tokens", 0) or 0)
            details = raw_usage.get("prompt_tokens_details")
            usage_cached = (
                int(details.get("cached_tokens", 0) or 0)
                if isinstance(details, dict)
                else 0
            )
            if prompt_tokens == 0 and usage_prompt > 0:
                prompt_tokens = usage_prompt
            if cached_tokens == 0 and usage_cached > 0:
                cached_tokens = usage_cached
            if generated_tokens == 0 and usage_completion > 0:
                generated_tokens = usage_completion

        if generated_tokens == 0 and generated_chunks > 0:
            generated_tokens = generated_chunks

        if gen_tps <= 0.0 and generated_tokens > 0 and gen_elapsed_s > 0.0:
            gen_tps = generated_tokens / gen_elapsed_s

        cache_hit_ratio = (
            min(1.0, cached_tokens / prompt_tokens) if prompt_tokens > 0 else 0.0
        )

        return TurnTimings(
            ttft_ms=round(ttft_ms, 2),
            prompt_tokens=prompt_tokens,
            cached_tokens=cached_tokens,
            generated_tokens=generated_tokens,
            prompt_tps=round(prompt_tps, 2),
            gen_tps=round(gen_tps, 2),
            total_ms=round(total_ms, 2),
            cache_hit_ratio=round(cache_hit_ratio, 4),
        )


__all__ = ["LLMClient", "LLMError"]
