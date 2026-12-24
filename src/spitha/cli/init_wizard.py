"""Interactive 30-second onboarding wizard and local LLM server discovery for Spitha."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from spitha.cli.banner import render_wordmark
from spitha.cli.themes import resolve_theme
from spitha.config import (
    AgentIdentityConfig,
    SpithaConfig,
    default_config_path,
    save_config,
)
from spitha.tuner.benchmark import inspect_server
from spitha.tuner.hardware import custom_hardware, plan_launch
from spitha.tuner.launcher import render_bash_command, render_powershell_command
from spitha.tuner.scan import recommend_models, scan_hardware

LOCAL_PROBE_TARGETS: tuple[tuple[str, str, str], ...] = (
    ("http://127.0.0.1:8080", "llama-server", "llama-server"),
    ("http://127.0.0.1:8081", "llama-server", "llama-server"),
    ("http://127.0.0.1:1234", "LM Studio", "openai"),
    ("http://127.0.0.1:11434", "Ollama", "openai"),
)

TONE_PRESETS: dict[str, tuple[str, str]] = {
    "1": ("Concise & technical", "Concise, direct, and technical. Lead with answers and code."),
    "2": ("Friendly & collaborative", "Warm, collaborative, and clear while staying practical."),
    "3": ("Ultra-minimal", "Ultra-brief. Output only essential facts, commands, or code."),
    "4": ("Custom", ""),
}

WIZARD_THEMES: tuple[str, ...] = ("auto", "tokyo-night", "catppuccin", "amber", "minimal")


@dataclass(slots=True)
class DetectedServer:
    """A reachable local or remote LLM server discovered during onboarding."""

    base_url: str
    label: str
    backend: str  # "llama-server" | "openai"
    model: str = ""
    n_ctx: int = 0
    latency_ms: float = 0.0
    total_slots: int = 0
    build_info: str = ""


def _extract_first_model_id(data: Any) -> str:
    if isinstance(data, dict):
        items = data.get("data")
        if isinstance(items, list):
            for item in items:
                if isinstance(item, dict) and item.get("id"):
                    return str(item["id"])
        models = data.get("models")
        if isinstance(models, list):
            for item in models:
                if isinstance(item, dict) and item.get("name"):
                    return str(item["name"])
    return ""


async def _probe_endpoint(
    http: httpx.AsyncClient,
    base_url: str,
    label: str,
    expected_backend: str,
    *,
    api_key: str = "",
) -> DetectedServer | None:
    root = base_url.strip().rstrip("/")
    headers: dict[str, str] = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    t0 = time.perf_counter()

    # 1. Try llama-server /props + /health first when expected or unknown
    if expected_backend in ("llama-server", "auto"):
        try:
            props_resp = await http.get(f"{root}/props", headers=headers)
            latency = round((time.perf_counter() - t0) * 1000.0, 1)
            if props_resp.status_code == 200:
                pdata = props_resp.json()
                if isinstance(pdata, dict):
                    model = str(pdata.get("model_alias") or pdata.get("model_path") or "")
                    dgs = pdata.get("default_generation_settings")
                    n_ctx = int(dgs.get("n_ctx", 0) or 0) if isinstance(dgs, dict) else 0
                    total_slots = int(pdata.get("total_slots", 0) or 0)
                    build_info = str(pdata.get("build_info") or "")
                    return DetectedServer(
                        base_url=root,
                        label="llama-server",
                        backend="llama-server",
                        model=model,
                        n_ctx=n_ctx,
                        latency_ms=latency,
                        total_slots=total_slots,
                        build_info=build_info,
                    )
        except (httpx.HTTPError, ValueError):
            pass

        try:
            health_resp = await http.get(f"{root}/health", headers=headers)
            latency = round((time.perf_counter() - t0) * 1000.0, 1)
            if health_resp.status_code in (200, 503):
                hdata = health_resp.json()
                if isinstance(hdata, dict) and "status" in hdata:
                    return DetectedServer(
                        base_url=root,
                        label="llama-server",
                        backend="llama-server",
                        model="local",
                        latency_ms=latency,
                    )
        except (httpx.HTTPError, ValueError):
            pass

    # 2. Try OpenAI-compatible /v1/models (LM Studio, Ollama, vLLM, llama-server)
    try:
        m_resp = await http.get(f"{root}/v1/models", headers=headers)
        latency = round((time.perf_counter() - t0) * 1000.0, 1)
        if m_resp.status_code == 200:
            model = _extract_first_model_id(m_resp.json())
            return DetectedServer(
                base_url=root,
                label=label or "OpenAI-compatible",
                backend=expected_backend if expected_backend != "auto" else "openai",
                model=model or "local",
                latency_ms=latency,
            )
    except (httpx.HTTPError, ValueError):
        pass

    # 3. Ollama native /api/tags fallback
    if label.lower() == "ollama" or ":11434" in root:
        try:
            o_resp = await http.get(f"{root}/api/tags", headers=headers)
            latency = round((time.perf_counter() - t0) * 1000.0, 1)
            if o_resp.status_code == 200:
                model = _extract_first_model_id(o_resp.json())
                return DetectedServer(
                    base_url=root,
                    label="Ollama",
                    backend="openai",
                    model=model or "local",
                    latency_ms=latency,
                )
        except (httpx.HTTPError, ValueError):
            pass

    return None


async def probe_local_servers(
    timeout_s: float = 1.0,
    client: httpx.AsyncClient | None = None,
) -> list[DetectedServer]:
    """Concurrently probe common local LLM server ports (~1s max)."""
    owns_client = client is None
    http = client or httpx.AsyncClient(timeout=httpx.Timeout(timeout_s, connect=timeout_s))
    try:
        tasks = [
            _probe_endpoint(http, url, label, backend)
            for url, label, backend in LOCAL_PROBE_TARGETS
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)
    finally:
        if owns_client:
            await http.aclose()

    detected: list[DetectedServer] = []
    for res in results:
        if isinstance(res, DetectedServer):
            detected.append(res)
    return detected


async def _inspect_custom_url(
    url: str,
    *,
    api_key: str = "",
    timeout_s: float = 3.0,
    client: httpx.AsyncClient | None = None,
) -> DetectedServer | None:
    """Inspect a user-supplied server URL via inspect_server + /v1/models fallback."""
    root = url.strip().rstrip("/")
    try:
        info = await inspect_server(root, client=client, api_key=api_key, timeout_s=timeout_s)
        if info.healthy or info.is_llama_server:
            return DetectedServer(
                base_url=root,
                label="llama-server" if info.is_llama_server else "OpenAI-compatible",
                backend="llama-server" if info.is_llama_server else "auto",
                model=info.model_alias or "",
                n_ctx=info.n_ctx,
                latency_ms=info.latency_ms,
                total_slots=info.total_slots,
                build_info=info.build_info,
            )
    except Exception:
        pass

    owns_client = client is None
    http = client or httpx.AsyncClient(timeout=httpx.Timeout(timeout_s, connect=timeout_s))
    try:
        return await _probe_endpoint(http, root, "OpenAI-compatible", "auto", api_key=api_key)
    finally:
        if owns_client:
            await http.aclose()


def _supports_unicode(console: Console) -> bool:
    return "utf" in (console.encoding or "").lower()


def _ask(
    console: Console,
    prompt_text: str,
    *,
    default: str = "",
    input_fn: Callable[[str], str] | None = None,
) -> str:
    suffix = f" [{default}]" if default else ""
    console.print(f"[bold]{escape(prompt_text)}[/bold][dim]{escape(suffix)}[/dim]: ", end="")
    reader = input_fn or input
    try:
        raw = reader("").strip()
    except (EOFError, KeyboardInterrupt):
        return default
    return raw if raw else default


def _parse_float(raw: str, fallback: float) -> float:
    try:
        val = float(raw.strip())
        return val if val > 0 else fallback
    except ValueError:
        return fallback


def run_init_wizard(
    console: Console,
    *,
    output_path: Path | None = None,
    workspace: Path | None = None,
    non_interactive: bool = False,
    preset_url: str | None = None,
    preset_model: str | None = None,
    preset_agent_name: str | None = None,
    preset_user_name: str | None = None,
    preset_theme: str | None = None,
    input_fn: Callable[[str], str] | None = None,
) -> SpithaConfig:
    """Run the sleek interactive (or --yes non-interactive) Spitha setup wizard."""
    ws = Path(workspace).expanduser() if workspace is not None else Path.cwd()
    target_path = Path(output_path).expanduser() if output_path is not None else default_config_path()
    ascii_only = not _supports_unicode(console)

    initial_theme_name = preset_theme or "auto"
    try:
        theme = resolve_theme(initial_theme_name)
    except ValueError:
        theme = resolve_theme("auto")

    console.print(render_wordmark(theme, width=console.width, ascii_only=ascii_only))
    console.print(
        f"[{theme.muted}]Quick 30-second setup — configure your LLM server, identity & theme.[/{theme.muted}]\n"
    )

    cfg = SpithaConfig(workspace=ws, theme=initial_theme_name)

    # ------------------------------------------------------------------
    # Step 1: Model Server
    # ------------------------------------------------------------------
    console.print(f"[bold {theme.accent}]Step 1/4 · Model Server[/bold {theme.accent}]")
    detected: list[DetectedServer] = []
    if not preset_url:
        detected = asyncio.run(probe_local_servers(timeout_s=1.0))

    if non_interactive:
        if preset_url:
            cfg.server.base_url = preset_url.strip().rstrip("/")
            probed = asyncio.run(_inspect_custom_url(cfg.server.base_url, timeout_s=2.0))
            if probed is not None:
                if probed.model:
                    cfg.server.model = probed.model
                if probed.n_ctx > 0:
                    cfg.context.n_ctx = probed.n_ctx
                cfg.server.backend = probed.backend
        elif detected:
            first = detected[0]
            cfg.server.base_url = first.base_url
            cfg.server.backend = first.backend
            if first.model:
                cfg.server.model = first.model
            if first.n_ctx > 0:
                cfg.context.n_ctx = first.n_ctx
            console.print(
                f"[{theme.success}]Detected {first.label} at {first.base_url} "
                f"({first.latency_ms:.0f}ms)[/{theme.success}]"
            )
        if preset_model:
            cfg.server.model = preset_model.strip()
    elif preset_url:
        cfg.server.base_url = preset_url.strip().rstrip("/")
        probed = asyncio.run(_inspect_custom_url(cfg.server.base_url, timeout_s=2.5))
        if probed is not None:
            console.print(
                f"[{theme.success}]Connected to {probed.label} at {probed.base_url} "
                f"({probed.latency_ms:.0f}ms)[/{theme.success}]"
            )
            if probed.model:
                cfg.server.model = probed.model
            if probed.n_ctx > 0:
                cfg.context.n_ctx = probed.n_ctx
            cfg.server.backend = probed.backend
        if preset_model:
            cfg.server.model = preset_model.strip()
    else:
        opt_num = 1
        for srv in detected:
            details = [srv.label, srv.base_url]
            if srv.model:
                details.append(f"model={srv.model}")
            if srv.n_ctx:
                details.append(f"ctx={srv.n_ctx:,}")
            details.append(f"{srv.latency_ms:.0f}ms")
            console.print(
                f"  [bold {theme.accent}]{opt_num}.[/bold {theme.accent}] "
                f"[{theme.success}]●[/{theme.success}] " + " · ".join(details)
            )
            opt_num += 1

        remote_idx = opt_num
        console.print(
            f"  [bold {theme.accent}]{remote_idx}.[/bold {theme.accent}] "
            "Enter a remote LAN / Tailscale server URL (e.g. http://100.x.x.x:8080)"
        )
        no_server_idx = opt_num + 1
        console.print(
            f"  [bold {theme.accent}]{no_server_idx}.[/bold {theme.accent}] "
            "No server running yet (scan this PC & generate a tuned llama-server command)"
        )

        default_choice = "1" if detected else str(remote_idx)
        choice = _ask(console, "Choose server option", default=default_choice, input_fn=input_fn)

        if choice.isdigit() and 1 <= int(choice) <= len(detected):
            chosen = detected[int(choice) - 1]
            cfg.server.base_url = chosen.base_url
            cfg.server.backend = chosen.backend
            if chosen.model:
                cfg.server.model = chosen.model
            if chosen.n_ctx > 0:
                cfg.context.n_ctx = chosen.n_ctx
            if preset_model:
                cfg.server.model = preset_model.strip()
        elif choice == str(no_server_idx):
            detected_hw = scan_hardware()
            default_vram = f"{detected_hw.vram_gb:g}"
            default_ram = f"{detected_hw.ram_total_gb:g}"
            console.print(
                f"[{theme.muted}]Detected: {escape(detected_hw.gpu_name)} "
                f"({detected_hw.vram_gb:.1f}GB VRAM) · {detected_hw.ram_total_gb:.1f}GB RAM[/{theme.muted}]"
            )
            vram_raw = _ask(
                console,
                "GPU VRAM (GB, 0 for CPU-only)",
                default=default_vram,
                input_fn=input_fn,
            )
            ram_raw = _ask(console, "System RAM (GB)", default=default_ram, input_fn=input_fn)
            try:
                vram_gb = max(0.0, float(vram_raw.strip()))
            except ValueError:
                vram_gb = detected_hw.vram_gb
            ram_gb = _parse_float(ram_raw, max(1.0, detected_hw.ram_total_gb))
            hw = custom_hardware(
                vram_gb=vram_gb,
                ram_gb=ram_gb,
                cpu_threads=detected_hw.recommended_threads,
                gpu_name=detected_hw.gpu_name if vram_gb == detected_hw.vram_gb else (
                    f"Custom GPU ({vram_gb:g}GB)" if vram_gb > 0 else "CPU only"
                ),
            )
            recs = recommend_models(hw, n_ctx=16384, kv_quant="q8_0")
            if recs:
                top_rec = recs[0]
                plan = top_rec.launch_plan
                fit_note = f"{top_rec.fit_label} · "
            else:
                plan = plan_launch("qwen3-8b", hardware=hw, n_ctx=16384, kv_quant="q8_0")
                fit_note = ""
            ps_cmd = render_powershell_command(plan)
            sh_cmd = render_bash_command(plan)
            console.print(
                Panel(
                    f"[bold]Recommended model:[/bold] {escape(plan.model_name)} "
                    f"({escape(fit_note)}~{plan.estimated_vram_gb:.1f}GB VRAM / ~{plan.estimated_ram_gb:.1f}GB RAM)\n\n"
                    f"[bold]Windows PowerShell:[/bold]\n{escape(ps_cmd)}\n\n"
                    f"[bold]Linux / macOS Bash:[/bold]\n{escape(sh_cmd)}\n\n"
                    f"[dim]Tip: run `spitha scan` anytime to inspect all compatible models, or "
                    "`spitha launch hf:org/repo --write-script sh|ps1` for day-0 Hugging Face releases.[/dim]",
                    title="Tuned llama-server Launch Command",
                    border_style=theme.accent,
                )
            )
            cfg.server.base_url = "http://127.0.0.1:8080"
            cfg.server.model = preset_model.strip() if preset_model else "local"
        else:
            entered_url = _ask(
                console,
                "Server URL (e.g. http://100.x.x.x:8081)",
                default="http://127.0.0.1:8080",
                input_fn=input_fn,
            ).rstrip("/")
            cfg.server.base_url = entered_url
            probed = asyncio.run(_inspect_custom_url(entered_url, timeout_s=3.0))
            if probed is not None:
                console.print(
                    f"[{theme.success}]✓ Connected to {probed.label} "
                    f"({probed.latency_ms:.0f}ms"
                    + (f", model={probed.model}" if probed.model else "")
                    + (f", ctx={probed.n_ctx:,}" if probed.n_ctx else "")
                    + f")[/{theme.success}]"
                )
                cfg.server.backend = probed.backend
                if probed.model:
                    cfg.server.model = probed.model
                if probed.n_ctx > 0:
                    cfg.context.n_ctx = probed.n_ctx
            else:
                console.print(
                    f"[{theme.warning}]Server not reachable right now — saving URL anyway.[/{theme.warning}]"
                )
                api_key = _ask(
                    console,
                    "API key (optional, Enter to skip)",
                    default="",
                    input_fn=input_fn,
                )
                if api_key:
                    cfg.server.api_key = api_key
            if preset_model:
                cfg.server.model = preset_model.strip()
            elif not cfg.server.model or cfg.server.model == "local":
                cfg.server.model = _ask(
                    console,
                    "Model alias",
                    default=cfg.server.model or "local",
                    input_fn=input_fn,
                )

    console.print()

    # ------------------------------------------------------------------
    # Step 2: Lightweight Agent Identity
    # ------------------------------------------------------------------
    console.print(f"[bold {theme.accent}]Step 2/4 · Lightweight Agent Identity[/bold {theme.accent}]")
    console.print(f"[{theme.muted}]~40 tokens, frozen in KV cache (0ms overhead)[/{theme.muted}]")

    if non_interactive:
        cfg.agent = AgentIdentityConfig(
            name=(preset_agent_name or "Spitha").strip() or "Spitha",
            user_name=(preset_user_name or "").strip(),
        )
    else:
        agent_name = (
            preset_agent_name.strip()
            if preset_agent_name
            else _ask(console, "Agent name", default="Spitha", input_fn=input_fn)
        )
        user_name = (
            preset_user_name.strip()
            if preset_user_name is not None
            else _ask(console, "Your name (optional, Enter to skip)", default="", input_fn=input_fn)
        )
        console.print(f"[{theme.muted}]Tone presets:[/{theme.muted}]")
        for key, (label, _) in TONE_PRESETS.items():
            console.print(f"  [bold {theme.accent}]{key}.[/bold {theme.accent}] {label}")
        tone_choice = _ask(
            console,
            "Tone preset (Enter for default)",
            default="",
            input_fn=input_fn,
        )
        style_text = ""
        if tone_choice in ("1", "2", "3"):
            style_text = TONE_PRESETS[tone_choice][1]
        elif tone_choice == "4":
            style_text = _ask(
                console,
                "Custom style (short 1-line instruction)",
                default="",
                input_fn=input_fn,
            )
        elif tone_choice:
            style_text = tone_choice

        cfg.agent = AgentIdentityConfig(
            name=agent_name or "Spitha",
            user_name=user_name,
            style=style_text,
        )

    console.print()

    # ------------------------------------------------------------------
    # Step 3: Theme
    # ------------------------------------------------------------------
    console.print(f"[bold {theme.accent}]Step 3/4 · Theme[/bold {theme.accent}]")
    if non_interactive:
        chosen_theme = (preset_theme or "auto").strip().lower()
        try:
            theme = resolve_theme(chosen_theme)
            cfg.theme = chosen_theme
        except ValueError:
            cfg.theme = "auto"
            theme = resolve_theme("auto")
    elif preset_theme:
        try:
            theme = resolve_theme(preset_theme)
            cfg.theme = preset_theme.strip().lower()
        except ValueError:
            cfg.theme = "auto"
            theme = resolve_theme("auto")
    else:
        t_table = Table(box=None, show_header=False, pad_edge=False)
        t_table.add_column("Choice", style=f"bold {theme.accent}", no_wrap=True)
        t_table.add_column("Name", style="bold white", no_wrap=True)
        t_table.add_column("Swatch", no_wrap=True)
        t_table.add_column("Notes", style=theme.muted)

        for idx, tname in enumerate(WIZARD_THEMES, start=1):
            resolved = resolve_theme(tname)
            swatch = Text()
            swatch.append("■■ ", style=resolved.accent)
            swatch.append("■■ ", style=resolved.success)
            swatch.append("■■ ", style=resolved.warning)
            swatch.append("■■", style=resolved.error)
            note = f"auto-detect Omarchy -> {resolved.name}" if tname == "auto" else ""
            t_table.add_row(f"{idx}.", tname, swatch, note)
        console.print(t_table)

        raw_theme = _ask(
            console,
            "Choose theme (number or name)",
            default="auto",
            input_fn=input_fn,
        ).strip().lower()
        if raw_theme.isdigit() and 1 <= int(raw_theme) <= len(WIZARD_THEMES):
            selected_t = WIZARD_THEMES[int(raw_theme) - 1]
        else:
            selected_t = raw_theme or "auto"
        try:
            theme = resolve_theme(selected_t)
            cfg.theme = selected_t
        except ValueError:
            console.print(
                f"[{theme.warning}]Unknown theme {selected_t!r}; defaulting to 'auto'.[/{theme.warning}]"
            )
            cfg.theme = "auto"
            theme = resolve_theme("auto")

    console.print()

    # ------------------------------------------------------------------
    # Step 4: Save & Ready Card
    # ------------------------------------------------------------------
    saved = save_config(cfg, target_path)
    ok_glyph = "OK" if ascii_only else "✓"
    identity_line = cfg.agent.name
    if cfg.agent.user_name:
        identity_line += f" (user: {cfg.agent.user_name})"
    if cfg.agent.style:
        identity_line += f" · {cfg.agent.style}"

    ready_body = Text()
    ready_body.append(f"{ok_glyph} Saved config: ", style=f"bold {theme.success}")
    ready_body.append(f"{saved}\n", style="white")
    ready_body.append("  Server:   ", style=theme.muted)
    ready_body.append(f"{cfg.server.base_url} (model={cfg.server.model}, ctx={cfg.context.n_ctx:,})\n", style="white")
    ready_body.append("  Identity: ", style=theme.muted)
    ready_body.append(f"{identity_line}\n", style=theme.accent_dim)
    ready_body.append("  Theme:    ", style=theme.muted)
    ready_body.append(f"{cfg.theme}\n\n", style=theme.accent)
    ready_body.append("Next: ", style=theme.muted)
    ready_body.append("spitha chat", style=f"bold {theme.accent}")
    ready_body.append("  ·  ", style=theme.muted)
    ready_body.append("spitha doctor", style="white")
    ready_body.append("  ·  ", style=theme.muted)
    ready_body.append("spitha discover --new --moe", style="white")

    console.print(
        Panel(
            ready_body,
            title="Spitha Ready",
            border_style=theme.success,
            padding=(0, 1),
        )
    )
    return cfg


__all__ = [
    "DetectedServer",
    "LOCAL_PROBE_TARGETS",
    "TONE_PRESETS",
    "WIZARD_THEMES",
    "probe_local_servers",
    "run_init_wizard",
]
