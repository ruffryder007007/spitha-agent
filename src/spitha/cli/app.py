"""Spitha Typer CLI — chat, ask, launch, profiles, bench, doctor, memory, config."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Annotated, Any

import httpx
import typer
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table

from spitha.agent.loop import AgentLoop
from spitha.cli.init_wizard import run_init_wizard
from spitha.cli.themes import resolve_theme
from spitha.cli.tui import SpithaTUI, format_telemetry_bar
from spitha.config import (
    SpithaConfig,
    config_exists,
    config_to_dict,
    default_config_path,
    load_config,
    save_default_config,
)
from spitha.context.manager import ContextManager, build_system_prompt
from spitha.llm.client import LLMClient
from spitha.memory.store import MemoryStore
from spitha.memory.tools import build_memory_tools
from spitha.tools.mcp import MCPManager
from spitha.tools.registry import create_default_registry
from spitha.tools.spill import SpillStore
from spitha.tuner.benchmark import benchmark_server
from spitha.tuner.hardware import (
    HardwareProfile,
    custom_hardware,
    list_profiles,
    plan_launch,
)
from spitha.tuner.hf import (
    HFLaunchRecommendation,
    inspect_hf_repo,
    is_hf_target,
    search_hf_gguf,
)
from spitha.tuner.launcher import (
    render_bash_command,
    render_powershell_command,
    write_launch_script,
)
from spitha.tuner.scan import (
    DetectedHardware,
    recommend_models,
    scan_hardware,
)
from spitha.types import StreamEvent, TurnTimings
from spitha.updater import (
    check_for_update,
    detect_install_mode,
    run_update,
)

app = typer.Typer(
    name="spitha",
    help="Blazing-fast, KV-cache-first local AI agent harness for llama-server & 30B MoE models.",
    no_args_is_help=True,
    add_completion=False,
)
memory_app = typer.Typer(help="Manage Spitha persistent SQLite FTS5 memory.", no_args_is_help=True)
config_app = typer.Typer(help="Create or inspect Spitha configuration.", no_args_is_help=True)

app.add_typer(memory_app, name="memory")
app.add_typer(config_app, name="config")

console = Console()
err_console = Console(stderr=True)


def _supports_unicode(cons: Console) -> bool:
    encoding = (cons.encoding or "").lower()
    return "utf" in encoding


def _is_interactive_tty() -> bool:
    return bool(sys.stdin.isatty() and sys.stdout.isatty())


def _resolve_target_hardware(
    vram: float | None = None,
    ram: float | None = None,
    threads: int | None = None,
) -> tuple[HardwareProfile, DetectedHardware | None]:
    """Resolve explicit hardware flags or auto-detect the local machine via `scan_hardware()`."""
    detected: DetectedHardware | None = None
    if vram is None or ram is None or threads is None:
        detected = scan_hardware()
        base = detected.to_hardware_profile()
        if vram is None and ram is None and threads is None:
            return base, detected
        eff_vram = base.vram_gb if vram is None else float(vram)
        eff_ram = base.ram_gb if ram is None else float(ram)
        eff_threads = base.cpu_threads if threads is None else int(threads)
        gpu_label = base.gpu_name if vram is None else (f"Custom GPU ({eff_vram:g}GB)" if eff_vram > 0 else "CPU only")
        return (
            custom_hardware(
                vram_gb=eff_vram,
                ram_gb=eff_ram,
                cpu_threads=eff_threads,
                gpu_name=gpu_label,
            ),
            detected,
        )

    gpu_label = f"Custom GPU ({vram:g}GB)" if vram > 0 else "CPU only"
    return (
        custom_hardware(
            vram_gb=float(vram),
            ram_gb=float(ram),
            cpu_threads=int(threads),
            gpu_name=gpu_label,
        ),
        None,
    )


def _load_runtime_config(
    *,
    config_path: Path | None = None,
    workspace: Path | None = None,
    url: str | None = None,
    model: str | None = None,
    ctx: int | None = None,
    max_steps: int | None = None,
    no_memory: bool = False,
) -> SpithaConfig:
    cfg = load_config(path=config_path, workspace=workspace)
    if url:
        cfg.server.base_url = url.strip().rstrip("/")
    if model:
        cfg.server.model = model.strip()
    if ctx is not None:
        cfg.context.n_ctx = int(ctx)
    if max_steps is not None:
        cfg.max_steps = int(max_steps)
    if no_memory:
        cfg.memory.enabled = False
    return cfg


def _build_runtime(
    cfg: SpithaConfig,
) -> tuple[AgentLoop, LLMClient, MemoryStore | None, MCPManager | None, SpillStore]:
    spill_store = SpillStore(cfg.data_dir, max_chars=cfg.context.max_tool_output_chars)
    memory_store = MemoryStore(cfg.memory.db_path) if cfg.memory.enabled else None
    mcp_manager = MCPManager(cfg.mcp_servers) if cfg.mcp_servers else None
    memory_tools = build_memory_tools(memory_store) if memory_store is not None else None

    registry = create_default_registry(
        workspace=cfg.workspace,
        spill_store=spill_store,
        mcp_manager=mcp_manager,
        memory_tools=memory_tools,
    )
    client = LLMClient(cfg)
    context = ContextManager(
        cfg.context,
        system_prompt=build_system_prompt(cfg.agent),
    )
    agent = AgentLoop(
        client=client,
        context=context,
        tools=registry,
        memory=memory_store,
        max_steps=cfg.max_steps,
        max_preamble_chars=cfg.memory.max_preamble_chars,
    )
    return agent, client, memory_store, mcp_manager, spill_store


async def _close_runtime(
    client: LLMClient,
    memory_store: MemoryStore | None,
    mcp_manager: MCPManager | None,
) -> None:
    try:
        await client.close()
    except Exception:
        pass
    if mcp_manager is not None:
        try:
            await mcp_manager.close()
        except Exception:
            pass
    if memory_store is not None:
        try:
            memory_store.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# spitha init
# ---------------------------------------------------------------------------


@app.command()
def init(
    local: Annotated[
        bool,
        typer.Option("--local", help="Save config to ./spitha.toml instead of user config dir."),
    ] = False,
    yes: Annotated[
        bool,
        typer.Option("--yes", "-y", help="Non-interactive mode: accept detected defaults & flags."),
    ] = False,
    url: Annotated[str | None, typer.Option("--url", help="Preset LLM server base URL.")] = None,
    model: Annotated[str | None, typer.Option("--model", help="Preset model alias.")] = None,
    name: Annotated[str | None, typer.Option("--name", help="Preset agent name (default Spitha).")] = None,
    user_name: Annotated[
        str | None, typer.Option("--user-name", help="Preset user name for lightweight identity.")
    ] = None,
    theme: Annotated[str | None, typer.Option("--theme", help="Preset TUI theme name.")] = None,
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Explicit config destination path."),
    ] = None,
    workspace: Annotated[Path | None, typer.Option("--workspace", help="Workspace directory.")] = None,
) -> None:
    """Run the interactive 30-second Spitha onboarding wizard."""
    ws = workspace.expanduser() if workspace is not None else Path.cwd()
    if output is not None:
        target = output
    elif local:
        target = ws / "spitha.toml"
    else:
        target = default_config_path()

    run_init_wizard(
        console,
        output_path=target,
        workspace=ws,
        non_interactive=yes,
        preset_url=url,
        preset_model=model,
        preset_agent_name=name,
        preset_user_name=user_name,
        preset_theme=theme,
    )


# ---------------------------------------------------------------------------
# spitha chat
# ---------------------------------------------------------------------------


@app.command()
def chat(
    url: Annotated[str | None, typer.Option("--url", help="llama-server / OpenAI API base URL.")] = None,
    model: Annotated[str | None, typer.Option("--model", help="Model name or alias.")] = None,
    ctx: Annotated[int | None, typer.Option("--ctx", help="Override context window size (n_ctx).")] = None,
    workspace: Annotated[Path | None, typer.Option("--workspace", help="Workspace root directory.")] = None,
    config: Annotated[Path | None, typer.Option("--config", help="Path to spitha.toml config file.")] = None,
    theme: Annotated[
        str | None,
        typer.Option(
            "--theme",
            help="TUI color theme: auto (Omarchy/Tokyo Night), omarchy, tokyo-night, catppuccin, minimal, amber.",
        ),
    ] = None,
    max_steps: Annotated[
        int | None,
        typer.Option("--max-steps", min=1, help="Max tool-use steps per turn (default 30)."),
    ] = None,
    no_memory: Annotated[bool, typer.Option("--no-memory", help="Disable persistent SQLite memory.")] = False,
) -> None:
    """Launch the interactive Spitha TUI with live Markdown, themes & KV-cache HUD."""
    ws = workspace.expanduser() if workspace is not None else Path.cwd()
    if (
        config is None
        and url is None
        and not os.environ.get("SPITHA_URL")
        and not config_exists(ws)
        and _is_interactive_tty()
    ):
        if typer.confirm(
            "No Spitha config found — run quick 30-second setup wizard?",
            default=True,
        ):
            run_init_wizard(console, workspace=ws)

    try:
        cfg = _load_runtime_config(
            config_path=config,
            workspace=workspace,
            url=url,
            model=model,
            ctx=ctx,
            max_steps=max_steps,
            no_memory=no_memory,
        )
    except FileNotFoundError as exc:
        err_console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    selected_theme_name = theme if theme is not None else getattr(cfg, "theme", "auto")
    try:
        resolved_theme = resolve_theme(selected_theme_name)
    except ValueError as exc:
        err_console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    async def _run_chat() -> None:
        agent, client, memory_store, mcp_manager, spill_store = _build_runtime(cfg)
        try:
            tui = SpithaTUI(
                agent=agent,
                config=cfg,
                memory_store=memory_store,
                mcp_manager=mcp_manager,
                spill_store=spill_store,
                console=console,
                theme=resolved_theme,
                auto_detect_ctx=(ctx is None),
            )
            await tui.run()
        finally:
            await _close_runtime(client, memory_store, mcp_manager)

    asyncio.run(_run_chat())


# ---------------------------------------------------------------------------
# spitha ask
# ---------------------------------------------------------------------------


@app.command()
def ask(
    prompt: Annotated[str, typer.Argument(help="Prompt to execute in a single non-interactive turn.")],
    url: Annotated[str | None, typer.Option("--url", help="llama-server / OpenAI API base URL.")] = None,
    model: Annotated[str | None, typer.Option("--model", help="Model name or alias.")] = None,
    ctx: Annotated[int | None, typer.Option("--ctx", help="Override context window size (n_ctx).")] = None,
    workspace: Annotated[Path | None, typer.Option("--workspace", help="Workspace root directory.")] = None,
    config: Annotated[Path | None, typer.Option("--config", help="Path to spitha.toml config file.")] = None,
    max_steps: Annotated[
        int | None,
        typer.Option("--max-steps", min=1, help="Max tool-use steps for this turn (default 30)."),
    ] = None,
    no_memory: Annotated[bool, typer.Option("--no-memory", help="Disable persistent SQLite memory.")] = False,
    json_output: Annotated[bool, typer.Option("--json", help="Emit structured JSON output.")] = False,
) -> None:
    """Run a fast one-shot non-interactive agent turn."""
    try:
        cfg = _load_runtime_config(
            config_path=config,
            workspace=workspace,
            url=url,
            model=model,
            ctx=ctx,
            max_steps=max_steps,
            no_memory=no_memory,
        )
    except FileNotFoundError as exc:
        err_console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    async def _run_ask() -> int:
        agent, client, memory_store, mcp_manager, _ = _build_runtime(cfg)
        text_parts: list[str] = []
        reasoning_parts: list[str] = []
        tool_events: list[dict[str, Any]] = []
        errors: list[str] = []
        last_timings: TurnTimings | None = None
        printed_tokens = False

        try:
            async for event in agent.run_turn(prompt):
                if not isinstance(event, StreamEvent):
                    continue
                if event.kind == "token":
                    text_parts.append(event.text)
                    if not json_output:
                        sys.stdout.write(event.text)
                        sys.stdout.flush()
                        printed_tokens = True
                elif event.kind == "reasoning":
                    reasoning_parts.append(event.text)
                elif event.kind == "tool_end" and event.tool_result is not None:
                    res = event.tool_result
                    tool_events.append(
                        {
                            "id": res.tool_call_id,
                            "name": res.name,
                            "is_error": res.is_error,
                            "spilled_id": res.spilled_id,
                            "original_chars": res.original_chars,
                        }
                    )
                    if not json_output:
                        if printed_tokens:
                            sys.stdout.write("\n")
                            sys.stdout.flush()
                            printed_tokens = False
                        status = "ERR" if res.is_error else "OK"
                        spill = f" spilled={res.spilled_id}" if res.spilled_id else ""
                        err_console.print(f"[dim]\\[tool {status}] {escape(res.name)}{escape(spill)}[/dim]")
                elif event.kind == "timings" and event.timings is not None:
                    last_timings = event.timings
                elif event.kind == "error":
                    errors.append(event.text)
                    if not json_output:
                        err_console.print(f"[bold red]Error:[/bold red] {event.text}")
        finally:
            await _close_runtime(client, memory_store, mcp_manager)

        final_text = "".join(text_parts)
        if json_output:
            payload = {
                "response": final_text,
                "reasoning": "".join(reasoning_parts),
                "tools": tool_events,
                "timings": asdict(last_timings) if last_timings is not None else None,
                "errors": errors,
            }
            typer.echo(json.dumps(payload, indent=2, ensure_ascii=False))
        else:
            if printed_tokens and not final_text.endswith("\n"):
                sys.stdout.write("\n")
                sys.stdout.flush()
            if last_timings is not None:
                err_console.print(
                    format_telemetry_bar(last_timings, ascii_only=not _supports_unicode(err_console))
                )

        return 1 if errors and not final_text else 0

    exit_code = asyncio.run(_run_ask())
    if exit_code != 0:
        raise typer.Exit(code=exit_code)


# ---------------------------------------------------------------------------
# spitha scan
# ---------------------------------------------------------------------------


@app.command()
def scan(
    ctx: Annotated[int, typer.Option("--ctx", help="Target context window for fit estimates.")] = 16384,
    kv: Annotated[str, typer.Option("--kv", help="KV cache quantization (q8_0, q4_0, f16).")] = "q8_0",
    json_output: Annotated[bool, typer.Option("--json", help="Emit machine-readable JSON output.")] = False,
) -> None:
    """Scan local CPU, RAM & GPU hardware and recommend best-fit local LLM models."""
    detected = scan_hardware()
    hw_profile = detected.to_hardware_profile()
    recs = recommend_models(hw_profile, n_ctx=ctx, kv_quant=kv)

    if json_output:
        payload = {
            "hardware": detected.to_dict(),
            "n_ctx": ctx,
            "kv_quant": kv,
            "recommendations": [r.to_dict() for r in recs],
        }
        typer.echo(json.dumps(payload, indent=2, ensure_ascii=False))
        return

    # Hardware Summary Card
    if detected.is_unified_memory:
        gpu_desc = f"{detected.gpu_name} ({detected.vram_gb:.1f} GB unified GPU budget)"
    elif detected.vram_gb > 0:
        gpu_desc = f"{detected.gpu_name} ({detected.vram_gb:.1f} GB VRAM)"
    else:
        gpu_desc = f"{detected.gpu_name} (CPU-only mode)"

    hw_lines = [
        f"[cyan]OS:[/cyan]   {escape(detected.os_name)}",
        f"[cyan]CPU:[/cyan]  {escape(detected.cpu_name)} ({detected.cpu_cores} cores -> recommended -t {detected.recommended_threads})",
        f"[cyan]RAM:[/cyan]  {detected.ram_total_gb:.1f} GB total ({detected.ram_available_gb:.1f} GB available)",
        f"[cyan]GPU:[/cyan]  {escape(gpu_desc)}",
    ]
    if detected.detection_notes:
        hw_lines.append(f"[dim]Note: {escape('; '.join(detected.detection_notes))}[/dim]")
    console.print(Panel("\n".join(hw_lines), title="Hardware Summary", border_style="cyan", padding=(0, 1)))

    tier_styles = {
        "blazing": "bold green",
        "fast_moe": "bold cyan",
        "cpu_only": "blue",
        "tight": "yellow",
        "too_large": "dim red",
    }

    table = Table(
        title=f"Models Your PC Can Run ({ctx:,} ctx, {kv} KV)",
        pad_edge=False,
    )
    table.add_column("Fit", no_wrap=True)
    table.add_column("Model", style="bold white", no_wrap=True)
    table.add_column("Quant / Size", style="magenta", no_wrap=True)
    table.add_column("Offload Strategy", style="green", overflow="fold")
    table.add_column("Launch", style="yellow", overflow="fold")

    for rec in recs:
        plan = rec.launch_plan
        fit_style = tier_styles.get(rec.tier, "white")
        fit_cell = f"[{fit_style}]{escape(rec.fit_label)}[/{fit_style}]"
        qsize = f"{rec.profile.default_quant} {rec.profile.file_size_gb:.1f}G"
        if plan.n_gpu_layers == 0:
            strat = "CPU (-ngl 0)"
        elif rec.profile.is_moe:
            if plan.use_override_tensor:
                strat = f'-ot "{plan.override_tensor_expr}"'
            elif plan.n_cpu_moe > 0:
                strat = f"--n-cpu-moe {plan.n_cpu_moe}"
            else:
                strat = "100% VRAM"
        else:
            strat = "100% VRAM" if plan.n_gpu_layers == 99 else f"-ngl {plan.n_gpu_layers}"
        table.add_row(fit_cell, rec.profile.key, qsize, strat, f"spitha launch {rec.profile.key}")

    console.print(table)
    console.print(
        "\n[dim]Want brand-new releases? Run [bold]spitha discover --new --moe[/bold] "
        "to browse day-0 Hugging Face GGUF models.[/dim]"
    )


# ---------------------------------------------------------------------------
# spitha update
# ---------------------------------------------------------------------------


@app.command()
def update(
    check: Annotated[
        bool,
        typer.Option("--check", help="Check for updates on GitHub without modifying anything."),
    ] = False,
    force: Annotated[
        bool,
        typer.Option("--force", "-f", help="Override dirty git tree safety check in editable installs."),
    ] = False,
) -> None:
    """Safely update Spitha while preserving your config and SQLite memory database."""
    install = detect_install_mode()
    check_res = asyncio.run(check_for_update(install))

    table = Table(title="Spitha Update", show_header=False)
    table.add_column("Item", style="cyan", no_wrap=True)
    table.add_column("Value", style="bold white")
    table.add_row("Install Mode", install.mode)
    if install.repo_root is not None:
        table.add_row("Repository", str(install.repo_root))
    cur_commit = install.current_commit[:10] if install.current_commit else "unknown"
    table.add_row("Current Version", f"{install.current_version} ({cur_commit})")
    if check_res.remote_commit:
        remote_short = check_res.remote_commit[:10]
        msg_suffix = f" — {check_res.remote_message}" if check_res.remote_message else ""
        table.add_row("Latest on main", f"{remote_short}{msg_suffix}")
    elif check_res.error:
        table.add_row("Remote Check", f"[yellow]{escape(check_res.error)}[/yellow]")
    table.add_row("User Config (preserved)", f"{install.config_path} (untouched)")
    table.add_row("Memory DB (preserved)", f"{install.memory_db_path} (untouched)")
    console.print(table)

    if check:
        if check_res.update_available is True:
            console.print("[bold yellow]Update available.[/bold yellow] Run [bold]spitha update[/bold] to upgrade.")
        elif check_res.update_available is False:
            console.print("[bold green]Already up to date.[/bold green]")
        else:
            console.print("[dim]Could not confirm whether a newer commit is available.[/dim]")
        return

    res = run_update(install, force=force)
    if not res.success:
        err_console.print(f"[bold red]Update failed:[/bold red] {escape(res.message)}")
        raise typer.Exit(code=1)

    commit_note = ""
    if res.previous_commit and res.new_commit and res.previous_commit != res.new_commit:
        commit_note = f" ({res.previous_commit[:10]} -> {res.new_commit[:10]})"
    console.print(
        Panel(
            f"[bold green]{escape(res.message)}{escape(commit_note)}[/bold green]\n"
            f"[dim]Your config ({escape(str(install.config_path))}) and SQLite memory "
            f"({escape(str(install.memory_db_path))}) were not modified.[/dim]",
            title="Update Complete",
            border_style="green",
            padding=(0, 1),
        )
    )


# ---------------------------------------------------------------------------
# spitha profiles
# ---------------------------------------------------------------------------


@app.command()
def profiles(
    vram: Annotated[
        float | None,
        typer.Option("--vram", help="GPU VRAM in GB (defaults to auto-detected local GPU)."),
    ] = None,
    ram: Annotated[
        float | None,
        typer.Option("--ram", help="System RAM in GB (defaults to auto-detected local RAM)."),
    ] = None,
    ctx: Annotated[int, typer.Option("--ctx", help="Context window for VRAM/RAM estimate.")] = 16384,
    kv: Annotated[str, typer.Option("--kv", help="KV cache quantization (q8_0, q4_0, f16).")] = "q8_0",
) -> None:
    """List built-in dense and MoE model profiles sized for your hardware."""
    hw, _ = _resolve_target_hardware(vram=vram, ram=ram, threads=None)
    vram_label = f"{hw.vram_gb:.0f}GB VRAM" if hw.vram_gb > 0 else "CPU-only"
    table = Table(
        title=f"Spitha Profiles ({vram_label} + {hw.ram_gb:.0f}GB RAM @ {ctx:,} ctx)",
        pad_edge=False,
    )
    table.add_column("Profile", style="bold cyan", no_wrap=True)
    table.add_column("Arch", style="magenta", no_wrap=True)
    table.add_column("Quant", style="white", no_wrap=True)
    table.add_column("Strategy", style="green", overflow="fold")
    table.add_column("VRAM/RAM", style="yellow", no_wrap=True)

    for prof in list_profiles():
        plan = plan_launch(prof, hardware=hw, n_ctx=ctx, kv_quant=kv)
        arch = (
            f"MoE {prof.active_params_b:.1f}/{prof.total_params_b:.0f}B"
            if prof.is_moe
            else f"Dense {prof.total_params_b:.0f}B"
        )
        qsize = f"{prof.default_quant} {prof.file_size_gb:.1f}G"
        if plan.n_gpu_layers == 0:
            strat = "CPU (-ngl 0)"
        elif prof.is_moe:
            if plan.use_override_tensor:
                strat = f'-ot "{plan.override_tensor_expr}"'
            elif plan.n_cpu_moe > 0:
                strat = f"--n-cpu-moe {plan.n_cpu_moe}"
            else:
                strat = "100% VRAM"
        else:
            strat = (
                "100% VRAM"
                if plan.n_gpu_layers == 99
                else f"-ngl {plan.n_gpu_layers}"
            )
        mem = f"{plan.estimated_vram_gb:.1f}/{plan.estimated_ram_gb:.1f}G"
        table.add_row(prof.key, arch, qsize, strat, mem)

    console.print(table)
    console.print(
        "\n[dim]Run [bold]spitha launch <profile_or_gguf> --write-script ps1|sh[/bold] "
        "to generate a ready-to-run llama-server script.[/dim]"
    )


# ---------------------------------------------------------------------------
# spitha discover
# ---------------------------------------------------------------------------


@app.command()
def discover(
    query: Annotated[
        str,
        typer.Argument(help="Optional search query (e.g. 'qwen3.6', 'coder', 'nemotron')."),
    ] = "",
    new: Annotated[
        bool,
        typer.Option("--new", help="Sort by most recently updated (day-0 releases)."),
    ] = False,
    trending: Annotated[
        bool,
        typer.Option("--trending", help="Sort by Hugging Face trending score (default)."),
    ] = False,
    downloads: Annotated[
        bool,
        typer.Option("--downloads", help="Sort by total downloads."),
    ] = False,
    moe: Annotated[
        bool,
        typer.Option("--moe", help="Show Mixture-of-Experts (MoE) repositories only."),
    ] = False,
    limit: Annotated[
        int,
        typer.Option("--limit", "-n", min=1, max=50, help="Maximum repositories to show."),
    ] = 10,
    vram: Annotated[
        float | None,
        typer.Option("--vram", help="GPU VRAM in GB (defaults to auto-detected local GPU)."),
    ] = None,
    ram: Annotated[
        float | None,
        typer.Option("--ram", help="System RAM in GB (defaults to auto-detected local RAM)."),
    ] = None,
) -> None:
    """Discover new & trending Hugging Face GGUF models that fit your machine."""
    hw, _ = _resolve_target_hardware(vram=vram, ram=ram, threads=None)
    if new:
        sort_mode = "lastModified"
        sort_label = "newest"
    elif downloads:
        sort_mode = "downloads"
        sort_label = "downloads"
    else:
        sort_mode = "trending"
        sort_label = "trending"
    _ = trending  # default mode when neither --new nor --downloads is set

    try:
        candidates = asyncio.run(
            search_hf_gguf(
                query=query,
                sort=sort_mode,  # type: ignore[arg-type]
                limit=limit,
                moe_only=moe,
                hardware=hw,
            )
        )
    except Exception as exc:
        err_console.print(f"[bold red]Hugging Face discovery failed:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    if not candidates:
        console.print("[yellow]No matching Hugging Face GGUF repositories found.[/yellow]")
        return

    filter_parts = [sort_label]
    if moe:
        filter_parts.append("MoE only")
    if query.strip():
        filter_parts.append(f"query={query.strip()!r}")
    vram_label = f"{hw.vram_gb:.0f}GB VRAM" if hw.vram_gb > 0 else "CPU-only"
    title = (
        f"Hugging Face GGUF Discovery ({', '.join(filter_parts)} | "
        f"{vram_label} + {hw.ram_gb:.0f}GB RAM)"
    )

    table = Table(title=title, pad_edge=False)
    table.add_column("Repo", style="bold cyan", overflow="fold")
    table.add_column("Rec Quant", style="magenta", no_wrap=True)
    table.add_column("Fit", style="green", overflow="fold")
    table.add_column("Launch", style="yellow", overflow="fold")

    for cand in candidates:
        table.add_row(
            cand.repo_id,
            cand.recommended_quant,
            cand.fit_summary or "-",
            f"spitha launch hf:{cand.repo_id}",
        )

    console.print(table)
    top = candidates[0]
    console.print(
        f"\n[dim]Quick start:[/dim] [bold]spitha launch hf:{escape(top.repo_id)} "
        "--write-script sh[/bold]"
    )


# ---------------------------------------------------------------------------
# spitha launch
# ---------------------------------------------------------------------------


@app.command()
def launch(
    profile_or_gguf: Annotated[
        str,
        typer.Argument(
            help=(
                "Built-in profile slug (e.g. qwen3-coder-30b-a3b), local .gguf path, "
                "or Hugging Face repo (hf:org/repo[:QUANT] or org/repo)."
            ),
        ),
    ] = "qwen3-coder-30b-a3b",
    quant: Annotated[
        str | None,
        typer.Option(
            "--quant",
            "-q",
            help="Explicit quantization when launching a Hugging Face repo (e.g. UD-Q4_K_XL, IQ4_XS).",
        ),
    ] = None,
    ctx: Annotated[int, typer.Option("--ctx", help="Context window size (-c).")] = 16384,
    kv: Annotated[str, typer.Option("--kv", help="KV cache quantization (-ctk/-ctv): q8_0, q4_0, f16.")] = "q8_0",
    vram: Annotated[
        float | None,
        typer.Option("--vram", help="GPU VRAM in GB (auto-detected if omitted; pass 0 for CPU-only)."),
    ] = None,
    ram: Annotated[
        float | None,
        typer.Option("--ram", help="System RAM in GB (auto-detected if omitted)."),
    ] = None,
    threads: Annotated[
        int | None,
        typer.Option("--threads", help="CPU threads (-t) (auto-detected if omitted)."),
    ] = None,
    host: Annotated[str, typer.Option("--host", help="Server bind address (0.0.0.0 for LAN/Tailscale).")] = "0.0.0.0",
    port: Annotated[int, typer.Option("--port", help="Server listen port.")] = 8080,
    write_script: Annotated[
        str | None,
        typer.Option(
            "--write-script",
            help="Write a standalone launcher script: 'ps1' (Windows) or 'sh' (Linux/macOS).",
        ),
    ] = None,
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Custom output path for --write-script."),
    ] = None,
    override_all_experts: Annotated[
        bool,
        typer.Option(
            "--override-all-experts",
            help='Force -ot ".ffn_.*_exps.=CPU" (offload all routed MoE experts to RAM).',
        ),
    ] = False,
) -> None:
    """Compute hardware VRAM/RAM budget and optimal llama-server launch command."""
    try:
        hw, _ = _resolve_target_hardware(vram=vram, ram=ram, threads=threads)
    except ValueError as exc:
        err_console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    hf_rec: HFLaunchRecommendation | None = None
    try:
        if is_hf_target(profile_or_gguf):
            hf_rec = asyncio.run(
                inspect_hf_repo(
                    profile_or_gguf,
                    quant=quant,
                    hardware=hw,
                    n_ctx=ctx,
                    kv_quant=kv,
                    host=host,
                    port=port,
                    override_all_experts=override_all_experts,
                )
            )
            plan = hf_rec.plan
        else:
            plan = plan_launch(
                profile_or_gguf,
                hardware=hw,
                n_ctx=ctx,
                kv_quant=kv,
                host=host,
                port=port,
                override_all_experts=override_all_experts,
            )
    except Exception as exc:
        err_console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    # Hugging Face dynamic inspection details
    if hf_rec is not None:
        src_labels = {
            "gguf_range": "GGUF HTTP Range probe (zero-download exact header)",
            "hf_api": "Hugging Face API metadata",
            "heuristic": "Size & filename heuristics",
        }
        q_table = Table(
            title=f"Hugging Face Repo: {hf_rec.repo_id} ({src_labels.get(hf_rec.metadata_source, hf_rec.metadata_source)})",
            pad_edge=False,
        )
        q_table.add_column("Quant", style="bold cyan", no_wrap=True)
        q_table.add_column("Size", style="white", justify="right", no_wrap=True)
        q_table.add_column("Shards", style="dim", justify="right", no_wrap=True)
        q_table.add_column("Fit", style="green", no_wrap=True)

        for opt in hf_rec.available_quants[:12]:
            is_sel = opt.quant == hf_rec.selected_quant
            q_label = f"* {opt.quant}" if is_sel else f"  {opt.quant}"
            if opt.fits_vram_only:
                fit_str = "100% VRAM"
            elif opt.fits_system:
                fit_str = "VRAM + RAM"
            else:
                fit_str = "[red]Too large[/red]"
            size_str = f"{opt.total_size_gb:.2f} GB" if opt.total_size_gb > 0 else "unknown"
            q_table.add_row(q_label, size_str, str(opt.shard_count), fit_str)
        console.print(q_table)
        console.print(
            f"[dim]Selected:[/dim] [bold cyan]-hf {escape(hf_rec.hf_spec)}[/bold cyan] "
            f"({len(hf_rec.available_quants)} quants detected)\n"
        )

    # VRAM / RAM Breakdown Table
    table = Table(title=f"Spitha Launch Plan — {plan.model_name}", show_header=True)
    table.add_column("Component", style="cyan", no_wrap=True)
    table.add_column("Allocation", style="bold white")
    table.add_column("Notes", style="dim")

    hw_notes = (
        f"{hw.vram_gb:.1f}GB VRAM + {hw.ram_gb:.1f}GB RAM ({hw.cpu_threads} threads)"
        if hw.vram_gb > 0
        else f"CPU-only + {hw.ram_gb:.1f}GB RAM ({hw.cpu_threads} threads)"
    )
    table.add_row("Target Hardware", f"{hw.gpu_name}", hw_notes)
    if plan.hf_spec:
        table.add_row("Hugging Face Spec", f"-hf {plan.hf_spec}", "Auto-fetched & cached by llama-server")
    if plan.n_gpu_layers == 0:
        table.add_row("Inference Mode", "CPU-only (-ngl 0)", "All weights & KV cache in host RAM")
    else:
        table.add_row("Model Weights (Non-Expert / Base)", f"{plan.non_expert_vram_gb:.2f} GB VRAM", "Embeddings, attention, shared layers")
        if plan.is_moe:
            if plan.use_override_tensor:
                moe_detail = f'-ot "{plan.override_tensor_expr}" (all {plan.total_moe_layers} MoE layers on CPU)'
            else:
                moe_detail = (
                    f"{plan.gpu_moe_layers}/{plan.total_moe_layers} MoE layers in VRAM, "
                    f"--n-cpu-moe {plan.n_cpu_moe} in RAM"
                )
            table.add_row("Routed MoE Experts (GPU)", f"{plan.expert_vram_gb:.2f} GB VRAM", moe_detail)
        kv_notes = "-fa on -np 1 --cache-reuse 256" if plan.flash_attn else "-np 1 --cache-reuse 256"
        table.add_row(f"KV Cache ({plan.kv_quant} @ {plan.n_ctx:,} ctx)", f"{plan.estimated_kv_cache_gb:.2f} GB VRAM", kv_notes)
        table.add_row("GPU Compute Buffer", f"{plan.compute_buffer_gb:.2f} GB VRAM", "Activation & graph scratchpad")

        vram_color = "bold green" if plan.fits_vram else "bold red"
        table.add_row(
            "Total Estimated VRAM",
            f"[{vram_color}]{plan.estimated_vram_gb:.2f} / {hw.vram_gb:.1f} GB[/{vram_color}]",
            f"Headroom: {plan.vram_headroom_gb:+.2f} GB",
        )
    ram_color = "bold green" if plan.fits_ram else "bold red"
    ram_note = "Model weights + KV cache + overhead" if plan.n_gpu_layers == 0 else "Offloaded weights + runtime overhead"
    table.add_row(
        "Total Estimated Host RAM",
        f"[{ram_color}]{plan.estimated_ram_gb:.2f} / {hw.ram_gb:.1f} GB[/{ram_color}]",
        ram_note,
    )
    console.print(table)

    for warn in plan.warnings:
        console.print(f"[bold yellow]Warning:[/bold yellow] {escape(warn)}")
    if hf_rec is not None:
        for note in hf_rec.notes:
            console.print(f"[dim]Note: {escape(note)}[/dim]")

    console.print(Panel(plan.explanation, title="Why These Flags Are Fast", border_style="cyan"))

    ps_cmd = render_powershell_command(plan)
    sh_cmd = render_bash_command(plan)
    console.print(Panel(ps_cmd, title="Windows PowerShell Command", border_style="blue"))
    console.print(Panel(sh_cmd, title="Linux / macOS Bash Command", border_style="green"))

    if write_script is not None:
        kind = write_script.strip().lower().lstrip(".")
        if kind not in ("ps1", "sh"):
            err_console.print(
                f"[bold red]Error:[/bold red] Invalid --write-script {write_script!r}. Expected 'ps1' or 'sh'."
            )
            raise typer.Exit(code=1)
        written = write_launch_script(plan, kind=kind, output_path=output)  # type: ignore[arg-type]
        console.print(f"[bold green]Wrote launcher script:[/bold green] {written.resolve()}")


# ---------------------------------------------------------------------------
# spitha bench
# ---------------------------------------------------------------------------


@app.command()
def bench(
    url: Annotated[str | None, typer.Option("--url", help="llama-server base URL.")] = None,
    model: Annotated[str | None, typer.Option("--model", help="Model name or alias.")] = None,
    turns: Annotated[int, typer.Option("--turns", min=1, help="Number of conversation turns to benchmark.")] = 4,
    slot: Annotated[int | None, typer.Option("--slot", help="Server slot ID (default 0).")] = None,
    config: Annotated[Path | None, typer.Option("--config", help="Path to spitha.toml config file.")] = None,
) -> None:
    """Run a multi-turn KV-cache benchmark against your llama-server."""
    try:
        cfg = _load_runtime_config(config_path=config, url=url, model=model)
    except FileNotFoundError as exc:
        err_console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    slot_id = cfg.server.slot_id if slot is None else slot
    console.print(
        f"[cyan]Benchmarking[/cyan] {cfg.server.base_url} "
        f"(model={cfg.server.model}, slot={slot_id}, turns={turns})..."
    )

    try:
        result = asyncio.run(
            benchmark_server(
                base_url=cfg.server.base_url,
                model=cfg.server.model,
                slot_id=slot_id,
                turns=turns,
                api_key=cfg.server.api_key,
            )
        )
    except Exception as exc:
        err_console.print(f"[bold red]Benchmark failed:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    table = Table(title=f"KV-Cache Multi-Turn Benchmark ({result.base_url})")
    table.add_column("Turn", style="cyan", justify="right")
    table.add_column("Phase", style="magenta")
    table.add_column("TTFT (ms)", justify="right")
    table.add_column("Prompt tok", justify="right")
    table.add_column("Cached tok", justify="right")
    table.add_column("KV Hit %", justify="right")
    table.add_column("Gen tok/s", justify="right")

    for t in result.turns:
        phase = "Cold" if t.turn == 1 else "Warm"
        hit_pct = t.cache_hit_ratio * 100.0
        if t.turn == 1:
            hit_str = f"[dim]{hit_pct:.1f}%[/dim]"
        elif hit_pct > 85.0:
            hit_str = f"[bold green]{hit_pct:.1f}%[/bold green]"
        elif hit_pct >= 50.0:
            hit_str = f"[bold yellow]{hit_pct:.1f}%[/bold yellow]"
        else:
            hit_str = f"[bold red]{hit_pct:.1f}%[/bold red]"

        total_p = t.cached_tokens + t.prompt_tokens
        table.add_row(
            str(t.turn),
            phase,
            f"{t.ttft_ms:.0f}",
            f"{total_p:,}",
            f"{t.cached_tokens:,}",
            hit_str,
            f"{t.gen_tps:.1f}",
        )

    console.print(table)

    summary = Table(title="Summary", show_header=False)
    summary.add_column("Metric", style="cyan")
    summary.add_column("Value", style="bold white")
    summary.add_row("Cold TTFT (Turn 1)", f"{result.cold_ttft_ms:.0f} ms ({result.cold_prompt_tps:.1f} tok/s prefill)")
    summary.add_row("Warm Avg TTFT", f"{result.warm_avg_ttft_ms:.0f} ms ({result.speedup_factor:.2f}x speedup)")
    summary.add_row("Warm Avg KV Hit", f"{result.warm_avg_cache_hit_ratio * 100.0:.1f}%")
    summary.add_row("Avg Generation Speed", f"{result.avg_gen_tps:.1f} tok/s")
    if result.server_info.n_ctx:
        summary.add_row("Detected Server n_ctx", f"{result.server_info.n_ctx:,}")
    console.print(summary)

    if result.suggestions:
        advice_text = "\n".join(f"- {tip}" for tip in result.suggestions)
        console.print(Panel(advice_text, title="Tuning Advice", border_style="yellow"))


# ---------------------------------------------------------------------------
# spitha doctor
# ---------------------------------------------------------------------------


@app.command()
def doctor(
    url: Annotated[str | None, typer.Option("--url", help="llama-server / OpenAI API base URL.")] = None,
    config: Annotated[Path | None, typer.Option("--config", help="Path to spitha.toml config file.")] = None,
) -> None:
    """Check llama-server health, latency, context window, and slot config."""
    try:
        cfg = _load_runtime_config(config_path=config, url=url)
    except FileNotFoundError as exc:
        err_console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    async def _probe() -> dict[str, Any]:
        result: dict[str, Any] = {
            "url": cfg.server.base_url,
            "healthy": False,
            "health_status": "unreachable",
            "latency_ms": 0.0,
            "backend": "unknown",
            "model_alias": "",
            "model_path": "",
            "build_info": "",
            "n_ctx": 0,
            "total_slots": 0,
            "slots_detail": [],
            "warnings": [],
            "errors": [],
        }

        async with LLMClient(cfg) as client:
            t0 = time.perf_counter()
            try:
                h = await client.health()
                result["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
                status = str(h.get("status", "ok"))
                result["health_status"] = status
                result["healthy"] = status.lower() == "ok"
            except httpx.HTTPError as exc:
                result["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
                result["errors"].append(f"/health failed: {exc}")

            props_data: dict[str, Any] = {}
            try:
                props_data = await client.props()
                result["backend"] = "llama-server"
                if isinstance(props_data, dict):
                    result["model_alias"] = str(
                        props_data.get("model_alias") or props_data.get("model_path") or ""
                    )
                    result["model_path"] = str(props_data.get("model_path") or "")
                    result["build_info"] = str(props_data.get("build_info") or "")
                    if props_data.get("total_slots"):
                        result["total_slots"] = int(props_data["total_slots"])
                    dgs = props_data.get("default_generation_settings")
                    if isinstance(dgs, dict) and dgs.get("n_ctx"):
                        result["n_ctx"] = int(dgs["n_ctx"])
                    elif props_data.get("n_ctx"):
                        result["n_ctx"] = int(props_data["n_ctx"])
            except Exception:
                pass

            try:
                slots_data = await client.slots()
                result["slots_detail"] = slots_data
                if slots_data:
                    result["backend"] = "llama-server"
                    if result["total_slots"] == 0:
                        result["total_slots"] = len(slots_data)
                    if result["n_ctx"] == 0 and isinstance(slots_data[0], dict):
                        result["n_ctx"] = int(slots_data[0].get("n_ctx", 0) or 0)
            except Exception:
                pass

            if result["backend"] == "unknown":
                try:
                    models = await client.list_models()
                    if models:
                        result["backend"] = "openai"
                        result["healthy"] = True
                        result["health_status"] = "ok (/v1/models)"
                        result["model_alias"] = models[0]
                except Exception:
                    pass

        if result["total_slots"] > 1:
            result["warnings"].append(
                f"Detected {result['total_slots']} parallel slots (-np {result['total_slots']}). "
                "Multiple slots split VRAM across idle KV caches and hurt cache hits. "
                "Restart llama-server with `-np 1`."
            )
        if result["n_ctx"] and result["n_ctx"] < cfg.context.n_ctx:
            result["warnings"].append(
                f"Server n_ctx ({result['n_ctx']:,}) is smaller than Spitha config n_ctx "
                f"({cfg.context.n_ctx:,}). Lower context.n_ctx or restart llama-server with `-c {cfg.context.n_ctx}`."
            )
        if result["latency_ms"] > 80.0:
            result["warnings"].append(
                f"High round-trip latency ({result['latency_ms']:.0f}ms). "
                "Prefer direct LAN IP or direct Tailscale connection (avoid relay)."
            )
        if not result["healthy"] and not result["errors"]:
            result["warnings"].append(
                f"Server reported status '{result['health_status']}' (model may still be loading)."
            )

        return result

    info = asyncio.run(_probe())

    table = Table(title="Spitha Doctor", show_header=False)
    table.add_column("Check", style="cyan", no_wrap=True)
    table.add_column("Result", style="bold white")

    health_style = "bold green" if info["healthy"] else "bold red"
    table.add_row("Server URL", info["url"])
    table.add_row("Health", f"[{health_style}]{info['health_status']}[/{health_style}]")
    table.add_row("Latency", f"{info['latency_ms']:.1f} ms")
    table.add_row("Backend", str(info["backend"]))
    if info["build_info"]:
        table.add_row("Server Build", escape(info["build_info"]))
    table.add_row("Model", escape(info["model_alias"] or cfg.server.model))
    if info["model_path"] and info["model_path"] != info["model_alias"]:
        table.add_row("Model Path", escape(info["model_path"]))
    table.add_row(
        "Detected Context (n_ctx)",
        f"{info['n_ctx']:,}" if info["n_ctx"] else "unknown",
    )
    slots_val = str(info["total_slots"]) if info["total_slots"] else "unknown"
    if info["total_slots"] > 1:
        slots_val = f"[bold yellow]{slots_val} (recommend -np 1)[/bold yellow]"
    elif info["total_slots"] == 1:
        slots_val = "[bold green]1 (optimal -np 1)[/bold green]"
    table.add_row("Parallel Slots", slots_val)

    console.print(table)

    if info["backend"] == "llama-server":
        console.print(
            "[dim]Tip: Day-0 model architectures require a recent llama.cpp build "
            "(Windows: `winget upgrade ggml.llamacpp` or latest GitHub release).[/dim]"
        )

    for err in info["errors"]:
        err_console.print(f"[bold red]Error:[/bold red] {err}")
    for warn in info["warnings"]:
        console.print(f"[bold yellow]Warning:[/bold yellow] {warn}")

    if not info["healthy"]:
        raise typer.Exit(code=1)


# ---------------------------------------------------------------------------
# spitha memory [list|search|add|delete|stats]
# ---------------------------------------------------------------------------


def _open_memory_store(db: Path | None, config_path: Path | None) -> MemoryStore:
    if db is not None:
        return MemoryStore(db)
    cfg = load_config(path=config_path)
    return MemoryStore(cfg.memory.db_path)


@memory_app.command("list")
def memory_list(
    limit: Annotated[int, typer.Option("--limit", "-n", help="Maximum memories to show.")] = 20,
    category: Annotated[str | None, typer.Option("--category", "-c", help="Filter by category.")] = None,
    db: Annotated[Path | None, typer.Option("--db", help="Path to SQLite memory database.")] = None,
    config: Annotated[Path | None, typer.Option("--config", help="Path to spitha.toml config file.")] = None,
) -> None:
    """List recently updated persistent memories."""
    store = _open_memory_store(db, config)
    try:
        items = store.list_recent(limit=limit, category=category)
    finally:
        store.close()

    if not items:
        console.print("[dim]No memories stored yet.[/dim]")
        return

    table = Table(title="Spitha Persistent Memories")
    table.add_column("ID", style="cyan", no_wrap=True)
    table.add_column("Category", style="magenta", no_wrap=True)
    table.add_column("Pin", style="yellow", no_wrap=True)
    table.add_column("Tags", style="green")
    table.add_column("Content", style="white")
    for item in items:
        table.add_row(
            str(item.id),
            item.category,
            "yes" if item.pinned else "",
            ", ".join(item.tags),
            item.content,
        )
    console.print(table)


@memory_app.command("search")
def memory_search(
    query: Annotated[str, typer.Argument(help="Full-text search query.")],
    limit: Annotated[int, typer.Option("--limit", "-n", help="Maximum results.")] = 10,
    category: Annotated[str | None, typer.Option("--category", "-c", help="Filter by category.")] = None,
    db: Annotated[Path | None, typer.Option("--db", help="Path to SQLite memory database.")] = None,
    config: Annotated[Path | None, typer.Option("--config", help="Path to spitha.toml config file.")] = None,
) -> None:
    """Search persistent memories via SQLite FTS5 BM25 + recency + importance."""
    store = _open_memory_store(db, config)
    try:
        items = store.search(query=query, limit=limit, category=category)
    finally:
        store.close()

    if not items:
        console.print(f"[dim]No memories matching {query!r}.[/dim]")
        return

    table = Table(title=f"Memory Search: {query!r}")
    table.add_column("ID", style="cyan", no_wrap=True)
    table.add_column("Score", style="green", justify="right", no_wrap=True)
    table.add_column("Category", style="magenta", no_wrap=True)
    table.add_column("Pin", style="yellow", no_wrap=True)
    table.add_column("Content", style="white")
    for item in items:
        table.add_row(
            str(item.id),
            f"{item.score:.2f}",
            item.category,
            "yes" if item.pinned else "",
            item.content,
        )
    console.print(table)


@memory_app.command("add")
def memory_add(
    content: Annotated[str, typer.Argument(help="Fact, preference, or decision to save.")],
    category: Annotated[str, typer.Option("--category", "-c", help="Memory category.")] = "fact",
    tags: Annotated[str, typer.Option("--tags", "-t", help="Comma-separated tags.")] = "",
    importance: Annotated[float, typer.Option("--importance", help="Importance score (0.0-1.0).")] = 0.7,
    key: Annotated[str | None, typer.Option("--key", "-k", help="Optional unique upsert key.")] = None,
    pinned: Annotated[bool, typer.Option("--pinned", "-p", help="Pin memory into epoch preamble.")] = False,
    db: Annotated[Path | None, typer.Option("--db", help="Path to SQLite memory database.")] = None,
    config: Annotated[Path | None, typer.Option("--config", help="Path to spitha.toml config file.")] = None,
) -> None:
    """Save a new memory item to the local SQLite store."""
    tag_list = [t.strip() for t in tags.split(",") if t.strip()] if tags else []
    store = _open_memory_store(db, config)
    try:
        item = store.save(
            content=content,
            category=category,
            tags=tag_list,
            importance=importance,
            key=key,
            pinned=pinned,
        )
    except ValueError as exc:
        err_console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc
    finally:
        store.close()

    pin_str = " \\[pinned]" if item.pinned else ""
    console.print(
        f"[green]Saved memory #{item.id}[/green] \\[{escape(item.category)}]{pin_str}: {escape(item.content)}"
    )


@memory_app.command("delete")
def memory_delete(
    memory_id: Annotated[int, typer.Argument(help="ID of the memory to delete.")],
    db: Annotated[Path | None, typer.Option("--db", help="Path to SQLite memory database.")] = None,
    config: Annotated[Path | None, typer.Option("--config", help="Path to spitha.toml config file.")] = None,
) -> None:
    """Delete a memory by ID."""
    store = _open_memory_store(db, config)
    try:
        removed = store.delete(memory_id)
    finally:
        store.close()

    if removed:
        console.print(f"[green]Deleted memory #{memory_id}.[/green]")
    else:
        err_console.print(f"[yellow]Memory #{memory_id} not found.[/yellow]")
        raise typer.Exit(code=1)


@memory_app.command("stats")
def memory_stats(
    db: Annotated[Path | None, typer.Option("--db", help="Path to SQLite memory database.")] = None,
    config: Annotated[Path | None, typer.Option("--config", help="Path to spitha.toml config file.")] = None,
) -> None:
    """Display SQLite memory store statistics."""
    store = _open_memory_store(db, config)
    try:
        st = store.stats()
    finally:
        store.close()

    table = Table(title="Spitha Memory Stats", show_header=False)
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="bold white")
    for k, v in st.items():
        if isinstance(v, dict):
            val_str = ", ".join(f"{ck}={cv}" for ck, cv in v.items()) or "(none)"
        else:
            val_str = str(v)
        table.add_row(str(k), val_str)
    console.print(table)


# ---------------------------------------------------------------------------
# spitha config [init|show]
# ---------------------------------------------------------------------------


@config_app.command("init")
def config_init(
    path: Annotated[
        Path | None,
        typer.Option(
            "--path",
            "-p",
            help="Destination path (defaults to ./spitha.toml; use --global for user config dir).",
        ),
    ] = None,
    global_config: Annotated[
        bool,
        typer.Option(
            "--global",
            "-g",
            help="Write to the user-level config path (~/.config/spitha/config.toml or %APPDATA%/spitha/config.toml).",
        ),
    ] = False,
    force: Annotated[bool, typer.Option("--force", "-f", help="Overwrite if file already exists.")] = False,
) -> None:
    """Create a default spitha.toml configuration file."""
    if path is not None:
        target = path
    elif global_config:
        target = default_config_path()
    else:
        target = Path.cwd() / "spitha.toml"

    if target.exists() and not force:
        err_console.print(
            f"[yellow]Config file already exists:[/yellow] {target} (use --force to overwrite)"
        )
        raise typer.Exit(code=1)

    written = save_default_config(target)
    console.print(f"[bold green]Created config file:[/bold green] {written.resolve()}")


@config_app.command("show")
def config_show(
    path: Annotated[Path | None, typer.Option("--path", "-p", help="Explicit config file to load.")] = None,
    json_output: Annotated[bool, typer.Option("--json", help="Print resolved config as JSON.")] = False,
) -> None:
    """Display the resolved Spitha configuration (defaults + TOML + env overrides)."""
    try:
        cfg = load_config(path=path)
    except FileNotFoundError as exc:
        err_console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    data = config_to_dict(cfg)
    if json_output:
        typer.echo(json.dumps(data, indent=2))
        return

    table = Table(title="Resolved Spitha Configuration", show_header=True)
    table.add_column("Section", style="cyan", no_wrap=True)
    table.add_column("Key", style="magenta", no_wrap=True)
    table.add_column("Value", style="white")

    for section, val in data.items():
        if isinstance(val, dict):
            if not val:
                table.add_row(section, "-", "{}")
            for k, v in val.items():
                table.add_row(section, str(k), str(v))
        elif isinstance(val, list):
            if not val:
                table.add_row(section, "-", "[]")
            for idx, item in enumerate(val):
                table.add_row(section, f"[{idx}]", json.dumps(item))
        else:
            table.add_row("general", str(section), str(val))

    console.print(table)


def main() -> None:
    """Entry point for the `spitha` console script."""
    app()


__all__ = ["app", "main"]
