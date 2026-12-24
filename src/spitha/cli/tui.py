"""Cross-platform interactive Rich + Prompt-Toolkit TUI with live Markdown, themes & KV-cache HUD."""

from __future__ import annotations

import asyncio
import json
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from prompt_toolkit.completion import CompleteEvent, Completer, Completion
from prompt_toolkit.document import Document
from rich.console import Console, Group
from rich.live import Live
from rich.markdown import Markdown
from rich.markup import escape
from rich.panel import Panel
from rich.rule import Rule
from rich.table import Table
from rich.text import Text

from spitha.cli.banner import render_connection_card, render_welcome_banner
from spitha.cli.themes import SpithaTheme, list_themes, resolve_theme
from spitha.config import SpithaConfig
from spitha.tuner.benchmark import ServerInfo, inspect_server
from spitha.types import StreamEvent, ToolCall, ToolResult, TurnTimings

_RICH_TO_PT_COLORS: dict[str, str] = {
    "black": "ansiblack",
    "red": "ansired",
    "green": "ansigreen",
    "yellow": "ansiyellow",
    "blue": "ansiblue",
    "magenta": "ansimagenta",
    "cyan": "ansicyan",
    "white": "ansiwhite",
    "bright_black": "ansibrightblack",
    "bright_red": "ansibrightred",
    "bright_green": "ansibrightgreen",
    "bright_yellow": "ansibrightyellow",
    "bright_blue": "ansibrightblue",
    "bright_magenta": "ansibrightmagenta",
    "bright_cyan": "ansibrightcyan",
    "bright_white": "ansibrightwhite",
}

SPARK_FRAMES: tuple[str, ...] = ("✦", "✧", "⚡", "✧")
SPARK_FRAMES_ASCII: tuple[str, ...] = ("*", "+", "x", "+")


def _to_pt_color(color: str) -> str:
    """Convert a Rich color string into a prompt_toolkit-compatible color string."""
    cleaned = color.strip()
    if cleaned.startswith("#"):
        return cleaned
    return _RICH_TO_PT_COLORS.get(cleaned.lower(), cleaned)


def _format_compact_tokens(count: int) -> str:
    """Format token count compactly (e.g. 3548 -> '3.5k', 16384 -> '16k', 850 -> '850')."""
    if count >= 1000:
        k = count / 1000.0
        # Prefer exact integer for common powers/multiples like 16384 -> 16k, 8192 -> 8k
        if count % 1024 == 0 and count >= 4096:
            return f"{count // 1024}k"
        if abs(k - round(k)) < 0.05 or k >= 100:
            return f"{round(k)}k"
        return f"{k:.1f}k"
    return str(count)


def format_context_bar(
    used: int,
    limit: int,
    width: int = 10,
    *,
    ascii_only: bool = False,
) -> str:
    """Render a compact visual context progress bar like `[███░░░░░░░]`."""
    w = max(2, int(width))
    ratio = min(1.0, max(0.0, used / limit)) if limit > 0 else 0.0
    filled = round(ratio * w)
    fill_ch = "#" if ascii_only else "█"
    empty_ch = "." if ascii_only else "░"
    return f"[{fill_ch * filled}{empty_ch * (w - filled)}]"


def _effective_prompt_total(timings: TurnTimings) -> int:
    """Return total prompt tokens (cached + newly evaluated) consistently."""
    if timings.prompt_tokens <= 0 and timings.cached_tokens <= 0:
        return 0
    if timings.cached_tokens > 0 and timings.cache_hit_ratio > 0:
        inferred_sum = timings.cached_tokens + timings.prompt_tokens
        sum_ratio = timings.cached_tokens / inferred_sum if inferred_sum > 0 else 0.0
        direct_ratio = (
            timings.cached_tokens / timings.prompt_tokens if timings.prompt_tokens > 0 else 0.0
        )
        if abs(direct_ratio - timings.cache_hit_ratio) < abs(sum_ratio - timings.cache_hit_ratio):
            return timings.prompt_tokens
        return inferred_sum
    if timings.prompt_tokens >= timings.cached_tokens and timings.prompt_tokens > 0:
        return timings.prompt_tokens
    return timings.cached_tokens + timings.prompt_tokens


def format_telemetry_bar(
    timings: TurnTimings,
    *,
    ascii_only: bool = False,
    theme: SpithaTheme | None = None,
) -> Text:
    """Render the live Speed & KV-Cache Telemetry HUD bar with color coding.

    Example:
        ⚡ 48.2 tok/s | TTFT 180ms | KV hit 96.4% (3,420/3,548) | Ctx 22% (3.5k/16k) | Epoch 1
    """
    bolt = "*" if ascii_only else "⚡"
    warn = "!" if ascii_only else "⚠"

    total_prompt = _effective_prompt_total(timings)
    cached = min(timings.cached_tokens, total_prompt) if total_prompt > 0 else timings.cached_tokens

    if timings.cache_hit_ratio > 0:
        hit_pct = timings.cache_hit_ratio * 100.0
    elif total_prompt > 0:
        hit_pct = (cached / total_prompt) * 100.0
    else:
        hit_pct = 0.0

    # Color coding: green >85%, yellow 50-85%, red <50% cache miss warning
    if total_prompt == 0:
        kv_style = "dim"
        kv_suffix = ""
    elif hit_pct > 85.0:
        kv_style = "bold green"
        kv_suffix = ""
    elif hit_pct >= 50.0:
        kv_style = "bold yellow"
        kv_suffix = ""
    else:
        kv_style = "bold red"
        kv_suffix = f" {warn} cache miss"

    ctx_used = timings.context_used_tokens or total_prompt
    ctx_limit = timings.context_limit_tokens
    ctx_pct = (ctx_used / ctx_limit * 100.0) if ctx_limit > 0 else 0.0
    if ctx_pct >= 75.0:
        ctx_style = f"bold {theme.error}" if theme else "bold red"
    elif ctx_pct >= 55.0:
        ctx_style = theme.warning if theme else "yellow"
    else:
        ctx_style = theme.accent_dim if theme else "cyan"

    ttft_style = theme.accent_dim if theme else "bright_cyan"
    epoch_style = theme.accent if theme else "magenta"

    bar = Text()
    bar.append(f"{bolt} ", style="bold bright_yellow")
    bar.append(f"{timings.gen_tps:.1f} tok/s", style="bold white")
    bar.append(" | ", style="dim")
    bar.append(f"TTFT {timings.ttft_ms:.0f}ms", style=ttft_style)
    bar.append(" | ", style="dim")
    bar.append(
        f"KV hit {hit_pct:.1f}% ({cached:,}/{total_prompt:,}){kv_suffix}",
        style=kv_style,
    )
    bar.append(" | ", style="dim")
    if ctx_limit > 0:
        bar.append(
            f"Ctx {ctx_pct:.0f}% ({_format_compact_tokens(ctx_used)}/{_format_compact_tokens(ctx_limit)})",
            style=ctx_style,
        )
    else:
        bar.append(f"Ctx {_format_compact_tokens(ctx_used)}", style=ctx_style)
    bar.append(" | ", style="dim")
    bar.append(f"Epoch {timings.epoch}", style=epoch_style)
    return bar


class _SparkSpinner:
    """Dynamic animated spark/ember spinner renderable refreshed live by Rich.Live."""

    def __init__(
        self,
        label: str,
        theme: SpithaTheme,
        *,
        prefix: str = "  ",
        started_at: float | None = None,
        count_fn: Callable[[], int] | None = None,
        count_unit: str = "chars",
        show_elapsed: bool = True,
        ascii_only: bool = False,
    ) -> None:
        self.label = label
        self.theme = theme
        self.prefix = prefix
        self.started_at = time.perf_counter() if started_at is None else started_at
        self.count_fn = count_fn
        self.count_unit = count_unit
        self.show_elapsed = show_elapsed
        self.ascii_only = ascii_only

    def __rich__(self) -> Text:
        elapsed = max(0.0, time.perf_counter() - self.started_at)
        frames = SPARK_FRAMES_ASCII if self.ascii_only else SPARK_FRAMES
        frame = frames[int(elapsed * 8) % len(frames)]
        ellipsis = "..." if self.ascii_only else "…"

        out = Text()
        if self.prefix:
            out.append(self.prefix, style=self.theme.border)
        out.append(f"{frame} ", style=f"bold {self.theme.warning}")
        out.append(f"{self.label}{ellipsis}", style=f"italic {self.theme.accent_dim}")
        if self.show_elapsed:
            out.append(f" {elapsed:.1f}s", style=self.theme.muted)
        if self.count_fn is not None:
            count = self.count_fn()
            if count > 0:
                out.append(f" ({count:,} {self.count_unit})", style=self.theme.muted)
        return out


class _StreamingFooter:
    """Subtle live streaming speed indicator shown while Markdown streams."""

    def __init__(
        self,
        theme: SpithaTheme,
        *,
        started_at: float,
        chunk_count_fn: Callable[[], int],
        char_count_fn: Callable[[], int],
        ascii_only: bool = False,
    ) -> None:
        self.theme = theme
        self.started_at = started_at
        self.chunk_count_fn = chunk_count_fn
        self.char_count_fn = char_count_fn
        self.ascii_only = ascii_only

    def __rich__(self) -> Text:
        elapsed = max(0.05, time.perf_counter() - self.started_at)
        chunks = self.chunk_count_fn()
        chars = self.char_count_fn()
        est_tokens = max(chunks, chars // 4)
        est_tps = est_tokens / elapsed if est_tokens > 0 else 0.0
        bolt = "*" if self.ascii_only else "⚡"
        dot = " | " if self.ascii_only else " · "

        line = Text()
        line.append(f"{bolt} ", style=f"bold {self.theme.warning}")
        line.append("streaming", style=f"italic {self.theme.muted}")
        line.append(f"{dot}{elapsed:.1f}s", style=self.theme.muted)
        if est_tps > 0:
            line.append(f"{dot}~{est_tps:.0f} tok/s", style=self.theme.accent_dim)
        return line


def copy_to_clipboard(text: str) -> tuple[bool, str]:
    """Copy UTF-8 text to the system clipboard using stdlib subprocess (zero extra deps)."""
    if sys.platform == "win32":
        candidates: list[list[str]] = [["clip"]]
    elif sys.platform == "darwin":
        candidates = [["pbcopy"]]
    else:
        candidates = [
            ["wl-copy"],
            ["xclip", "-selection", "clipboard"],
            ["xsel", "--clipboard", "--input"],
        ]

    payload = text.encode("utf-8")
    last_err = ""
    for cmd in candidates:
        exe = shutil.which(cmd[0])
        if exe is None:
            continue
        try:
            subprocess.run(
                [exe, *cmd[1:]],
                input=payload,
                check=True,
                timeout=5.0,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            return True, cmd[0]
        except Exception as exc:  # noqa: BLE001
            last_err = f"{cmd[0]} failed: {exc}"

    if last_err:
        return False, last_err
    tried = ", ".join(c[0] for c in candidates)
    return False, f"No clipboard utility found (tried: {tried})."


@dataclass
class SessionStats:
    """Cumulative session performance & KV-cache telemetry."""

    timings: list[TurnTimings] = field(default_factory=list)
    tool_calls: int = 0
    spill_count: int = 0
    total_spilled_chars: int = 0

    def record_timings(self, t: TurnTimings) -> None:
        self.timings.append(t)

    def record_tool_result(self, result: ToolResult) -> None:
        self.tool_calls += 1
        if result.spilled_id:
            self.spill_count += 1
            self.total_spilled_chars += result.original_chars

    @property
    def turns(self) -> int:
        return len(self.timings)

    @property
    def avg_gen_tps(self) -> float:
        vals = [t.gen_tps for t in self.timings if t.gen_tps > 0]
        return sum(vals) / len(vals) if vals else 0.0

    @property
    def avg_ttft_ms(self) -> float:
        vals = [t.ttft_ms for t in self.timings if t.ttft_ms > 0]
        return sum(vals) / len(vals) if vals else 0.0

    @property
    def total_cached_tokens(self) -> int:
        return sum(t.cached_tokens for t in self.timings)

    @property
    def total_prompt_tokens(self) -> int:
        return sum(_effective_prompt_total(t) for t in self.timings)

    @property
    def total_generated_tokens(self) -> int:
        return sum(t.generated_tokens for t in self.timings)

    @property
    def overall_cache_hit_pct(self) -> float:
        total = self.total_prompt_tokens
        if total <= 0:
            return 0.0
        return min(100.0, (self.total_cached_tokens / total) * 100.0)


class _ThinkTagSplitter:
    """Incremental parser splitting inline <think>...</think> blocks from normal tokens."""

    OPEN_TAG = "<think>"
    CLOSE_TAG = "</think>"

    def __init__(self) -> None:
        self.in_think = False
        self._buf = ""

    def feed(self, chunk: str) -> list[tuple[bool, str]]:
        """Return list of (is_reasoning, text) segments from an incoming token chunk."""
        if not chunk:
            return []
        self._buf += chunk
        out: list[tuple[bool, str]] = []

        while self._buf:
            target = self.CLOSE_TAG if self.in_think else self.OPEN_TAG
            idx = self._buf.find(target)
            if idx != -1:
                if idx > 0:
                    out.append((self.in_think, self._buf[:idx]))
                self._buf = self._buf[idx + len(target) :]
                self.in_think = not self.in_think
                continue

            # Hold back any suffix that could be a partial prefix of target tag
            hold = 0
            max_check = min(len(self._buf), len(target) - 1)
            for size in range(max_check, 0, -1):
                if self._buf.endswith(target[:size]):
                    hold = size
                    break
            emit_len = len(self._buf) - hold
            if emit_len > 0:
                out.append((self.in_think, self._buf[:emit_len]))
                self._buf = self._buf[emit_len:]
            break

        return out

    def flush(self) -> list[tuple[bool, str]]:
        if not self._buf:
            return []
        rem = self._buf
        self._buf = ""
        return [(self.in_think, rem)]


class SpithaSlashCompleter(Completer):
    """Dropdown slash-command and sub-argument completer with descriptions."""

    SLASH_COMMANDS: tuple[tuple[str, str], ...] = (
        ("/help", "Show available slash commands"),
        ("/stats", "Show session speed, KV-cache & spill telemetry"),
        ("/doctor", "Inspect live llama-server health, props, slots & latency"),
        ("/copy", "Copy the last assistant response to the system clipboard"),
        ("/export", "Export conversation history & stats to a Markdown file"),
        ("/compact", "Manually trigger epoch compaction now"),
        ("/memory", "Search or list saved long-term memories"),
        ("/remember", "Save a pinned long-term memory directly"),
        ("/mcp", "List configured MCP servers and lazy-loaded tools"),
        ("/think", "Toggle live reasoning stream (or '/think last')"),
        ("/theme", "List or switch TUI color theme live"),
        ("/clear", "Start a fresh session epoch"),
        ("/quit", "Exit Spitha"),
        ("/exit", "Exit Spitha"),
    )

    _THEME_META: dict[str, str] = {
        "auto": "Auto-detect Omarchy theme or fallback to Tokyo Night",
        "omarchy": "Live Omarchy desktop colors.toml palette",
        "tokyo-night": "Deep indigo & blue-violet dark theme",
        "catppuccin": "Pastel Mocha dark palette",
        "minimal": "Clean high-contrast minimal dark palette",
        "amber": "Warm retro amber terminal palette",
    }

    def get_completions(
        self, document: Document, complete_event: CompleteEvent
    ) -> Iterable[Completion]:
        text = document.text_before_cursor
        if "\n" in text or not text.startswith("/"):
            return

        # Sub-argument completion for `/theme <name>`
        if text.lower().startswith("/theme "):
            arg = text[len("/theme ") :]
            if " " in arg:
                return
            prefix = arg.lower()
            for theme_name in list_themes():
                if theme_name.startswith(prefix):
                    yield Completion(
                        theme_name,
                        start_position=-len(arg),
                        display=theme_name,
                        display_meta=self._THEME_META.get(theme_name, "Built-in theme"),
                    )
            return

        # Sub-argument completion for `/think last`
        if text.lower().startswith("/think "):
            arg = text[len("/think ") :]
            if " " in arg:
                return
            if "last".startswith(arg.lower()):
                yield Completion(
                    "last",
                    start_position=-len(arg),
                    display="last",
                    display_meta="Inspect previous turn's full reasoning",
                )
            return

        # Top-level slash command completion
        if " " in text:
            return
        prefix = text.lower()
        for cmd, desc in self.SLASH_COMMANDS:
            if cmd.startswith(prefix):
                yield Completion(
                    cmd,
                    start_position=-len(text),
                    display=cmd,
                    display_meta=desc,
                )


_EXIT_CODE_RE = re.compile(r"exit[_\s]code\s*[:=]\s*(-?\d+)", re.IGNORECASE)


def _format_byte_size(num_bytes: int) -> str:
    if num_bytes >= 1024 * 1024:
        return f"{num_bytes / (1024 * 1024):.1f} MB"
    if num_bytes >= 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes} B"


def _extract_exit_code(content: str) -> int | None:
    """Extract numeric exit code from run_shell output header if present."""
    first_line = content.splitlines()[0] if content else ""
    match = _EXIT_CODE_RE.search(first_line) or _EXIT_CODE_RE.search(content[:200])
    if match:
        try:
            return int(match.group(1))
        except ValueError:
            return None
    return None


def _brief_args(arguments: dict[str, Any], max_len: int = 80) -> str:
    """Format tool call arguments compactly for inline badge display."""
    if not arguments:
        return ""
    parts: list[str] = []
    for k, v in arguments.items():
        if isinstance(v, str):
            val = v.replace("\n", "\\n")
            if len(val) > 36:
                val = val[:33] + "..."
            parts.append(f"{k}={val!r}")
        else:
            raw = json.dumps(v, ensure_ascii=False)
            if len(raw) > 36:
                raw = raw[:33] + "..."
            parts.append(f"{k}={raw}")
    joined = ", ".join(parts)
    if len(joined) > max_len:
        return joined[: max_len - 3] + "..."
    return joined


def _format_tool_args(name: str, arguments: dict[str, Any], max_len: int = 80) -> str:
    """Format tool call arguments concisely with smart summaries for write_file & edit_file."""
    if not arguments:
        return ""

    if name == "write_file" and "path" in arguments:
        path = str(arguments.get("path", ""))
        content = arguments.get("content")
        if isinstance(content, str):
            num_bytes = len(content.encode("utf-8"))
            line_count = len(content.splitlines()) if content else 0
            size_str = _format_byte_size(num_bytes)
            if line_count > 0:
                return f"path={path!r}, {line_count} lines, {size_str}"
            return f"path={path!r}, {size_str}"
        return f"path={path!r}"

    if name == "edit_file" and "path" in arguments:
        path = str(arguments.get("path", ""))
        old_text = arguments.get("old_text")
        new_text = arguments.get("new_text")
        if isinstance(old_text, str) and isinstance(new_text, str):
            old_lines = len(old_text.splitlines()) if old_text else 0
            new_lines = len(new_text.splitlines()) if new_text else 0
            return f"path={path!r}, -{old_lines}/+{new_lines} lines"
        return f"path={path!r}"

    return _brief_args(arguments, max_len=max_len)


def _supports_unicode(console: Console) -> bool:
    encoding = (console.encoding or "").lower()
    return "utf" in encoding


class SpithaTUI:
    """Interactive terminal interface for Spitha with live Markdown, themes & KV-cache HUD."""

    COMMANDS: tuple[tuple[str, str], ...] = (
        ("/help", "Show available slash commands"),
        ("/stats", "Show session speed, KV-cache & spill telemetry"),
        ("/doctor", "Inspect live llama-server health, props, slots & latency"),
        ("/copy", "Copy the last assistant response to clipboard"),
        ("/export [path]", "Export conversation history & telemetry to Markdown"),
        ("/compact", "Manually trigger epoch compaction now"),
        ("/memory [query]", "Search or list saved long-term memories"),
        ("/remember <fact>", "Save a pinned long-term memory directly"),
        ("/mcp", "List configured MCP servers and lazy-loaded tools"),
        ("/think [last]", "Toggle live reasoning output or inspect last reasoning"),
        ("/theme [name]", "List themes or switch theme live"),
        ("/clear", "Start a fresh session epoch"),
        ("/quit", "Exit Spitha (alias: /exit)"),
    )

    def __init__(
        self,
        agent: Any,
        config: SpithaConfig,
        *,
        memory_store: Any | None = None,
        mcp_manager: Any | None = None,
        spill_store: Any | None = None,
        console: Console | None = None,
        show_thinking: bool = False,
        theme: SpithaTheme | str | None = None,
        server_info: ServerInfo | None = None,
        auto_detect_ctx: bool = True,
    ) -> None:
        self.agent = agent
        self.config = config
        self.memory_store = memory_store
        self.mcp_manager = mcp_manager
        self.spill_store = spill_store
        self.console = console or Console()
        self.show_thinking = show_thinking
        self.stats = SessionStats()
        self.last_thinking: str = ""
        self._last_response: str = ""
        self._last_timings: TurnTimings | None = None
        self.server_info: ServerInfo | None = server_info
        self._auto_detect_ctx = auto_detect_ctx
        self._ascii_only = not _supports_unicode(self.console)
        self._prompt_session: Any | None = None

        if isinstance(theme, SpithaTheme):
            self.theme = theme
        else:
            theme_name = theme if isinstance(theme, str) else getattr(config, "theme", "auto")
            try:
                self.theme = resolve_theme(theme_name)
            except ValueError:
                self.theme = resolve_theme("auto")

    def _build_pt_style(self) -> Any:
        """Build a prompt_toolkit Style reflecting `self.theme`."""
        from prompt_toolkit.styles import Style

        t = self.theme
        bg = _to_pt_color(t.toolbar_bg)
        fg = _to_pt_color(t.toolbar_fg)
        acc = _to_pt_color(t.toolbar_accent)
        prompt_c = _to_pt_color(t.prompt)
        muted_c = _to_pt_color(t.muted)
        good_c = _to_pt_color(t.success)
        warn_c = _to_pt_color(t.warning)
        err_c = _to_pt_color(t.error)
        dim_acc = _to_pt_color(t.accent_dim)

        return Style.from_dict(
            {
                "prompt": f"bold {prompt_c}",
                "rprompt": f"{muted_c}",
                "bottom-toolbar": f"bg:{bg} {fg}",
                "bottom-toolbar.text": f"bg:{bg} {fg}",
                "toolbar.brand": f"bg:{bg} bold {acc}",
                "toolbar.sep": f"bg:{bg} {muted_c}",
                "toolbar.model": f"bg:{bg} {fg}",
                "toolbar.tps": f"bg:{bg} bold {fg}",
                "toolbar.kv.good": f"bg:{bg} bold {good_c}",
                "toolbar.kv.warn": f"bg:{bg} bold {warn_c}",
                "toolbar.kv.bad": f"bg:{bg} bold {err_c}",
                "toolbar.kv.dim": f"bg:{bg} {muted_c}",
                "toolbar.ctx.ok": f"bg:{bg} {dim_acc}",
                "toolbar.ctx.warn": f"bg:{bg} {warn_c}",
                "toolbar.ctx.high": f"bg:{bg} bold {err_c}",
                "toolbar.epoch": f"bg:{bg} {acc}",
                "toolbar.theme": f"bg:{bg} {muted_c}",
                "completion-menu": f"bg:{bg} {fg}",
                "completion-menu.completion": f"bg:{bg} {fg}",
                "completion-menu.completion.current": f"bg:{acc} #000000 bold",
                "completion-menu.meta.completion": f"bg:{bg} {muted_c}",
                "completion-menu.meta.completion.current": f"bg:{acc} #000000",
            }
        )

    def _agent_display_name(self) -> str:
        agent_cfg = getattr(self.config, "agent", None)
        name = (getattr(agent_cfg, "name", "") or "").strip() if agent_cfg is not None else ""
        return name or "Spitha"

    def _user_display_name(self) -> str:
        agent_cfg = getattr(self.config, "agent", None)
        uname = (getattr(agent_cfg, "user_name", "") or "").strip() if agent_cfg is not None else ""
        return uname or "You"

    def _display_model_name(self) -> str:
        if (
            self.server_info is not None
            and self.server_info.model_alias
            and self.config.server.model in ("", "local")
        ):
            return self.server_info.model_alias
        return self.config.server.model

    def _current_context_usage(self) -> tuple[int, int, int]:
        """Return (used_tokens, limit_tokens, epoch) from latest timings or ContextManager."""
        limit = self.config.context.n_ctx
        if self.server_info is not None and self.server_info.n_ctx > 0 and self._auto_detect_ctx:
            limit = self.server_info.n_ctx
        epoch = 1
        used = 0
        ctx_mgr = getattr(self.agent, "context", None)
        if ctx_mgr is not None:
            epoch = int(getattr(ctx_mgr, "epoch", 1) or 1)
            if hasattr(ctx_mgr, "estimate_context_tokens"):
                used = int(ctx_mgr.estimate_context_tokens() or 0)
            elif hasattr(ctx_mgr, "estimate_tokens"):
                used = int(ctx_mgr.estimate_tokens() or 0)
        if self._last_timings is not None:
            if self._last_timings.context_limit_tokens > 0:
                limit = self._last_timings.context_limit_tokens
            if self._last_timings.context_used_tokens > 0:
                used = max(used, self._last_timings.context_used_tokens)
            epoch = self._last_timings.epoch
        return used, limit, epoch

    def _render_bottom_toolbar(self) -> list[tuple[str, str]]:
        """Render the pinned prompt_toolkit bottom status bar with live telemetry."""
        sep = " | " if self._ascii_only else " │ "
        bolt = "*" if self._ascii_only else "⚡"
        used, limit, epoch = self._current_context_usage()
        ctx_pct = (used / limit * 100.0) if limit > 0 else 0.0
        ctx_bar = format_context_bar(used, limit, width=10, ascii_only=self._ascii_only)

        if ctx_pct >= 75.0:
            ctx_cls = "class:toolbar.ctx.high"
        elif ctx_pct >= 55.0:
            ctx_cls = "class:toolbar.ctx.warn"
        else:
            ctx_cls = "class:toolbar.ctx.ok"

        t = self._last_timings
        if t is not None:
            tps_str = f"{bolt} {t.gen_tps:.1f} tok/s"
            total_prompt = _effective_prompt_total(t)
            if t.cache_hit_ratio > 0:
                hit_pct = t.cache_hit_ratio * 100.0
            elif total_prompt > 0:
                hit_pct = (min(t.cached_tokens, total_prompt) / total_prompt) * 100.0
            else:
                hit_pct = 0.0

            if total_prompt == 0:
                kv_cls = "class:toolbar.kv.dim"
                kv_str = "KV --"
            elif hit_pct > 85.0:
                kv_cls = "class:toolbar.kv.good"
                kv_str = f"KV {hit_pct:.1f}%"
            elif hit_pct >= 50.0:
                kv_cls = "class:toolbar.kv.warn"
                kv_str = f"KV {hit_pct:.1f}%"
            else:
                kv_cls = "class:toolbar.kv.bad"
                kv_str = f"KV {hit_pct:.1f}%"
        else:
            tps_str = f"{bolt} -- tok/s"
            kv_cls = "class:toolbar.kv.dim"
            kv_str = "KV --"

        ctx_label = (
            f"{ctx_bar} {ctx_pct:.0f}% ({_format_compact_tokens(used)}/{_format_compact_tokens(limit)})"
            if limit > 0
            else f"{ctx_bar} {_format_compact_tokens(used)}"
        )

        brand_name = self._agent_display_name()
        brand_label = f" {brand_name.lower()}" if brand_name.lower() == "spitha" else f" {brand_name}"

        return [
            ("class:toolbar.brand", brand_label),
            ("class:toolbar.sep", sep),
            ("class:toolbar.model", self._display_model_name()),
            ("class:toolbar.sep", sep),
            ("class:toolbar.tps", tps_str),
            ("class:toolbar.sep", sep),
            (kv_cls, kv_str),
            ("class:toolbar.sep", sep),
            (ctx_cls, ctx_label),
            ("class:toolbar.sep", sep),
            ("class:toolbar.epoch", f"E{epoch}"),
            ("class:toolbar.sep", sep),
            ("class:toolbar.theme", f"{self.theme.name} "),
        ]

    def _build_key_bindings(self) -> Any:
        """Enter submits (or applies completion); Ctrl+J and Alt+Enter insert a newline."""
        from prompt_toolkit.key_binding import KeyBindings

        kb = KeyBindings()

        @kb.add("enter")
        def _submit(event: Any) -> None:
            buf = event.current_buffer
            if buf.complete_state:
                comp = buf.complete_state.current_completion
                if comp is None and buf.complete_state.completions:
                    comp = buf.complete_state.completions[0]
                if comp is not None:
                    buf.apply_completion(comp)
                    return
            buf.validate_and_handle()

        @kb.add("escape", "enter")
        def _alt_enter_newline(event: Any) -> None:
            event.current_buffer.insert_text("\n")

        @kb.add("c-j")
        def _ctrl_j_newline(event: Any) -> None:
            event.current_buffer.insert_text("\n")

        return kb

    def _init_prompt_session(self) -> Any | None:
        """Create a prompt_toolkit session if stdin/stdout are interactive TTYs."""
        if not (sys.stdin.isatty() and sys.stdout.isatty()):
            return None
        try:
            from prompt_toolkit import PromptSession
            from prompt_toolkit.history import FileHistory
            from prompt_toolkit.styles import DynamicStyle

            history_path = self.config.data_dir / "history.txt"
            history_path.parent.mkdir(parents=True, exist_ok=True)
            return PromptSession(
                history=FileHistory(str(history_path)),
                completer=SpithaSlashCompleter(),
                complete_while_typing=True,
                multiline=True,
                key_bindings=self._build_key_bindings(),
                bottom_toolbar=self._render_bottom_toolbar,
                style=DynamicStyle(self._build_pt_style),
                rprompt=lambda: [
                    (
                        "class:rprompt",
                        "Enter send · Ctrl+J/Alt+Enter newline · /help"
                        if not self._ascii_only
                        else "Enter send | Ctrl+J/Alt+Enter newline | /help",
                    )
                ],
            )
        except Exception:
            return None

    async def _probe_startup_server(self) -> ServerInfo | None:
        """Fast, non-fatal server probe on startup to populate the live connection card."""
        try:
            info = await inspect_server(
                self.config.server.base_url,
                api_key=self.config.server.api_key,
                timeout_s=2.5,
            )
        except Exception:
            return None

        self.server_info = info
        if self._auto_detect_ctx and info.n_ctx > 0:
            self.config.context.n_ctx = info.n_ctx
            ctx_mgr = getattr(self.agent, "context", None)
            if ctx_mgr is not None and hasattr(ctx_mgr, "config"):
                ctx_mgr.config.n_ctx = info.n_ctx
        return info

    async def _read_user_input(self) -> str | None:
        """Read user input via prompt_toolkit (with ruled header) or stdin fallback."""
        if self._prompt_session is not None:
            try:
                self.console.print(Rule(style=self.theme.border))
                prompt_glyph = "> " if self._ascii_only else "❯ "
                return await self._prompt_session.prompt_async(
                    [("class:prompt", f"spitha {prompt_glyph}")]
                )
            except (EOFError, KeyboardInterrupt):
                return None

        # Non-TTY / headless fallback
        if sys.stdin.isatty():
            self.console.print(
                f"[bold {self.theme.prompt}]spitha>[/bold {self.theme.prompt}] ",
                end="",
            )
        line = await asyncio.to_thread(sys.stdin.readline)
        if not line:
            return None
        return line.rstrip("\r\n")

    def render_banner(self, server_info: ServerInfo | None = None) -> None:
        """Display the gradient SPITHA geometric wordmark and live connection card."""
        info = server_info if server_info is not None else self.server_info
        banner = render_welcome_banner(
            self.config,
            self.theme,
            server_info=info,
            width=self.console.width,
            ascii_only=self._ascii_only,
            memory_enabled=self.memory_store is not None,
            mcp_count=len(self.config.mcp_servers),
        )
        self.console.print(banner)
        self.console.print()

    def render_user_message(self, text: str) -> None:
        """Echo submitted user input with a clean vertical accent rail."""
        rail = "|" if self._ascii_only else "┃"
        t = self.theme
        block = Text()
        block.append(f"{rail} ", style=f"bold {t.accent}")
        block.append(f"{self._user_display_name()}\n", style=f"bold {t.accent}")
        for idx, line in enumerate(text.splitlines() or [""]):
            if idx > 0:
                block.append("\n")
            block.append(f"{rail} ", style=t.border)
            block.append(line, style="white")
        self.console.print(block)
        self.console.print()

    def render_assistant_header(self) -> None:
        """Render a clean assistant reply header above Markdown output."""
        bolt = "*" if self._ascii_only else "⚡"
        rail = "|" if self._ascii_only else "┃"
        t = self.theme
        hdr = Text()
        hdr.append(f"{rail} ", style=f"bold {t.accent_dim}")
        hdr.append(f"{bolt} ", style=f"bold {t.warning}")
        hdr.append(self._agent_display_name(), style=f"bold {t.accent_dim}")
        self.console.print(hdr)

    def render_help(self) -> None:
        t = self.theme
        table = Table(title="Spitha Slash Commands", box=None, show_header=True, pad_edge=False)
        table.add_column("Command", style=f"bold {t.accent}", no_wrap=True)
        table.add_column("Description", style="white")
        for cmd, desc in self.COMMANDS:
            table.add_row(cmd, desc)
        self.console.print(table)

    def render_stats(self) -> None:
        t = self.theme
        table = Table(
            title="Session Telemetry & KV-Cache Stats",
            show_header=False,
            border_style=t.border,
        )
        table.add_column("Metric", style=t.accent_dim, no_wrap=True)
        table.add_column("Value", style="bold white")

        table.add_row("Turns completed", str(self.stats.turns))
        table.add_row("Avg generation speed", f"{self.stats.avg_gen_tps:.1f} tok/s")
        table.add_row("Avg TTFT", f"{self.stats.avg_ttft_ms:.0f} ms")
        table.add_row("Overall KV cache hit", f"{self.stats.overall_cache_hit_pct:.1f}%")
        table.add_row("Tokens saved by KV cache", f"{self.stats.total_cached_tokens:,}")
        table.add_row("Total prompt tokens", f"{self.stats.total_prompt_tokens:,}")
        table.add_row("Total generated tokens", f"{self.stats.total_generated_tokens:,}")
        table.add_row("Tool calls executed", str(self.stats.tool_calls))

        spill_info = f"{self.stats.spill_count} spills ({self.stats.total_spilled_chars:,} chars)"
        if self.spill_store is not None and hasattr(self.spill_store, "stats"):
            try:
                s = self.spill_store.stats()
                if isinstance(s, dict):
                    count = s.get("spill_count", self.stats.spill_count)
                    chars = s.get("total_spilled_chars", self.stats.total_spilled_chars)
                    files = s.get("files_on_disk", count)
                    spill_info = f"{count} spills ({chars:,} chars, {files} files on disk)"
            except Exception:
                pass
        table.add_row("Spill-to-disk stats", spill_info)

        used, limit, epoch = self._current_context_usage()
        ctx_bar = format_context_bar(used, limit, width=10, ascii_only=self._ascii_only)
        table.add_row("Current epoch", str(epoch))
        table.add_row("Estimated context", f"{ctx_bar} {used:,} / {limit:,} tokens")
        table.add_row("Active theme", self.theme.name)

        self.console.print(table)

    async def handle_slash_command(self, raw: str) -> bool:
        """Process a slash command. Returns True if the TUI should exit."""
        stripped = raw.strip()
        parts = stripped.split(maxsplit=1)
        cmd = parts[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""

        if cmd in ("/quit", "/exit"):
            self.console.print(f"[{self.theme.muted}]Goodbye.[/{self.theme.muted}]")
            return True

        if cmd == "/help":
            self.render_help()
            return False

        if cmd == "/stats":
            self.render_stats()
            return False

        if cmd == "/doctor":
            await self._cmd_doctor()
            return False

        if cmd == "/copy":
            self._cmd_copy()
            return False

        if cmd == "/export":
            self._cmd_export(arg)
            return False

        if cmd == "/think":
            self._cmd_think(arg)
            return False

        if cmd == "/theme":
            self._cmd_theme(arg)
            return False

        if cmd == "/clear":
            await self._cmd_clear()
            return False

        if cmd == "/compact":
            await self._cmd_compact()
            return False

        if cmd == "/memory":
            self._cmd_memory(arg)
            return False

        if cmd == "/remember":
            self._cmd_remember(arg)
            return False

        if cmd == "/mcp":
            await self._cmd_mcp()
            return False

        self.console.print(
            f"[{self.theme.warning}]Unknown command:[/{self.theme.warning}] {escape(cmd)} (try /help)"
        )
        return False

    async def _cmd_doctor(self) -> None:
        """Inspect live llama-server health, props, slots & latency right inside chat."""
        t = self.theme
        try:
            info = await inspect_server(
                self.config.server.base_url,
                api_key=self.config.server.api_key,
                timeout_s=5.0,
            )
        except Exception as exc:
            self.console.print(
                f"[bold {t.error}]Doctor check failed:[/bold {t.error}] {escape(str(exc))}"
            )
            return

        self.server_info = info
        if self._auto_detect_ctx and info.n_ctx > 0:
            self.config.context.n_ctx = info.n_ctx
            ctx_mgr = getattr(self.agent, "context", None)
            if ctx_mgr is not None and hasattr(ctx_mgr, "config"):
                ctx_mgr.config.n_ctx = info.n_ctx

        card = render_connection_card(
            self.config,
            self.theme,
            server_info=info,
            ascii_only=self._ascii_only,
            memory_enabled=self.memory_store is not None,
            mcp_count=len(self.config.mcp_servers),
        )
        card.title = "Spitha Doctor"
        card.title_align = "left"
        self.console.print(card)

        if info.model_path:
            self.console.print(
                f"[{t.muted}]Model path: {escape(info.model_path)}[/{t.muted}]"
            )
        if info.total_slots > 1:
            self.console.print(
                f"[{t.warning}]Warning: {info.total_slots} parallel slots active "
                f"(-np {info.total_slots}); restart with -np 1 for maximum KV cache.[/{t.warning}]"
            )
        if not info.healthy and info.health_status:
            self.console.print(
                f"[{t.error}]Status: {escape(info.health_status)}[/{t.error}]"
            )

    def _cmd_copy(self) -> None:
        """Copy the last assistant response to the system clipboard."""
        t = self.theme
        ok_glyph = "OK" if self._ascii_only else "✓"
        if not self._last_response.strip():
            self.console.print(
                f"[{t.muted}]No assistant response to copy yet.[/{t.muted}]"
            )
            return

        ok, detail = copy_to_clipboard(self._last_response)
        if ok:
            self.console.print(
                f"[bold {t.success}]{ok_glyph} Copied {len(self._last_response):,} chars "
                f"to clipboard[/bold {t.success}] [{t.muted}]({escape(detail)})[/{t.muted}]"
            )
        else:
            self.console.print(
                f"[{t.warning}]Clipboard copy unavailable:[/{t.warning}] {escape(detail)}"
            )

    def _cmd_export(self, arg: str) -> None:
        """Export conversation history and session stats to a Markdown file."""
        t = self.theme
        ok_glyph = "OK" if self._ascii_only else "✓"
        if arg:
            raw_path = Path(arg).expanduser()
            target = raw_path if raw_path.is_absolute() else (self.config.workspace / raw_path)
        else:
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            target = self.config.workspace / f"spitha-chat-{stamp}.md"

        lines: list[str] = [
            "# Spitha Chat Transcript",
            "",
            f"- **Exported**: {datetime.now().isoformat(timespec='seconds')}",
            f"- **Model**: `{self._display_model_name()}`",
            f"- **Server**: `{self.config.server.base_url}`",
            f"- **Workspace**: `{self.config.workspace}`",
            "",
            "## Session Telemetry",
            "",
            f"- **Turns**: {self.stats.turns}",
            f"- **Avg generation speed**: {self.stats.avg_gen_tps:.1f} tok/s",
            f"- **Avg TTFT**: {self.stats.avg_ttft_ms:.0f} ms",
            f"- **Overall KV cache hit**: {self.stats.overall_cache_hit_pct:.1f}%",
            f"- **Tokens saved by KV cache**: {self.stats.total_cached_tokens:,}",
            f"- **Tool calls**: {self.stats.tool_calls} ({self.stats.spill_count} spills)",
            "",
            "## Conversation",
            "",
        ]

        ctx_mgr = getattr(self.agent, "context", None)
        messages: list[Any] = []
        if ctx_mgr is not None:
            if hasattr(ctx_mgr, "messages"):
                messages = list(ctx_mgr.messages)
            elif hasattr(ctx_mgr, "to_openai_messages"):
                messages = list(ctx_mgr.to_openai_messages())

        if not messages:
            lines.append("_(No messages recorded yet.)_")
        else:
            for msg in messages:
                if isinstance(msg, dict):
                    role = str(msg.get("role", "unknown"))
                    content = str(msg.get("content", ""))
                    name = msg.get("name")
                    tool_calls = msg.get("tool_calls") or []
                else:
                    role = str(getattr(msg, "role", "unknown"))
                    content = str(getattr(msg, "content", ""))
                    name = getattr(msg, "name", None)
                    tool_calls = list(getattr(msg, "tool_calls", []) or [])

                if role == "system":
                    continue
                heading = role.capitalize()
                if role == "tool" and name:
                    heading = f"Tool (`{name}`)"
                lines.append(f"### {heading}")
                lines.append("")
                if content.strip():
                    lines.append(content.strip())
                    lines.append("")
                if tool_calls:
                    for tc in tool_calls:
                        if isinstance(tc, dict):
                            fn = tc.get("function", {})
                            tc_name = fn.get("name", tc.get("name", "tool"))
                            tc_args = fn.get("arguments", tc.get("arguments", {}))
                        else:
                            tc_name = getattr(tc, "name", "tool")
                            tc_args = json.dumps(
                                getattr(tc, "arguments", {}),
                                sort_keys=True,
                                ensure_ascii=False,
                            )
                        lines.append(f"- Tool call: `{tc_name}({tc_args})`")
                    lines.append("")

        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
        except OSError as exc:
            self.console.print(
                f"[bold {t.error}]Export failed:[/bold {t.error}] {escape(str(exc))}"
            )
            return

        self.console.print(
            f"[bold {t.success}]{ok_glyph} Exported conversation to[/bold {t.success}] "
            f"{escape(str(target))}"
        )

    def _cmd_think(self, arg: str) -> None:
        if arg.lower() == "last":
            if not self.last_thinking.strip():
                self.console.print(
                    f"[{self.theme.muted}]No reasoning recorded for the previous turn.[/{self.theme.muted}]"
                )
                return
            self.console.print(
                Panel(
                    Text(self.last_thinking.strip(), style="dim italic"),
                    title="Last Turn Reasoning",
                    border_style=self.theme.border,
                    padding=(0, 1),
                )
            )
            return

        self.show_thinking = not self.show_thinking
        state = "visible (live stream)" if self.show_thinking else "compact spinner (/think last)"
        self.console.print(
            f"[{self.theme.muted}]Reasoning / <think> display is now [bold]{state}[/bold].[/{self.theme.muted}]"
        )

    def _cmd_theme(self, arg: str) -> None:
        if not arg:
            table = Table(
                title="Spitha Themes",
                box=None,
                show_header=True,
                pad_edge=False,
            )
            table.add_column("Theme", style=f"bold {self.theme.accent}", no_wrap=True)
            table.add_column("Preview", no_wrap=True)
            table.add_column("Status", style="white")
            for name in list_themes():
                resolved = resolve_theme(name)
                is_active = name == self.theme.name or (
                    name == "auto" and self.theme.name == "omarchy"
                )
                swatch = Text()
                swatch.append("■■ ", style=resolved.accent)
                swatch.append("■■ ", style=resolved.success)
                swatch.append("■■ ", style=resolved.warning)
                swatch.append("■■", style=resolved.error)
                note = "active" if name == self.theme.name else ""
                if name == "auto" and not note:
                    note = f"resolves -> {resolved.name}"
                elif is_active and not note:
                    note = f"active ({resolved.name})"
                table.add_row(name, swatch, note)
            self.console.print(table)
            self.console.print(
                f"[{self.theme.muted}]Switch live with: /theme <name>[/{self.theme.muted}]"
            )
            return

        try:
            new_theme = resolve_theme(arg)
        except ValueError as exc:
            self.console.print(f"[{self.theme.warning}]{escape(str(exc))}[/{self.theme.warning}]")
            return

        self.theme = new_theme
        self.console.print(
            f"[{self.theme.success}]Switched theme to[/{self.theme.success}] "
            f"[bold {self.theme.accent}]{escape(new_theme.name)}[/bold {self.theme.accent}]."
        )

    async def _cmd_clear(self) -> None:
        if hasattr(self.agent, "reset"):
            res = self.agent.reset()
            if asyncio.iscoroutine(res):
                await res
        elif hasattr(self.agent, "clear"):
            res = self.agent.clear()
            if asyncio.iscoroutine(res):
                await res
        else:
            ctx = getattr(self.agent, "context", None)
            if ctx is not None and hasattr(ctx, "reset"):
                preamble = ""
                if self.memory_store is not None and hasattr(
                    self.memory_store, "build_epoch_preamble"
                ):
                    preamble = self.memory_store.build_epoch_preamble(
                        max_chars=self.config.memory.max_preamble_chars
                    )
                ctx.reset(new_preamble=preamble)
        self.last_thinking = ""
        self._last_response = ""
        self.console.print(
            f"[{self.theme.success}]Started a fresh session epoch.[/{self.theme.success}]"
        )

    async def _cmd_compact(self) -> None:
        if hasattr(self.agent, "compact"):
            res = self.agent.compact()
            if hasattr(res, "__aiter__"):
                last_msg = "Epoch compacted."
                async for ev in res:
                    if isinstance(ev, StreamEvent) and ev.text:
                        last_msg = ev.text
                self.console.print(
                    Panel(last_msg, title="Epoch Compaction", border_style=self.theme.accent)
                )
                return
            if asyncio.iscoroutine(res):
                summary = await res
                self.console.print(
                    Panel(
                        str(summary or "Epoch compacted."),
                        title="Epoch Compaction",
                        border_style=self.theme.accent,
                    )
                )
                return
        ctx = getattr(self.agent, "context", None)
        if ctx is not None and hasattr(ctx, "compact"):
            preamble = ""
            if self.memory_store is not None and hasattr(self.memory_store, "build_epoch_preamble"):
                preamble = self.memory_store.build_epoch_preamble(
                    max_chars=self.config.memory.max_preamble_chars
                )
            ctx.compact(summary="Manual compaction requested by user.", new_preamble=preamble)
            epoch = getattr(ctx, "epoch", "?")
            self.console.print(
                f"[{self.theme.accent}]Compacted into Epoch {epoch}.[/{self.theme.accent}]"
            )
            return
        self.console.print(
            f"[{self.theme.warning}]Compaction is not supported by this agent instance.[/{self.theme.warning}]"
        )

    def _cmd_memory(self, query: str) -> None:
        if self.memory_store is None:
            self.console.print(
                f"[{self.theme.warning}]Memory is disabled for this session.[/{self.theme.warning}]"
            )
            return
        items = (
            self.memory_store.search(query, limit=10)
            if query
            else self.memory_store.list_recent(limit=15)
        )
        if not items:
            msg = f"No memories matching {query!r}." if query else "No saved memories yet."
            self.console.print(f"[{self.theme.muted}]{escape(msg)}[/{self.theme.muted}]")
            return

        title = f"Memories matching {query!r}" if query else "Recent Memories"
        table = Table(title=title, show_lines=False, border_style=self.theme.border)
        table.add_column("ID", style=self.theme.accent_dim, no_wrap=True)
        table.add_column("Cat", style=self.theme.accent, no_wrap=True)
        table.add_column("Pin", style=self.theme.warning, no_wrap=True)
        table.add_column("Content", style="white")
        for item in items:
            pin = "*" if getattr(item, "pinned", False) else ""
            table.add_row(
                str(getattr(item, "id", "")),
                str(getattr(item, "category", "")),
                pin,
                str(getattr(item, "content", "")),
            )
        self.console.print(table)

    def _cmd_remember(self, fact: str) -> None:
        if self.memory_store is None:
            self.console.print(
                f"[{self.theme.warning}]Memory is disabled for this session.[/{self.theme.warning}]"
            )
            return
        if not fact:
            self.console.print(
                f"[{self.theme.warning}]Usage:[/{self.theme.warning}] /remember <fact to pin>"
            )
            return
        item = self.memory_store.save(content=fact, category="fact", pinned=True, importance=0.95)
        item_id = getattr(item, "id", "?")
        self.console.print(
            f"[{self.theme.success}]Pinned memory #{item_id}.[/{self.theme.success}] "
            f"[{self.theme.muted}](Takes effect in epoch preamble on next compaction or /clear; "
            f"searchable immediately via memory_search.)[/{self.theme.muted}]"
        )

    async def _cmd_mcp(self) -> None:
        if not self.config.mcp_servers and self.mcp_manager is None:
            self.console.print(
                f"[{self.theme.muted}]No MCP servers configured. Add [[mcp_servers]] to spitha.toml.[/{self.theme.muted}]"
            )
            return
        table = Table(title="Configured MCP Servers (Lazy-Loaded)", border_style=self.theme.border)
        table.add_column("Server", style=f"bold {self.theme.accent}")
        table.add_column("Transport", style=self.theme.accent_dim)
        table.add_column("Target", style="white")
        table.add_column("Status / Loaded Tools", style=self.theme.success)

        loaded_info: dict[str, dict[str, Any]] = {}
        if self.mcp_manager is not None and hasattr(self.mcp_manager, "status"):
            try:
                status = self.mcp_manager.status()
                if isinstance(status, list):
                    for item in status:
                        if isinstance(item, dict) and "name" in item:
                            loaded_info[str(item["name"])] = item
                elif isinstance(status, dict):
                    loaded_info = {str(k): v for k, v in status.items() if isinstance(v, dict)}
            except Exception:
                loaded_info = {}

        if not self.config.mcp_servers and loaded_info:
            for name, info in loaded_info.items():
                connected = bool(info.get("connected", False))
                cached = int(info.get("cached_tools", 0) or 0)
                status_str = f"connected ({cached} tools)" if connected else "lazy (not yet connected)"
                table.add_row(name, str(info.get("transport", "")), "-", status_str)
            self.console.print(table)
            return

        for srv in self.config.mcp_servers:
            target = srv.url if srv.transport == "http" else " ".join(srv.command)
            srv_status = loaded_info.get(srv.name)
            if isinstance(srv_status, dict):
                connected = bool(srv_status.get("connected", False))
                cached_tools = srv_status.get("cached_tools")
                tools = srv_status.get("tools", [])
                if connected:
                    if isinstance(tools, list) and tools:
                        tool_names = ", ".join(str(t) for t in tools[:5]) + (
                            "..." if len(tools) > 5 else ""
                        )
                        status_str = f"connected ({len(tools)} tools: {tool_names})"
                    elif isinstance(cached_tools, int):
                        status_str = f"connected ({cached_tools} cached tools)"
                    else:
                        status_str = "connected"
                else:
                    status_str = "lazy (not yet connected)"
            else:
                status_str = "lazy (use mcp_list to inspect)"
            table.add_row(srv.name, srv.transport, target, status_str)

        self.console.print(table)

    def _format_tool_badge(
        self,
        call: ToolCall | None,
        result: ToolResult,
        duration_ms: float,
        *,
        is_last: bool = False,
    ) -> Text:
        """Build a crisp 1-line tree-style tool execution badge."""
        t = self.theme
        name = result.name or (call.name if call else "tool")
        args_str = _format_tool_args(name, call.arguments) if call else ""
        ok_glyph = "OK" if self._ascii_only else "✓"
        err_glyph = "ERR" if self._ascii_only else "✗"
        branch = ("`- " if is_last else "|- ") if self._ascii_only else ("└─ " if is_last else "├─ ")

        badge = Text()
        badge.append(f"  {branch}", style=t.border)
        if result.is_error:
            badge.append(f"{err_glyph} ", style=f"bold {t.error}")
        else:
            badge.append(f"{ok_glyph} ", style=f"bold {t.success}")
        badge.append(name, style=f"bold {t.accent}")
        if args_str:
            badge.append(f"({args_str})", style=t.muted)
        if result.is_error and name == "run_shell":
            exit_code = _extract_exit_code(result.content)
            if exit_code is not None:
                badge.append(f"  exit={exit_code}", style=f"bold {t.error}")
        badge.append(f"  {duration_ms:.0f}ms", style=t.muted)
        if result.spilled_id:
            badge.append(
                f"  spilled={result.spilled_id} ({result.original_chars:,} chars)",
                style=f"bold {t.warning}",
            )
        if result.is_error:
            raw_lines = result.content.strip().splitlines()
            if name == "run_shell" and raw_lines and _EXIT_CODE_RE.search(raw_lines[0]):
                raw_lines = raw_lines[1:]
            preview = " ".join(" ".join(raw_lines).split())
            if preview and preview != "(no output)":
                if len(preview) > 100:
                    preview = preview[:97] + "..."
                badge.append(f" — {preview}", style=t.error)
        return badge

    def _render_tool_end(
        self,
        call: ToolCall | None,
        result: ToolResult,
        duration_ms: float,
        *,
        is_last: bool = False,
    ) -> None:
        self.console.print(self._format_tool_badge(call, result, duration_ms, is_last=is_last))

    async def run_turn(self, user_text: str) -> TurnTimings | None:
        """Stream a single user turn with spark spinners, tree tool badges & live Markdown."""
        splitter = _ThinkTagSplitter()
        use_live = bool(self.console.is_terminal)
        t = self.theme

        reasoning_parts: list[str] = []
        reasoning_chars = 0
        think_start_t: float | None = None
        think_badge_printed = False
        in_live_reasoning_stream = False
        printed_plain_text = False
        assistant_header_printed = False
        interrupted = False
        step_limit_reached = False
        step_limit_max = 0

        answer_all_parts: list[str] = []
        md_parts: list[str] = []
        md_chunk_count = 0
        md_char_count = 0
        md_started_at = 0.0

        ignite_live: Live | None = None
        md_live: Live | None = None
        think_live: Live | None = None
        tool_live: Live | None = None

        tool_starts: dict[str, tuple[ToolCall, float]] = {}
        last_timings: TurnTimings | None = None

        if use_live:
            ignite_spinner = _SparkSpinner(
                "Igniting",
                t,
                prefix="  ",
                ascii_only=self._ascii_only,
            )
            ignite_live = Live(
                ignite_spinner,
                console=self.console,
                refresh_per_second=12,
                transient=True,
            )
            ignite_live.start()

        def _stop_ignite_live() -> None:
            nonlocal ignite_live
            if ignite_live is not None:
                ignite_live.stop()
                ignite_live = None

        def _stop_think_live(*, print_summary: bool) -> None:
            nonlocal think_live, think_badge_printed, think_start_t, in_live_reasoning_stream
            if think_live is not None:
                think_live.stop()
                think_live = None
            if in_live_reasoning_stream:
                self.console.print()
                in_live_reasoning_stream = False
            if (
                print_summary
                and not self.show_thinking
                and think_start_t is not None
                and not think_badge_printed
            ):
                elapsed = max(0.0, time.perf_counter() - think_start_t)
                icon = "*" if self._ascii_only else "💭"
                dash = "--" if self._ascii_only else "—"
                self.console.print(
                    Text(
                        f"  {icon} Thought for {elapsed:.1f}s {dash} /think last to inspect",
                        style=f"italic {t.muted}",
                    )
                )
                think_badge_printed = True

        def _stop_md_live() -> None:
            nonlocal md_live, md_parts, md_chunk_count, md_char_count, printed_plain_text
            if md_live is not None:
                if md_parts:
                    # Finalize with clean Markdown only (streaming footer vanishes cleanly)
                    md_live.update(Markdown("".join(md_parts), code_theme=t.code_theme))
                md_live.stop()
                md_live = None
                md_parts = []
                md_chunk_count = 0
                md_char_count = 0
            elif printed_plain_text:
                self.console.print()
                printed_plain_text = False

        def _stop_tool_live() -> None:
            nonlocal tool_live
            if tool_live is not None:
                tool_live.stop()
                tool_live = None

        def _emit(is_reasoning: bool, text: str) -> None:
            nonlocal think_start_t, think_live, in_live_reasoning_stream, reasoning_chars
            nonlocal md_live, printed_plain_text, assistant_header_printed
            nonlocal md_chunk_count, md_char_count, md_started_at
            if not text:
                return

            _stop_ignite_live()

            if is_reasoning:
                reasoning_parts.append(text)
                reasoning_chars += len(text)
                if think_start_t is None:
                    think_start_t = time.perf_counter()
                if not self.show_thinking:
                    if use_live and think_live is None:
                        think_spinner = _SparkSpinner(
                            "Thinking",
                            t,
                            prefix="  ",
                            started_at=think_start_t,
                            count_fn=lambda: reasoning_chars,
                            count_unit="chars",
                            ascii_only=self._ascii_only,
                        )
                        think_live = Live(
                            think_spinner,
                            console=self.console,
                            refresh_per_second=12,
                            transient=True,
                        )
                        think_live.start()
                    return

                # Live reasoning stream mode (/think on)
                if not in_live_reasoning_stream:
                    _stop_md_live()
                    self.console.print(
                        Text("thinking: ", style=f"italic {t.muted}"),
                        end="",
                    )
                    in_live_reasoning_stream = True
                self.console.print(Text(text, style="dim italic"), end="", soft_wrap=True)
                return

            # Normal assistant answer tokens
            _stop_think_live(print_summary=True)
            _stop_tool_live()
            answer_all_parts.append(text)

            if not assistant_header_printed:
                self.render_assistant_header()
                assistant_header_printed = True

            if use_live:
                if md_live is None:
                    md_started_at = time.perf_counter()
                md_parts.append(text)
                md_chunk_count += 1
                md_char_count += len(text)
                footer = _StreamingFooter(
                    t,
                    started_at=md_started_at,
                    chunk_count_fn=lambda: md_chunk_count,
                    char_count_fn=lambda: md_char_count,
                    ascii_only=self._ascii_only,
                )
                rendered = Group(
                    Markdown("".join(md_parts), code_theme=t.code_theme),
                    footer,
                )
                if md_live is None:
                    md_live = Live(
                        rendered,
                        console=self.console,
                        refresh_per_second=12,
                        vertical_overflow="visible",
                        transient=False,
                    )
                    md_live.start()
                else:
                    md_live.update(rendered)
            else:
                self.console.print(text, end="", markup=False, highlight=False, soft_wrap=True)
                printed_plain_text = True

        try:
            stream = self.agent.run_turn(user_text)
            async for event in stream:
                if not isinstance(event, StreamEvent):
                    continue

                if event.kind == "reasoning":
                    _emit(True, event.text)
                elif event.kind == "token":
                    for is_r, seg in splitter.feed(event.text):
                        _emit(is_r, seg)
                elif event.kind == "tool_start":
                    _stop_ignite_live()
                    for is_r, seg in splitter.flush():
                        _emit(is_r, seg)
                    _stop_think_live(print_summary=True)
                    _stop_md_live()
                    _stop_tool_live()
                    if event.tool_call is not None:
                        tool_starts[event.tool_call.id] = (event.tool_call, time.perf_counter())
                        if use_live:
                            args_str = _format_tool_args(
                                event.tool_call.name, event.tool_call.arguments
                            )
                            call_desc = (
                                f"{event.tool_call.name}({args_str})"
                                if args_str
                                else event.tool_call.name
                            )
                            branch_prefix = "  |- " if self._ascii_only else "  ├─ "
                            spin = _SparkSpinner(
                                call_desc,
                                t,
                                prefix=branch_prefix,
                                show_elapsed=True,
                                ascii_only=self._ascii_only,
                            )
                            tool_live = Live(
                                spin,
                                console=self.console,
                                refresh_per_second=12,
                                transient=True,
                            )
                            tool_live.start()
                elif event.kind == "tool_end":
                    _stop_ignite_live()
                    _stop_tool_live()
                    if event.tool_result is not None:
                        self.stats.record_tool_result(event.tool_result)
                        start_info = tool_starts.pop(event.tool_result.tool_call_id, None)
                        call = start_info[0] if start_info else event.tool_call
                        dur_ms = (
                            (time.perf_counter() - start_info[1]) * 1000.0 if start_info else 0.0
                        )
                        self._render_tool_end(call, event.tool_result, dur_ms)
                elif event.kind == "compaction":
                    _stop_ignite_live()
                    _stop_think_live(print_summary=True)
                    _stop_md_live()
                    _stop_tool_live()
                    msg = event.text or "Epoch compacted to preserve KV cache speed."
                    self.console.print(
                        Panel(msg, title="Epoch Compaction", border_style=t.accent, padding=(0, 1))
                    )
                elif event.kind == "timings":
                    if event.timings is not None:
                        last_timings = event.timings
                        self._last_timings = event.timings
                        self.stats.record_timings(event.timings)
                elif event.kind == "error":
                    _stop_ignite_live()
                    _stop_think_live(print_summary=False)
                    _stop_md_live()
                    _stop_tool_live()
                    self.console.print(
                        f"[bold {t.error}]Error:[/bold {t.error}] {escape(event.text)}"
                    )
                elif event.kind == "done":
                    for is_r, seg in splitter.flush():
                        _emit(is_r, seg)
                    if event.text and not answer_all_parts:
                        answer_all_parts.append(event.text)
                    if event.metadata.get("step_limit_reached"):
                        step_limit_reached = True
                        step_limit_max = int(
                            event.metadata.get("max_steps", getattr(self.config, "max_steps", 30))
                            or 30
                        )

            for is_r, seg in splitter.flush():
                _emit(is_r, seg)
        except (KeyboardInterrupt, asyncio.CancelledError):
            interrupted = True
        finally:
            _stop_ignite_live()
            _stop_tool_live()
            _stop_think_live(print_summary=not interrupted)
            _stop_md_live()
            if reasoning_parts:
                self.last_thinking = "".join(reasoning_parts)
            if answer_all_parts:
                self._last_response = "".join(answer_all_parts)

        if interrupted:
            self.console.print(f"[{t.warning}]\\[interrupted][/{t.warning}]\n")
            return last_timings

        if step_limit_reached:
            info_icon = "i" if self._ascii_only else "ℹ"
            dash = "--" if self._ascii_only else "—"
            self.console.print(
                Text(
                    f"  {info_icon} Reached step limit ({step_limit_max}) {dash} "
                    "type 'continue' to keep going.",
                    style=f"italic {t.muted}",
                )
            )

        if last_timings is not None:
            self.console.print(
                format_telemetry_bar(last_timings, ascii_only=self._ascii_only, theme=self.theme)
            )
            self.console.print()

        return last_timings

    async def run(self) -> None:
        """Run the interactive chat loop until EOF or /quit."""
        self._prompt_session = self._init_prompt_session()
        if self.server_info is None:
            await self._probe_startup_server()
        self.render_banner(server_info=self.server_info)

        while True:
            user_input = await self._read_user_input()
            if user_input is None:
                break
            text = user_input.strip()
            if not text:
                continue

            if text.startswith("/"):
                should_exit = await self.handle_slash_command(text)
                if should_exit:
                    break
                continue

            self.render_user_message(text)
            try:
                await self.run_turn(text)
            except (KeyboardInterrupt, asyncio.CancelledError):
                self.console.print(f"\n[{self.theme.warning}]\\[interrupted][/{self.theme.warning}]\n")
            except Exception as exc:
                self.console.print(
                    f"\n[bold {self.theme.error}]Error:[/bold {self.theme.error}] {escape(str(exc))}"
                )


__all__ = [
    "SPARK_FRAMES",
    "SPARK_FRAMES_ASCII",
    "SessionStats",
    "SpithaSlashCompleter",
    "SpithaTUI",
    "copy_to_clipboard",
    "format_context_bar",
    "format_telemetry_bar",
]
