"""Bold geometric SPITHA wordmark with live theme RGB gradient and connection card."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from rich.console import Group, RenderableType
from rich.panel import Panel
from rich.text import Text

from spitha.cli.themes import SpithaTheme
from spitha.config import SpithaConfig

# 6-line geometric Unicode box-drawing block-art wordmark (44 columns wide)
SPITHA_LOGO_LINES: tuple[str, ...] = (
    "███████╗██████╗ ██╗████████╗██╗  ██╗ █████╗ ",
    "██╔════╝██╔══██╗██║╚══██╔══╝██║  ██║██╔══██╗",
    "███████╗██████╔╝██║   ██║   ███████║███████║",
    "╚════██║██╔═══╝ ██║   ██║   ██╔══██║██╔══██║",
    "███████║██║     ██║   ██║   ██║  ██║██║  ██║",
    "╚══════╝╚═╝     ╚═╝   ╚═╝   ╚═╝  ╚═╝╚═╝  ╚═╝",
)

_BOX_EDGE_CHARS = frozenset("╔╗╚╝═║")

# Approximate RGB tuples for named ANSI/Rich colors when a theme doesn't use #RRGGBB.
_NAMED_COLOR_RGB: dict[str, tuple[int, int, int]] = {
    "black": (30, 30, 36),
    "red": (239, 83, 80),
    "green": (102, 187, 106),
    "yellow": (255, 202, 40),
    "blue": (66, 165, 245),
    "magenta": (186, 104, 200),
    "cyan": (77, 208, 225),
    "white": (236, 239, 244),
    "bright_black": (120, 128, 145),
    "bright_red": (255, 118, 142),
    "bright_green": (158, 206, 106),
    "bright_yellow": (255, 213, 79),
    "bright_blue": (122, 162, 247),
    "bright_magenta": (203, 166, 247),
    "bright_cyan": (125, 207, 255),
    "bright_white": (255, 255, 255),
}


def _parse_rgb(color: str) -> tuple[int, int, int] | None:
    """Parse a #RRGGBB hex string or known Rich color name to an (R, G, B) tuple."""
    cleaned = color.strip().lower()
    if cleaned.startswith("#") and len(cleaned) == 7:
        try:
            return (
                int(cleaned[1:3], 16),
                int(cleaned[3:5], 16),
                int(cleaned[5:7], 16),
            )
        except ValueError:
            return None
    return _NAMED_COLOR_RGB.get(cleaned)


def _lerp_rgb(
    c1: tuple[int, int, int],
    c2: tuple[int, int, int],
    t: float,
) -> tuple[int, int, int]:
    ratio = max(0.0, min(1.0, t))
    return (
        int(round(c1[0] + (c2[0] - c1[0]) * ratio)),
        int(round(c1[1] + (c2[1] - c1[1]) * ratio)),
        int(round(c1[2] + (c2[2] - c1[2]) * ratio)),
    )


def _scale_rgb(rgb: tuple[int, int, int], factor: float) -> tuple[int, int, int]:
    return (
        max(0, min(255, int(round(rgb[0] * factor)))),
        max(0, min(255, int(round(rgb[1] * factor)))),
        max(0, min(255, int(round(rgb[2] * factor)))),
    )


def _rgb_hex(rgb: tuple[int, int, int]) -> str:
    return f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"


def _gradient_stops(theme: SpithaTheme) -> tuple[tuple[int, int, int], ...] | None:
    """Extract 3 RGB stops (accent -> accent_dim -> warning) from a SpithaTheme."""
    c1 = _parse_rgb(theme.accent)
    c2 = _parse_rgb(theme.accent_dim)
    c3 = _parse_rgb(theme.warning)
    if c1 is None or c2 is None or c3 is None:
        return None
    return (c1, c2, c3)


def _sample_gradient(
    stops: tuple[tuple[int, int, int], ...],
    pos: float,
) -> tuple[int, int, int]:
    t = max(0.0, min(1.0, pos))
    if len(stops) == 1:
        return stops[0]
    scaled = t * (len(stops) - 1)
    idx = min(len(stops) - 2, int(scaled))
    local_t = scaled - idx
    return _lerp_rgb(stops[idx], stops[idx + 1], local_t)


def _shorten_home(path: Path | str) -> str:
    """Shorten a filesystem path by replacing the user's home directory prefix with `~`."""
    raw = str(path)
    try:
        resolved = Path(path).expanduser()
        home = Path.home()
        rel = resolved.relative_to(home)
        return "~" if str(rel) == "." else f"~/{rel.as_posix()}"
    except Exception:
        return raw


def _format_ctx(n_ctx: int) -> str:
    return f"{n_ctx:,}" if n_ctx > 0 else "unknown"


def render_wordmark(
    theme: SpithaTheme,
    *,
    width: int = 80,
    ascii_only: bool = False,
) -> Text:
    """Render the SPITHA wordmark with a horizontal RGB gradient (responsive to terminal width)."""
    stops = _gradient_stops(theme)
    out = Text()

    # Compact header for narrow terminals (<60 cols) or ASCII-only consoles
    if width < 60 or ascii_only:
        spark = "*" if ascii_only else "⚡"
        letters = "S P I T H A"
        out.append(f"{spark} ", style=f"bold {theme.warning}")
        if stops is not None:
            denom = max(1, len(letters) - 1)
            for idx, ch in enumerate(letters):
                if ch == " ":
                    out.append(ch)
                else:
                    rgb = _sample_gradient(stops, idx / denom)
                    out.append(ch, style=f"bold {_rgb_hex(rgb)}")
        else:
            out.append(letters, style=f"bold {theme.accent}")

        if ascii_only:
            out.append("\n* Spitha - local spark agent", style=theme.muted)
        else:
            out.append("  ·  ", style=theme.muted)
            out.append("Σπίθα", style=f"italic {theme.accent_dim}")
            out.append("\nlocal spark agent", style=theme.muted)
        return out

    # Full 6-line geometric Unicode block-art wordmark
    max_cols = max(len(line) for line in SPITHA_LOGO_LINES)
    denom = max(1, max_cols - 1)

    for line_idx, line in enumerate(SPITHA_LOGO_LINES):
        if line_idx > 0:
            out.append("\n")
        for col_idx, ch in enumerate(line):
            if ch == " ":
                out.append(ch)
                continue
            if stops is not None:
                rgb = _sample_gradient(stops, col_idx / denom)
                if ch in _BOX_EDGE_CHARS:
                    out.append(ch, style=_rgb_hex(_scale_rgb(rgb, 0.72)))
                else:
                    out.append(ch, style=f"bold {_rgb_hex(rgb)}")
            else:
                style = theme.accent_dim if ch in _BOX_EDGE_CHARS else f"bold {theme.accent}"
                out.append(ch, style=style)

    out.append("\n")
    out.append("⚡ ", style=f"bold {theme.warning}")
    out.append("Σπίθα", style=f"bold {theme.accent}")
    out.append("  ·  ", style=theme.muted)
    out.append("local spark agent", style=theme.muted)
    return out


def render_connection_card(
    config: SpithaConfig,
    theme: SpithaTheme,
    server_info: Any | None = None,
    *,
    ascii_only: bool = False,
    memory_enabled: bool | None = None,
    mcp_count: int | None = None,
) -> Panel:
    """Render the live Gaming PC connection & runtime summary card."""
    dot = " | " if ascii_only else " · "
    mem_on = config.memory.enabled if memory_enabled is None else memory_enabled
    mcps = len(config.mcp_servers) if mcp_count is None else mcp_count

    # Determine status badge
    status_text = Text()
    if server_info is None:
        glyph = "o" if ascii_only else "○"
        status_text.append(f"{glyph} Standby", style=theme.muted)
    elif getattr(server_info, "healthy", False):
        glyph = "*" if ascii_only else "●"
        latency = float(getattr(server_info, "latency_ms", 0.0) or 0.0)
        lat_str = f" ({latency:.0f}ms)" if latency > 0 else ""
        status_text.append(f"{glyph} Connected{lat_str}", style=f"bold {theme.success}")
    else:
        raw_status = str(getattr(server_info, "health_status", "offline") or "offline")
        lower_status = raw_status.lower()
        if "loading" in lower_status or "503" in lower_status or "start" in lower_status:
            glyph = "~" if ascii_only else "◐"
            status_text.append(f"{glyph} Starting / Sleeping", style=f"bold {theme.warning}")
        else:
            glyph = "x" if ascii_only else "○"
            status_text.append(f"{glyph} Unreachable", style=f"bold {theme.error}")

    detected_model = ""
    build_info = ""
    n_ctx = config.context.n_ctx
    total_slots = 0
    if server_info is not None:
        detected_model = str(getattr(server_info, "model_alias", "") or "")
        build_info = str(getattr(server_info, "build_info", "") or "")
        srv_ctx = int(getattr(server_info, "n_ctx", 0) or 0)
        if srv_ctx > 0:
            n_ctx = srv_ctx
        total_slots = int(getattr(server_info, "total_slots", 0) or 0)

    display_model = detected_model or config.server.model
    theme_label = (
        f"{theme.name} (auto)"
        if getattr(config, "theme", "auto") == "auto" and theme.name == "omarchy"
        else theme.name
    )

    body = Text()
    # Line 1: Server status + URL + optional build
    body.append_text(status_text)
    body.append(dot, style=theme.muted)
    body.append(config.server.base_url, style="white")
    if build_info:
        body.append(dot, style=theme.muted)
        body.append(f"llama-server {build_info}", style=theme.muted)

    # Line 2: Model + n_ctx + slots
    body.append("\n")
    body.append("model ", style=theme.muted)
    body.append(display_model, style=f"bold {theme.accent}")
    body.append(dot, style=theme.muted)
    body.append("ctx ", style=theme.muted)
    body.append(_format_ctx(n_ctx), style=theme.accent_dim)
    if total_slots == 1:
        body.append(dot, style=theme.muted)
        body.append(f"1 slot{dot}optimal", style=theme.success)
    elif total_slots > 1:
        body.append(dot, style=theme.muted)
        body.append(f"{total_slots} slots (recommend -np 1)", style=theme.warning)

    # Line 3: Workspace + theme + memory + MCP
    body.append("\n")
    body.append("workspace ", style=theme.muted)
    body.append(_shorten_home(config.workspace), style="white")
    body.append(dot, style=theme.muted)
    body.append("theme ", style=theme.muted)
    body.append(theme_label, style=theme.accent_dim)
    body.append(dot, style=theme.muted)
    body.append("mem ", style=theme.muted)
    body.append("on" if mem_on else "off", style=theme.success if mem_on else theme.muted)
    if mcps:
        body.append(dot, style=theme.muted)
        body.append(f"mcp {mcps} (lazy)", style=theme.warning)

    # Optional Line 3b: Customized agent identity
    agent_cfg = getattr(config, "agent", None)
    if agent_cfg is not None:
        a_name = (getattr(agent_cfg, "name", "") or "Spitha").strip()
        u_name = (getattr(agent_cfg, "user_name", "") or "").strip()
        a_role = (getattr(agent_cfg, "role", "") or "").strip()
        if a_name != "Spitha" or u_name or a_role:
            id_parts: list[tuple[str, str]] = []
            if a_name != "Spitha" or u_name:
                id_parts.append(("agent: ", a_name))
            if u_name:
                id_parts.append(("user: ", u_name))
            if a_role:
                short_role = a_role if len(a_role) <= 44 else a_role[:41] + "..."
                id_parts.append(("role: ", short_role))
            body.append("\n")
            for idx, (lbl, val) in enumerate(id_parts):
                if idx > 0:
                    body.append(dot, style=theme.muted)
                body.append(lbl, style=theme.muted)
                body.append(val, style=f"bold {theme.accent}" if lbl == "agent: " else "white")

    # Line 4: Subtle key/command hints
    body.append("\n")
    hints = (
        "Enter send | Ctrl+J/Alt+Enter newline | /help | /doctor | /theme | /copy"
        if ascii_only
        else "Enter send · Ctrl+J/Alt+Enter newline · /help · /doctor · /theme · /copy"
    )
    body.append(hints, style=theme.muted)

    return Panel(
        body,
        border_style=theme.border,
        padding=(0, 1),
    )


def render_welcome_banner(
    config: SpithaConfig,
    theme: SpithaTheme,
    server_info: Any | None = None,
    *,
    width: int = 80,
    ascii_only: bool = False,
    memory_enabled: bool | None = None,
    mcp_count: int | None = None,
) -> RenderableType:
    """Render the complete welcome experience: gradient SPITHA wordmark + live connection card."""
    wordmark = render_wordmark(theme, width=width, ascii_only=ascii_only)
    card = render_connection_card(
        config,
        theme,
        server_info=server_info,
        ascii_only=ascii_only,
        memory_enabled=memory_enabled,
        mcp_count=mcp_count,
    )
    return Group(wordmark, Text(""), card)


__all__ = [
    "SPITHA_LOGO_LINES",
    "render_connection_card",
    "render_welcome_banner",
    "render_wordmark",
]
