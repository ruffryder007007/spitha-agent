"""CLI, banner, onboarding wizard, themes, and interactive TUI for Spitha."""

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
from spitha.cli.themes import SpithaTheme, list_themes, resolve_theme
from spitha.cli.tui import (
    SPARK_FRAMES,
    SPARK_FRAMES_ASCII,
    SessionStats,
    SpithaSlashCompleter,
    SpithaTUI,
    copy_to_clipboard,
    format_context_bar,
    format_telemetry_bar,
)

__all__ = [
    "DetectedServer",
    "SPARK_FRAMES",
    "SPARK_FRAMES_ASCII",
    "SPITHA_LOGO_LINES",
    "SessionStats",
    "SpithaSlashCompleter",
    "SpithaTUI",
    "SpithaTheme",
    "copy_to_clipboard",
    "format_context_bar",
    "format_telemetry_bar",
    "list_themes",
    "probe_local_servers",
    "render_connection_card",
    "render_welcome_banner",
    "render_wordmark",
    "resolve_theme",
    "run_init_wizard",
]
