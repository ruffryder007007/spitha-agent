"""Theme definitions and Omarchy auto-detection for Spitha TUI."""

from __future__ import annotations

import re
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_HEX_COLOR_RE = re.compile(r"^#?[0-9a-fA-F]{6}$")


@dataclass(slots=True, frozen=True)
class SpithaTheme:
    """Color palette and styling tokens for Spitha TUI and prompt_toolkit."""

    name: str
    accent: str
    accent_dim: str
    success: str
    warning: str
    error: str
    muted: str
    border: str
    prompt: str
    code_theme: str
    toolbar_bg: str
    toolbar_fg: str
    toolbar_accent: str


BUILTIN_THEMES: dict[str, SpithaTheme] = {
    "tokyo-night": SpithaTheme(
        name="tokyo-night",
        accent="#7aa2f7",
        accent_dim="#7dcfff",
        success="#9ece6a",
        warning="#e0af68",
        error="#f7768e",
        muted="#565f89",
        border="#3b4261",
        prompt="#7aa2f7",
        code_theme="monokai",
        toolbar_bg="#1a1b26",
        toolbar_fg="#c0caf5",
        toolbar_accent="#7aa2f7",
    ),
    "catppuccin": SpithaTheme(
        name="catppuccin",
        accent="#cba6f7",
        accent_dim="#89dceb",
        success="#a6e3a1",
        warning="#f9e2af",
        error="#f38ba8",
        muted="#6c7086",
        border="#45475a",
        prompt="#cba6f7",
        code_theme="monokai",
        toolbar_bg="#1e1e2e",
        toolbar_fg="#cdd6f4",
        toolbar_accent="#89b4fa",
    ),
    "minimal": SpithaTheme(
        name="minimal",
        accent="#ffffff",
        accent_dim="#888888",
        success="#4ade80",
        warning="#facc15",
        error="#f87171",
        muted="#666666",
        border="#444444",
        prompt="#ffffff",
        code_theme="default",
        toolbar_bg="#111111",
        toolbar_fg="#cccccc",
        toolbar_accent="#ffffff",
    ),
    "amber": SpithaTheme(
        name="amber",
        accent="#ffb000",
        accent_dim="#ffd166",
        success="#a7c957",
        warning="#f4a261",
        error="#e76f51",
        muted="#8c6d46",
        border="#5c462b",
        prompt="#ffb000",
        code_theme="monokai",
        toolbar_bg="#1c150c",
        toolbar_fg="#f5deb3",
        toolbar_accent="#ffb000",
    ),
}

DEFAULT_THEME_NAME = "tokyo-night"


def default_omarchy_colors_path() -> Path:
    """Return the standard Omarchy current-theme colors.toml path."""
    return Path.home() / ".config" / "omarchy" / "current" / "theme" / "colors.toml"


def _normalize_hex(raw: Any) -> str | None:
    if not isinstance(raw, str):
        return None
    val = raw.strip()
    if not _HEX_COLOR_RE.match(val):
        return None
    return val if val.startswith("#") else f"#{val}"


def _is_light_hex(hex_color: str) -> bool:
    """Estimate perceptual luminance of a #RRGGBB color to select dark/light code theme."""
    h = hex_color.lstrip("#")
    if len(h) != 6:
        return False
    r = int(h[0:2], 16)
    g = int(h[2:4], 16)
    b = int(h[4:6], 16)
    luminance = (0.299 * r + 0.587 * g + 0.114 * b) / 255.0
    return luminance > 0.62


def _load_omarchy_theme(omarchy_path: Path | None = None) -> SpithaTheme | None:
    """Parse Omarchy's colors.toml into a live SpithaTheme, or return None if unavailable."""
    if omarchy_path is None:
        if sys.platform == "win32":
            return None
        target = default_omarchy_colors_path()
    else:
        target = Path(omarchy_path).expanduser()

    if not target.is_file():
        return None

    try:
        with target.open("rb") as fh:
            raw = tomllib.load(fh)
    except (OSError, tomllib.TOMLDecodeError):
        return None

    if not isinstance(raw, dict):
        return None

    # Support flat Omarchy colors.toml and optional [colors] table nesting.
    source: dict[str, Any] = dict(raw)
    if isinstance(raw.get("colors"), dict):
        for k, v in raw["colors"].items():
            source.setdefault(k, v)

    fallback = BUILTIN_THEMES[DEFAULT_THEME_NAME]
    accent = _normalize_hex(source.get("accent")) or _normalize_hex(source.get("color4"))
    background = _normalize_hex(source.get("background"))
    foreground = _normalize_hex(source.get("foreground"))
    error = _normalize_hex(source.get("color1"))
    success = _normalize_hex(source.get("color2"))
    warning = _normalize_hex(source.get("color3"))
    accent_dim = (
        _normalize_hex(source.get("color6"))
        or _normalize_hex(source.get("color4"))
        or accent
    )
    muted = _normalize_hex(source.get("color8"))

    # Require at least one recognized Omarchy color before treating file as valid.
    if not any((accent, background, foreground, error, success, warning, accent_dim, muted)):
        return None

    bg = background or fallback.toolbar_bg
    code_theme = "friendly" if _is_light_hex(bg) else "monokai"

    return SpithaTheme(
        name="omarchy",
        accent=accent or fallback.accent,
        accent_dim=accent_dim or fallback.accent_dim,
        success=success or fallback.success,
        warning=warning or fallback.warning,
        error=error or fallback.error,
        muted=muted or fallback.muted,
        border=muted or fallback.border,
        prompt=accent or fallback.prompt,
        code_theme=code_theme,
        toolbar_bg=bg,
        toolbar_fg=foreground or fallback.toolbar_fg,
        toolbar_accent=accent or fallback.toolbar_accent,
    )


def list_themes() -> list[str]:
    """Return all supported theme names (including auto & omarchy)."""
    return ["auto", "omarchy", *BUILTIN_THEMES.keys()]


def resolve_theme(name: str = "auto", omarchy_path: Path | None = None) -> SpithaTheme:
    """Resolve a theme name ('auto', 'omarchy', or a built-in preset) to a SpithaTheme.

    - 'auto' and 'omarchy' inspect `~/.config/omarchy/current/theme/colors.toml` (or
      `omarchy_path`) and fall back cleanly to 'tokyo-night' on Windows or if absent.
    - Unknown explicit theme names raise ValueError.
    """
    key = (name or "auto").strip().lower()
    if key in ("auto", "omarchy"):
        detected = _load_omarchy_theme(omarchy_path=omarchy_path)
        if detected is not None:
            return detected
        return BUILTIN_THEMES[DEFAULT_THEME_NAME]

    if key in BUILTIN_THEMES:
        return BUILTIN_THEMES[key]

    available = ", ".join(list_themes())
    raise ValueError(f"Unknown theme {name!r}. Available themes: {available}")


__all__ = [
    "BUILTIN_THEMES",
    "DEFAULT_THEME_NAME",
    "SpithaTheme",
    "default_omarchy_colors_path",
    "list_themes",
    "resolve_theme",
]
