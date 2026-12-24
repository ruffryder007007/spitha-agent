"""Compact, workspace-aware, cross-platform filesystem tools."""

from __future__ import annotations

import asyncio
import os
import re
import shutil
from pathlib import Path

IGNORED_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        ".venv",
        "venv",
        "node_modules",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".tox",
        "dist",
        "build",
    }
)

_MAX_PYTHON_SEARCH_FILE_BYTES = 2 * 1024 * 1024
_MAX_LIST_ENTRIES = 200


def _resolve_path(workspace: Path, path: str) -> Path:
    base = workspace.resolve()
    candidate = Path(path).expanduser()
    if candidate.is_absolute():
        return candidate
    return (base / candidate).resolve()


def _display_path(workspace: Path, target: Path) -> str:
    base = workspace.resolve()
    try:
        rel = target.resolve().relative_to(base)
        return rel.as_posix() or "."
    except ValueError:
        return target.as_posix()


def _looks_binary(sample: bytes) -> bool:
    return b"\x00" in sample


def read_file(
    workspace: Path,
    path: str,
    start_line: int = 1,
    end_line: int = 200,
) -> str:
    """Read a 1-indexed inclusive line range from a UTF-8 text file."""
    target = _resolve_path(workspace, path)
    if not target.exists():
        raise FileNotFoundError(f"File not found: {path}")
    if target.is_dir():
        raise IsADirectoryError(f"Path is a directory: {path}")

    with target.open("rb") as fh:
        head_bytes = fh.read(4096)
    if _looks_binary(head_bytes):
        size = target.stat().st_size
        return f"[{_display_path(workspace, target)}: binary file ({size} bytes)]"

    text = target.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    total = len(lines)
    disp = _display_path(workspace, target)
    if total == 0:
        return f"[{disp}: empty file]"

    start = max(1, int(start_line))
    if start > total:
        return f"[{disp}: start_line {start} exceeds total {total} lines]"
    end = min(total, max(start, int(end_line)))

    numbered = "\n".join(f"{i}: {lines[i - 1]}" for i in range(start, end + 1))
    return f"[{disp}: lines {start}-{end} of {total}]\n{numbered}"


def write_file(workspace: Path, path: str, content: str) -> str:
    """Create or overwrite a UTF-8 file, creating parent directories as needed."""
    target = _resolve_path(workspace, path)
    if target.exists() and target.is_dir():
        raise IsADirectoryError(f"Path is a directory: {path}")

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    lines = len(content.splitlines()) if content else 0
    return f"Wrote {len(content)} chars ({lines} lines) to {_display_path(workspace, target)}"


def edit_file(
    workspace: Path,
    path: str,
    old_text: str,
    new_text: str,
) -> str:
    """Replace an exact unique substring in a UTF-8 file.

    Raises ``ValueError`` if ``old_text`` matches 0 times or more than 1 time so
    ambiguous edits never corrupt files silently.
    """
    if not old_text:
        raise ValueError("old_text must not be empty")

    target = _resolve_path(workspace, path)
    if not target.exists():
        raise FileNotFoundError(f"File not found: {path}")
    if target.is_dir():
        raise IsADirectoryError(f"Path is a directory: {path}")

    content = target.read_text(encoding="utf-8", errors="replace")
    count = content.count(old_text)
    disp = _display_path(workspace, target)
    if count == 0:
        raise ValueError(f"old_text not found in {disp}")
    if count > 1:
        raise ValueError(
            f"old_text matched {count} times in {disp}; include more surrounding context for a unique match"
        )

    idx = content.index(old_text)
    line_no = content.count("\n", 0, idx) + 1
    updated = content.replace(old_text, new_text, 1)
    target.write_text(updated, encoding="utf-8")

    old_lines = len(old_text.splitlines())
    new_lines = len(new_text.splitlines())
    return f"Edited {disp} at line {line_no} ({old_lines} -> {new_lines} lines)"


def list_dir(workspace: Path, path: str = ".", depth: int = 2) -> str:
    """List files and directories up to ``depth``, skipping build/VCS noise."""
    root = _resolve_path(workspace, path)
    if not root.exists():
        raise FileNotFoundError(f"Directory not found: {path}")
    if not root.is_dir():
        raise NotADirectoryError(f"Path is not a directory: {path}")

    max_depth = max(1, min(int(depth), 6))
    entries: list[str] = []
    truncated = 0

    def _walk(current: Path, current_depth: int, prefix: str) -> None:
        nonlocal truncated
        try:
            children = list(os.scandir(current))
        except OSError:
            return

        dirs = sorted(
            (e for e in children if e.is_dir(follow_symlinks=False) and e.name not in IGNORED_DIRS),
            key=lambda e: e.name.lower(),
        )
        files = sorted(
            (e for e in children if not e.is_dir(follow_symlinks=False)),
            key=lambda e: e.name.lower(),
        )

        for entry in dirs:
            if len(entries) >= _MAX_LIST_ENTRIES:
                truncated += 1
                continue
            entries.append(f"{prefix}{entry.name}/")
            if current_depth < max_depth:
                _walk(Path(entry.path), current_depth + 1, prefix + "  ")

        for entry in files:
            if len(entries) >= _MAX_LIST_ENTRIES:
                truncated += 1
                continue
            entries.append(f"{prefix}{entry.name}")

    _walk(root, 1, "")
    disp = _display_path(workspace, root)
    if not entries:
        return f"[{disp}: empty directory]"

    output = f"[{disp}]\n" + "\n".join(entries)
    if truncated > 0:
        output += f"\n... (+{truncated} more entries omitted)"
    return output


def _search_python(
    workspace: Path,
    pattern: str,
    target: Path,
    max_results: int,
) -> str:
    """Pure-Python regex search fallback (cross-platform, zero external tools)."""
    try:
        regex = re.compile(pattern)
    except re.error as exc:
        raise ValueError(f"Invalid regex pattern {pattern!r}: {exc}") from exc

    matches: list[str] = []
    more_available = False

    def _scan_file(file_path: Path) -> None:
        nonlocal more_available
        try:
            if file_path.stat().st_size > _MAX_PYTHON_SEARCH_FILE_BYTES:
                return
            with file_path.open("rb") as fh:
                sample = fh.read(2048)
                if _looks_binary(sample):
                    return
            text = file_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return

        disp = _display_path(workspace, file_path)
        for line_no, line in enumerate(text.splitlines(), start=1):
            if regex.search(line):
                if len(matches) >= max_results:
                    more_available = True
                    return
                snippet = line.strip()
                if len(snippet) > 200:
                    snippet = snippet[:197] + "..."
                matches.append(f"{disp}:{line_no}: {snippet}")

    if target.is_file():
        _scan_file(target)
    else:
        for dirpath, dirnames, filenames in os.walk(target):
            dirnames[:] = sorted(d for d in dirnames if d not in IGNORED_DIRS)
            for fname in sorted(filenames):
                if more_available:
                    break
                _scan_file(Path(dirpath) / fname)
            if more_available:
                break

    if not matches:
        return "No matches found."

    result = "\n".join(matches)
    if more_available:
        result += f"\n... (capped at {max_results} matches)"
    return result


_RG_LINE_RE = re.compile(r"^((?:[A-Za-z]:)?[^:\r\n]+):(\d+):(.*)$")


async def search_files(
    workspace: Path,
    pattern: str,
    path: str = ".",
    max_results: int = 40,
) -> str:
    """Search files by regex using ripgrep (``rg``) when available, else Python fallback."""
    if not pattern:
        raise ValueError("pattern must not be empty")

    target = _resolve_path(workspace, path)
    if not target.exists():
        raise FileNotFoundError(f"Search path not found: {path}")

    limit = max(1, min(int(max_results), 200))
    rg_bin = shutil.which("rg")

    if rg_bin:
        cmd = [
            rg_bin,
            "--line-number",
            "--no-heading",
            "--color=never",
            "--with-filename",
        ]
        for ignored in sorted(IGNORED_DIRS):
            cmd.extend(["--glob", f"!{ignored}/**"])
        cmd.extend(["--", pattern, str(target)])

        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=str(workspace.resolve()),
            )
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=20.0)
        except (OSError, TimeoutError):
            return _search_python(workspace, pattern, target, limit)

        if proc.returncode == 1:
            return "No matches found."
        if proc.returncode not in (0, 1):
            err = stderr.decode("utf-8", errors="replace").strip()
            raise ValueError(f"Search error: {err or f'rg exited with {proc.returncode}'}")

        raw_lines = stdout.decode("utf-8", errors="replace").splitlines()
        ws_resolved = workspace.resolve()
        formatted: list[str] = []
        for raw in raw_lines[:limit]:
            # Normalize absolute prefix back to clean workspace-relative POSIX path.
            match = _RG_LINE_RE.match(raw)
            if match:
                fpath = Path(match.group(1))
                disp = _display_path(ws_resolved, fpath)
                snippet = match.group(3).strip()
                if len(snippet) > 200:
                    snippet = snippet[:197] + "..."
                formatted.append(f"{disp}:{match.group(2)}: {snippet}")
            else:
                formatted.append(raw[:240])

        if not formatted:
            return "No matches found."
        result = "\n".join(formatted)
        if len(raw_lines) > limit:
            result += f"\n... (showing {limit} of {len(raw_lines)} matches)"
        return result

    return _search_python(workspace, pattern, target, limit)


__all__ = [
    "IGNORED_DIRS",
    "_search_python",
    "edit_file",
    "list_dir",
    "read_file",
    "search_files",
    "write_file",
]
