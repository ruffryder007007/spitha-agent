"""Cross-platform async shell execution tool (Linux + Windows)."""

from __future__ import annotations

import asyncio
import os
import signal
import subprocess
import sys
from pathlib import Path

from spitha.tools.spill import SpillStore
from spitha.types import ToolResult


def _resolve_cwd(cwd: str | None, workspace: Path | None) -> Path:
    base = workspace.resolve() if workspace is not None else Path.cwd()
    if not cwd:
        return base
    candidate = Path(cwd).expanduser()
    resolved = candidate if candidate.is_absolute() else (base / candidate).resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"Working directory does not exist: {resolved}")
    if not resolved.is_dir():
        raise NotADirectoryError(f"Working directory is not a directory: {resolved}")
    return resolved


async def _terminate_process_tree(proc: asyncio.subprocess.Process) -> None:
    """Kill a subprocess and its children cleanly on both POSIX and Windows."""
    if proc.returncode is not None:
        return

    if sys.platform == "win32":
        try:
            killer = await asyncio.create_subprocess_exec(
                "taskkill",
                "/F",
                "/T",
                "/PID",
                str(proc.pid),
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            await asyncio.wait_for(killer.wait(), timeout=5.0)
        except Exception:
            try:
                proc.kill()
            except ProcessLookupError:
                pass
    else:
        killpg = getattr(os, "killpg", None)
        sigterm = getattr(signal, "SIGTERM", None)
        sigkill = getattr(signal, "SIGKILL", None)
        try:
            if killpg is not None and sigterm is not None:
                killpg(proc.pid, sigterm)
            else:
                proc.terminate()
        except ProcessLookupError:
            return
        except OSError:
            try:
                proc.terminate()
            except ProcessLookupError:
                return

        try:
            await asyncio.wait_for(proc.wait(), timeout=1.5)
            return
        except TimeoutError:
            pass

        try:
            if killpg is not None and sigkill is not None:
                killpg(proc.pid, sigkill)
            else:
                proc.kill()
        except (ProcessLookupError, OSError):
            try:
                proc.kill()
            except ProcessLookupError:
                pass

    try:
        await asyncio.wait_for(proc.wait(), timeout=3.0)
    except TimeoutError:
        pass


async def run_shell(
    command: str,
    cwd: str | None = None,
    timeout_s: float = 60,
    *,
    workspace: Path | None = None,
    spill_store: SpillStore | None = None,
    shell: str | None = None,
) -> ToolResult:
    """Execute a shell command asynchronously and capture combined stdout/stderr.

    Works on both Linux/macOS (POSIX shell via ``start_new_session``) and Windows
    (``cmd.exe`` via ``create_subprocess_shell`` or ``powershell.exe`` when requested).
    Returns a :class:`ToolResult` with ``is_error=True`` on non-zero exit or timeout.
    """
    if not command or not command.strip():
        raise ValueError("command must not be empty")

    work_dir = _resolve_cwd(cwd, workspace)
    timeout = max(0.05, float(timeout_s))

    if sys.platform == "win32":
        creationflags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        if shell and shell.lower() in {"pwsh", "powershell"}:
            exe = "pwsh.exe" if shell.lower() == "pwsh" else "powershell.exe"
            proc = await asyncio.create_subprocess_exec(
                exe,
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                command,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                cwd=str(work_dir),
                creationflags=creationflags,
            )
        else:
            proc = await asyncio.create_subprocess_shell(
                command,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                cwd=str(work_dir),
                creationflags=creationflags,
            )
    else:
        proc = await asyncio.create_subprocess_shell(
            command,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            cwd=str(work_dir),
            start_new_session=True,
        )

    timed_out = False
    raw_output = b""
    try:
        raw_output, _ = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except TimeoutError:
        timed_out = True
        await _terminate_process_tree(proc)
        if proc.stdout is not None:
            try:
                raw_output = await asyncio.wait_for(proc.stdout.read(), timeout=1.0)
            except Exception:
                raw_output = b""

    text = raw_output.decode("utf-8", errors="replace").rstrip("\r\n")
    if timed_out:
        header = f"[exit_code: -1 (timed out after {timeout_s}s)]"
        is_error = True
    else:
        header = f"[exit_code: {proc.returncode}]"
        is_error = proc.returncode != 0

    formatted = f"{header}\n{text}" if text else f"{header}\n(no output)"

    if spill_store is not None:
        outcome = spill_store.maybe_spill(formatted)
        return ToolResult(
            tool_call_id="",
            name="run_shell",
            content=outcome.content,
            is_error=is_error,
            spilled_id=outcome.spilled_id,
            original_chars=outcome.original_chars,
        )
    return ToolResult(
        tool_call_id="",
        name="run_shell",
        content=formatted,
        is_error=is_error,
        spilled_id=None,
        original_chars=len(formatted),
    )


__all__ = ["run_shell"]
