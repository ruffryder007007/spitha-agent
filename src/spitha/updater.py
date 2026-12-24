"""Cross-platform safe self-updater for Spitha.

Updates Spitha code/installation without ever modifying user configuration
(`config.toml`) or persistent SQLite memory (`memory.db`).
"""

from __future__ import annotations

import importlib.metadata
import json
import shutil
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import httpx

from spitha.config import default_config_path, default_data_dir

REPO_GIT_URL = "https://github.com/ruffryder007007/spitha-agent.git"
GITHUB_MAIN_COMMIT_API = (
    "https://api.github.com/repos/ruffryder007007/spitha-agent/commits/main"
)

InstallMode = Literal["git_editable", "uv_tool", "pip"]
CommandRunner = Callable[..., Any]


@dataclass(slots=True)
class InstallInfo:
    """Detected Spitha installation metadata and preserved user-data paths."""

    mode: InstallMode
    repo_root: Path | None
    current_version: str
    current_commit: str
    config_path: Path
    memory_db_path: Path


@dataclass(slots=True)
class UpdateCheckResult:
    """Outcome of querying GitHub for the latest commit on `main`."""

    install: InstallInfo
    remote_commit: str
    remote_message: str
    remote_date: str
    update_available: bool | None
    error: str = ""


@dataclass(slots=True)
class UpdateResult:
    """Outcome of running `run_update()`."""

    success: bool
    updated: bool
    message: str
    previous_commit: str
    new_commit: str
    command_run: list[str]
    preserved_paths: list[Path]


def _default_runner(
    cmd: list[str], cwd: Path | None = None
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        cwd=str(cwd) if cwd is not None else None,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )


def _invoke_runner(
    runner: CommandRunner, cmd: list[str], cwd: Path | None = None
) -> Any:
    try:
        return runner(cmd, cwd=cwd)
    except TypeError:
        return runner(cmd)


def _get_version() -> str:
    try:
        from spitha import __version__

        return __version__
    except Exception:  # noqa: BLE001
        try:
            return importlib.metadata.version("spitha")
        except Exception:  # noqa: BLE001
            return "0.1.0"


def _git_short_head(repo_root: Path, runner: CommandRunner | None = None) -> str:
    exec_cmd = runner or _default_runner
    try:
        proc = _invoke_runner(exec_cmd, ["git", "rev-parse", "--short", "HEAD"], cwd=repo_root)
    except OSError:
        return ""
    if getattr(proc, "returncode", 1) == 0:
        return str(getattr(proc, "stdout", "")).strip()
    return ""


def _direct_url_commit() -> str:
    """Read short VCS commit SHA from PEP 610 `direct_url.json`, if installed from git."""
    try:
        dist = importlib.metadata.distribution("spitha")
        raw = dist.read_text("direct_url.json")
        if not raw:
            return ""
        data = json.loads(raw)
        vcs_info = data.get("vcs_info")
        if isinstance(vcs_info, dict):
            commit_id = str(vcs_info.get("commit_id", "")).strip()
            return commit_id[:7] if commit_id else ""
    except Exception:  # noqa: BLE001
        return ""
    return ""


def _is_uv_tool_path(pkg_file: Path, exe_path: Path) -> bool:
    pkg_parts = [p.lower() for p in pkg_file.parts]
    exe_parts = [p.lower() for p in exe_path.parts]

    # Typical uv tool layouts:
    #   Linux/macOS: ~/.local/share/uv/tools/spitha/...
    #   Windows:     %APPDATA%\uv\tools\spitha\...
    for parts in (pkg_parts, exe_parts):
        if "uv" in parts and "tools" in parts:
            return True
    return bool(shutil.which("uv") and "uv" in exe_parts)


def detect_install_mode(
    package_file: Path | None = None,
    *,
    executable_path: Path | None = None,
) -> InstallInfo:
    """Detect how Spitha is installed (`git_editable`, `uv_tool`, or `pip`)."""
    explicit_pkg = package_file is not None
    pkg_file = Path(package_file).resolve() if package_file is not None else Path(__file__).resolve()
    exe_path = Path(executable_path) if executable_path is not None else Path(sys.executable)

    config_path = default_config_path()
    memory_db_path = default_data_dir() / "memory.db"
    version = _get_version()

    # Check ancestor directories for a git checkout with pyproject.toml.
    for candidate in pkg_file.parents[:6]:
        if (candidate / ".git").exists() and (candidate / "pyproject.toml").is_file():
            return InstallInfo(
                mode="git_editable",
                repo_root=candidate,
                current_version=version,
                current_commit=_git_short_head(candidate),
                config_path=config_path,
                memory_db_path=memory_db_path,
            )

    mode: InstallMode = "uv_tool" if _is_uv_tool_path(pkg_file, exe_path) else "pip"
    commit = "" if explicit_pkg else _direct_url_commit()

    return InstallInfo(
        mode=mode,
        repo_root=None,
        current_version=version,
        current_commit=commit,
        config_path=config_path,
        memory_db_path=memory_db_path,
    )


async def check_for_update(
    install: InstallInfo,
    *,
    client: httpx.AsyncClient | None = None,
    timeout_s: float = 10.0,
) -> UpdateCheckResult:
    """Query GitHub for the latest commit on `main` and compare with `install`."""
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": f"spitha/{install.current_version}",
    }

    owns_client = client is None
    http = client or httpx.AsyncClient(timeout=timeout_s)
    try:
        resp = await http.get(GITHUB_MAIN_COMMIT_API, headers=headers)
        resp.raise_for_status()
        data = resp.json()
        if not isinstance(data, dict):
            return UpdateCheckResult(
                install=install,
                remote_commit="",
                remote_message="",
                remote_date="",
                update_available=None,
                error="Unexpected GitHub API response format.",
            )

        full_sha = str(data.get("sha", "")).strip()
        remote_commit = full_sha[:7] if full_sha else ""
        commit_obj = data.get("commit") if isinstance(data.get("commit"), dict) else {}
        raw_msg = str(commit_obj.get("message", "")).strip()
        remote_message = raw_msg.splitlines()[0].strip() if raw_msg else ""

        committer = commit_obj.get("committer") or commit_obj.get("author") or {}
        remote_date = str(committer.get("date", "")).strip() if isinstance(committer, dict) else ""

        update_available: bool | None
        if install.current_commit and full_sha:
            update_available = not full_sha.lower().startswith(install.current_commit.lower())
        else:
            update_available = None

        return UpdateCheckResult(
            install=install,
            remote_commit=remote_commit,
            remote_message=remote_message,
            remote_date=remote_date,
            update_available=update_available,
        )
    except Exception as exc:  # noqa: BLE001
        return UpdateCheckResult(
            install=install,
            remote_commit="",
            remote_message="",
            remote_date="",
            update_available=None,
            error=str(exc),
        )
    finally:
        if owns_client:
            await http.aclose()


def _format_cmd_error(cmd: list[str], proc: Any) -> str:
    stderr = str(getattr(proc, "stderr", "")).strip()
    stdout = str(getattr(proc, "stdout", "")).strip()
    detail = stderr or stdout or f"exit code {getattr(proc, 'returncode', 1)}"
    return f"Command failed ({' '.join(cmd)}): {detail}"


def run_update(
    install: InstallInfo,
    *,
    force: bool = False,
    runner: CommandRunner | None = None,
) -> UpdateResult:
    """Safely update Spitha while preserving user config and SQLite memory."""
    preserved_paths = [install.config_path, install.memory_db_path]
    exec_cmd = runner or _default_runner

    if install.mode == "git_editable":
        repo_root = install.repo_root
        if repo_root is None:
            return UpdateResult(
                success=False,
                updated=False,
                message="Editable install detected, but repository root path is missing.",
                previous_commit=install.current_commit,
                new_commit=install.current_commit,
                command_run=[],
                preserved_paths=preserved_paths,
            )

        if not force:
            status_cmd = ["git", "status", "--porcelain"]
            try:
                status_proc = _invoke_runner(exec_cmd, status_cmd, cwd=repo_root)
            except OSError as exc:
                return UpdateResult(
                    success=False,
                    updated=False,
                    message=f"Could not run git: {exc}",
                    previous_commit=install.current_commit,
                    new_commit=install.current_commit,
                    command_run=status_cmd,
                    preserved_paths=preserved_paths,
                )

            if getattr(status_proc, "returncode", 1) != 0:
                return UpdateResult(
                    success=False,
                    updated=False,
                    message=_format_cmd_error(status_cmd, status_proc),
                    previous_commit=install.current_commit,
                    new_commit=install.current_commit,
                    command_run=status_cmd,
                    preserved_paths=preserved_paths,
                )

            dirty = str(getattr(status_proc, "stdout", "")).strip()
            if dirty:
                return UpdateResult(
                    success=False,
                    updated=False,
                    message=(
                        "Refusing to update: working tree has uncommitted changes. "
                        "Commit or stash your changes first, or re-run with --force."
                    ),
                    previous_commit=install.current_commit,
                    new_commit=install.current_commit,
                    command_run=status_cmd,
                    preserved_paths=preserved_paths,
                )

        previous_commit = install.current_commit or _git_short_head(repo_root, exec_cmd)
        pull_cmd = ["git", "pull", "--ff-only", "origin", "main"]
        try:
            pull_proc = _invoke_runner(exec_cmd, pull_cmd, cwd=repo_root)
        except OSError as exc:
            return UpdateResult(
                success=False,
                updated=False,
                message=f"Could not run git pull: {exc}",
                previous_commit=previous_commit,
                new_commit=previous_commit,
                command_run=pull_cmd,
                preserved_paths=preserved_paths,
            )

        if getattr(pull_proc, "returncode", 1) != 0:
            return UpdateResult(
                success=False,
                updated=False,
                message=_format_cmd_error(pull_cmd, pull_proc),
                previous_commit=previous_commit,
                new_commit=previous_commit,
                command_run=pull_cmd,
                preserved_paths=preserved_paths,
            )

        new_commit = _git_short_head(repo_root, exec_cmd) or previous_commit

        if shutil.which("uv") is not None:
            sync_cmd = ["uv", "sync"]
            try:
                sync_proc = _invoke_runner(exec_cmd, sync_cmd, cwd=repo_root)
            except OSError as exc:
                return UpdateResult(
                    success=False,
                    updated=new_commit != previous_commit,
                    message=f"Pulled latest code, but `uv sync` failed: {exc}",
                    previous_commit=previous_commit,
                    new_commit=new_commit,
                    command_run=sync_cmd,
                    preserved_paths=preserved_paths,
                )
            if getattr(sync_proc, "returncode", 1) != 0:
                return UpdateResult(
                    success=False,
                    updated=new_commit != previous_commit,
                    message=_format_cmd_error(sync_cmd, sync_proc),
                    previous_commit=previous_commit,
                    new_commit=new_commit,
                    command_run=sync_cmd,
                    preserved_paths=preserved_paths,
                )

        pull_stdout = str(getattr(pull_proc, "stdout", "")).strip()
        if previous_commit and new_commit and previous_commit != new_commit:
            updated = True
            msg = f"Updated Spitha ({previous_commit} -> {new_commit})."
        elif "already up to date" in pull_stdout.lower() or "already up-to-date" in pull_stdout.lower():
            updated = False
            msg = f"Spitha is already up to date ({new_commit or previous_commit})."
        else:
            updated = new_commit != previous_commit
            msg = (
                f"Updated Spitha ({previous_commit} -> {new_commit})."
                if updated
                else f"Spitha is already up to date ({new_commit or previous_commit})."
            )

        return UpdateResult(
            success=True,
            updated=updated,
            message=msg,
            previous_commit=previous_commit,
            new_commit=new_commit,
            command_run=pull_cmd,
            preserved_paths=preserved_paths,
        )

    if install.mode == "uv_tool":
        cmd = ["uv", "tool", "install", "--force", "--upgrade", f"git+{REPO_GIT_URL}"]
        try:
            proc = _invoke_runner(exec_cmd, cmd, cwd=None)
        except OSError as exc:
            return UpdateResult(
                success=False,
                updated=False,
                message=f"Could not run uv: {exc}",
                previous_commit=install.current_commit,
                new_commit=install.current_commit,
                command_run=cmd,
                preserved_paths=preserved_paths,
            )

        if getattr(proc, "returncode", 1) != 0:
            # Fallback to `uv tool upgrade spitha`
            fallback_cmd = ["uv", "tool", "upgrade", "spitha"]
            try:
                fb_proc = _invoke_runner(exec_cmd, fallback_cmd, cwd=None)
            except OSError:
                fb_proc = None

            if fb_proc is None or getattr(fb_proc, "returncode", 1) != 0:
                return UpdateResult(
                    success=False,
                    updated=False,
                    message=_format_cmd_error(cmd, proc),
                    previous_commit=install.current_commit,
                    new_commit=install.current_commit,
                    command_run=cmd,
                    preserved_paths=preserved_paths,
                )
            cmd = fallback_cmd

        return UpdateResult(
            success=True,
            updated=True,
            message="Upgraded Spitha via uv tool (config and SQLite memory preserved).",
            previous_commit=install.current_commit,
            new_commit="",
            command_run=cmd,
            preserved_paths=preserved_paths,
        )

    # Default: pip install --upgrade
    cmd = [sys.executable, "-m", "pip", "install", "--upgrade", f"git+{REPO_GIT_URL}"]
    try:
        proc = _invoke_runner(exec_cmd, cmd, cwd=None)
    except OSError as exc:
        return UpdateResult(
            success=False,
            updated=False,
            message=f"Could not run pip: {exc}",
            previous_commit=install.current_commit,
            new_commit=install.current_commit,
            command_run=cmd,
            preserved_paths=preserved_paths,
        )

    if getattr(proc, "returncode", 1) != 0:
        return UpdateResult(
            success=False,
            updated=False,
            message=_format_cmd_error(cmd, proc),
            previous_commit=install.current_commit,
            new_commit=install.current_commit,
            command_run=cmd,
            preserved_paths=preserved_paths,
        )

    return UpdateResult(
        success=True,
        updated=True,
        message="Upgraded Spitha via pip (config and SQLite memory preserved).",
        previous_commit=install.current_commit,
        new_commit="",
        command_run=cmd,
        preserved_paths=preserved_paths,
    )


__all__ = [
    "GITHUB_MAIN_COMMIT_API",
    "REPO_GIT_URL",
    "InstallInfo",
    "InstallMode",
    "UpdateCheckResult",
    "UpdateResult",
    "check_for_update",
    "detect_install_mode",
    "run_update",
]
