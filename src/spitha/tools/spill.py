"""Smart spill-to-disk output truncation for KV-cache-friendly context control."""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass
from pathlib import Path

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_MAX_READ_LINES = 300
_MAX_READ_CHARS = 12_000


@dataclass(slots=True)
class SpillOutcome:
    """Result of running text through :class:`SpillStore.maybe_spill`."""

    content: str
    spilled_id: str | None
    original_chars: int
    was_spilled: bool


class SpillStore:
    """Persists oversized tool outputs to disk and returns compact head+tail previews.

    Keeping large tool outputs out of the chat history prevents ballooning the
    context window and triggering premature KV-cache-invalidating compactions.
    """

    def __init__(self, data_dir: Path | str, max_chars: int = 3000) -> None:
        self.data_dir = Path(data_dir)
        self.spills_dir = self.data_dir / "spills"
        self.max_chars = max(200, int(max_chars))
        self._spill_count = 0
        self._total_spilled_chars = 0

    def _new_id(self) -> str:
        for _ in range(16):
            candidate = uuid.uuid4().hex[:8]
            if not (self.spills_dir / f"{candidate}.txt").exists():
                return candidate
        return uuid.uuid4().hex[:16]

    def get_path(self, spill_id: str) -> Path:
        """Return the validated disk path for ``spill_id``."""
        cleaned = str(spill_id).strip()
        if not _SAFE_ID_RE.match(cleaned):
            raise ValueError(f"Invalid spill_id: {spill_id!r}")
        return self.spills_dir / f"{cleaned}.txt"

    def maybe_spill(self, text: str, max_chars: int | None = None) -> SpillOutcome:
        """Return ``text`` unchanged if small, else spill to disk and return preview."""
        limit = self.max_chars if max_chars is None else max(120, int(max_chars))
        orig_len = len(text)
        if orig_len <= limit:
            return SpillOutcome(
                content=text,
                spilled_id=None,
                original_chars=orig_len,
                was_spilled=False,
            )

        self.spills_dir.mkdir(parents=True, exist_ok=True)
        spill_id = self._new_id()
        target = self.spills_dir / f"{spill_id}.txt"
        target.write_text(text, encoding="utf-8", errors="replace")

        total_lines = len(text.splitlines()) or (1 if text else 0)
        footer = (
            f"\n[truncated: {total_lines} lines, {orig_len} chars; "
            f"full output saved to spill_id={spill_id}; "
            f"call read_spill(spill_id=\"{spill_id}\", start_line=1, end_line=120) to inspect]"
        )

        # Allocate remaining preview budget into ~65% head and ~35% tail.
        sep_template = "\n... ({omitted} chars omitted) ...\n"
        budget = max(80, limit - len(footer) - len(sep_template) - 10)
        head_len = max(40, int(budget * 0.65))
        tail_len = max(20, budget - head_len)

        if head_len + tail_len >= orig_len:
            head_len = max(1, orig_len // 2)
            tail_len = max(1, orig_len - head_len - 1)

        head = text[:head_len].rstrip()
        tail = text[-tail_len:].lstrip() if tail_len > 0 else ""
        omitted = max(0, orig_len - len(head) - len(tail))
        preview = f"{head}{sep_template.format(omitted=omitted)}{tail}{footer}"

        self._spill_count += 1
        self._total_spilled_chars += orig_len

        return SpillOutcome(
            content=preview,
            spilled_id=spill_id,
            original_chars=orig_len,
            was_spilled=True,
        )

    def read_spill(
        self,
        spill_id: str,
        start_line: int = 1,
        end_line: int = 120,
    ) -> str:
        """Read a 1-indexed inclusive line slice from a previously spilled output."""
        path = self.get_path(spill_id)
        if not path.is_file():
            raise FileNotFoundError(f"Spill not found: {spill_id}")

        text = path.read_text(encoding="utf-8", errors="replace")
        lines = text.splitlines()
        total = len(lines)
        if total == 0:
            return f"[spill {spill_id}: empty]"

        start = max(1, int(start_line))
        if start > total:
            return f"[spill {spill_id}: start_line {start} exceeds total {total} lines]"

        requested_end = max(start, int(end_line))
        capped_end = min(total, requested_end, start + _MAX_READ_LINES - 1)

        out_lines: list[str] = []
        char_count = 0
        actual_end = start - 1
        truncated_by_chars = False

        for line_no in range(start, capped_end + 1):
            formatted = f"{line_no}: {lines[line_no - 1]}"
            if out_lines and char_count + len(formatted) + 1 > _MAX_READ_CHARS:
                truncated_by_chars = True
                break
            out_lines.append(formatted)
            char_count += len(formatted) + 1
            actual_end = line_no

        header = f"[spill {spill_id}: lines {start}-{actual_end} of {total}]"
        body = "\n".join(out_lines)
        if actual_end < total and (truncated_by_chars or requested_end > actual_end):
            note = f"\n[more lines available: call read_spill(spill_id=\"{spill_id}\", start_line={actual_end + 1}, end_line={min(total, actual_end + 120)})]"
            return f"{header}\n{body}{note}"
        return f"{header}\n{body}"

    def list_spills(self) -> list[str]:
        """Return sorted spill IDs currently stored on disk."""
        if not self.spills_dir.is_dir():
            return []
        return sorted(p.stem for p in self.spills_dir.glob("*.txt"))

    def stats(self) -> dict[str, int]:
        """Return spill statistics for session telemetry."""
        files_on_disk = len(self.list_spills())
        return {
            "spill_count": self._spill_count,
            "total_spilled_chars": self._total_spilled_chars,
            "files_on_disk": files_on_disk,
        }


__all__ = ["SpillOutcome", "SpillStore"]
