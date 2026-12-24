"""Tests for Spitha's KV-cache-safe persistent SQLite + FTS5 memory system."""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

import pytest

from spitha.memory import MemoryItem, MemoryStore, build_memory_tools


class TestMemoryCRUDAndPersistence:
    def test_save_get_list_delete_and_stats(self, tmp_path: Path) -> None:
        db_file = tmp_path / "subdir" / "spitha_memory.db"
        with MemoryStore(db_file) as store:
            assert db_file.exists()
            assert store.fts_enabled is True

            # Verify WAL mode is active on file-backed SQLite database
            journal_mode = store._conn.execute("PRAGMA journal_mode").fetchone()[0]
            assert str(journal_mode).lower() == "wal"

            m1 = store.save(
                "User runs RTX 4070 SUPER 12GB VRAM with 64GB DDR5 RAM.",
                category="hardware",
                tags=["GPU", "rtx", "gpu", " 4070 "],
                importance=0.95,
                key="pc.hardware",
                pinned=True,
            )
            assert isinstance(m1, MemoryItem)
            assert m1.id >= 1
            assert m1.key == "pc.hardware"
            assert m1.category == "hardware"
            assert m1.tags == ["gpu", "rtx", "4070"]
            assert m1.importance == pytest.approx(0.95)
            assert m1.pinned is True
            assert m1.access_count == 0

            m2 = store.save(
                "Project uses uv and pytest for testing.",
                category="project",
                tags=["tooling"],
                importance=0.8,
            )

            assert store.get(m1.id) == m1
            assert store.get_by_key("pc.hardware") == m1
            assert store.get(999999) is None

            recent = store.list_recent(limit=10)
            assert [item.id for item in recent] == [m2.id, m1.id]

            only_hw = store.list_recent(limit=10, category="HARDWARE")
            assert [item.id for item in only_hw] == [m1.id]

            st = store.stats()
            assert st["total_memories"] == 2
            assert st["pinned_memories"] == 1
            assert st["categories"] == {"hardware": 1, "project": 1}
            assert st["fts_enabled"] is True
            assert st["db_size_bytes"] > 0

            assert store.delete(m2.id) is True
            assert store.delete(m2.id) is False
            assert store.get(m2.id) is None
            assert store.stats()["total_memories"] == 1

        # Reopen to verify true cross-session persistence
        with MemoryStore(db_file) as reopened:
            persisted = reopened.get_by_key("pc.hardware")
            assert persisted is not None
            assert "RTX 4070 SUPER" in persisted.content
            assert persisted.pinned is True

    def test_validation_and_clamping(self) -> None:
        with MemoryStore(":memory:") as store:
            with pytest.raises(ValueError, match="empty"):
                store.save("   ")

            hi = store.save("High clamp test", importance=5.0)
            lo = store.save("Low clamp test", importance=-3.0)
            assert hi.importance == pytest.approx(1.0)
            assert lo.importance == pytest.approx(0.0)


class TestUpsertAndDeduplication:
    def test_upsert_by_key(self) -> None:
        with MemoryStore(":memory:") as store:
            first = store.save(
                "Default model is Qwen3-30B-A3B Q4_K_M",
                category="config",
                tags=["model"],
                importance=0.7,
                key="default_model",
                pinned=False,
            )
            second = store.save(
                "Default model is Qwen3-Coder-30B-A3B Q4_K_M",
                category="config",
                tags=["model", "coder"],
                importance=0.9,
                key="default_model",
                pinned=True,
            )

            assert second.id == first.id
            assert second.content == "Default model is Qwen3-Coder-30B-A3B Q4_K_M"
            assert second.tags == ["model", "coder"]
            assert second.importance == pytest.approx(0.9)
            assert second.pinned is True
            assert store.stats()["total_memories"] == 1

    def test_near_duplicate_deduplication_and_distinct_preservation(self) -> None:
        with MemoryStore(":memory:") as store:
            orig = store.save(
                "User prefers dark mode and compact terminal output in VS Code",
                category="preference",
                tags=["ui"],
                importance=0.6,
                pinned=False,
            )
            near_dup = store.save(
                "User prefers dark mode and compact terminal output in VS Code.",
                category="preference",
                tags=["terminal"],
                importance=0.85,
                pinned=True,
            )
            assert near_dup.id == orig.id
            assert near_dup.tags == ["ui", "terminal"]
            assert near_dup.importance == pytest.approx(0.85)
            assert near_dup.pinned is True
            assert store.stats()["total_memories"] == 1

            # Near-identical minor rewording also deduplicates cleanly
            reworded = store.save(
                "User prefers dark mode and compact terminal output in VS Code editor",
                category="preference",
                tags=["vscode"],
            )
            assert reworded.id == orig.id
            assert "vscode" in reworded.tags

            # Distinct fact in same category must NOT be merged
            distinct = store.save(
                "User prefers pytest with ruff linting for Python repos",
                category="preference",
                tags=["python"],
            )
            assert distinct.id != orig.id
            assert store.stats()["total_memories"] == 2


class TestSearchRankingAndFallback:
    def test_fts5_ranking_and_access_count(self) -> None:
        with MemoryStore(":memory:") as store:
            assert store.fts_enabled is True
            m_kv = store.save(
                "llama-server KV cache stays warm when system prompt prefix is immutable",
                category="architecture",
                tags=["kv-cache", "llama-server"],
                importance=0.8,
                key="kv_cache_rule",
            )
            store.save(
                "Python packaging uses hatchling in pyproject.toml",
                category="project",
                tags=["python"],
                importance=0.8,
            )
            store.save(
                "Cache invalidation happens if timestamps are injected into system prompt",
                category="architecture",
                tags=["cache"],
                importance=0.6,
            )

            before_updated = m_kv.updated_at
            results = store.search("llama-server KV cache prefix", limit=3)
            assert len(results) >= 1
            assert results[0].id == m_kv.id
            assert results[0].access_count == 1
            assert results[0].score > 0.0

            # Verify access_count persisted without mutating updated_at
            refetched = store.get(m_kv.id)
            assert refetched is not None
            assert refetched.access_count == 1
            assert refetched.updated_at == before_updated

            # Special characters in query must never break FTS5 MATCH syntax
            punct_results = store.search('kv-cache: (llama/server) "prefix"* + ?!', limit=5)
            assert any(item.id == m_kv.id for item in punct_results)

            # Category filter works
            only_project = store.search("cache", limit=5, category="project")
            assert only_project == []

    def test_delete_cleans_fts5_index(self) -> None:
        with MemoryStore(":memory:") as store:
            item = store.save("Unique zephyr quantum token for deletion test")
            assert len(store.search("zephyr quantum")) == 1
            assert store.delete(item.id) is True
            assert store.search("zephyr quantum") == []

    def test_importance_and_recency_hybrid_scoring(self) -> None:
        with MemoryStore(":memory:") as store:
            now = time.time()
            # Same text relevance, different importance
            low_imp = store.save("Tailscale mesh connects laptop to gaming workstation", importance=0.1)
            high_imp = store.save("Tailscale mesh connects desktop to gaming workstation", importance=0.95)
            # Align timestamps so only importance differs
            store._conn.execute(
                "UPDATE memories SET updated_at = ? WHERE id IN (?, ?)",
                (now, low_imp.id, high_imp.id),
            )
            store._conn.commit()

            imp_results = store.search("Tailscale mesh gaming workstation", limit=2)
            assert [r.id for r in imp_results] == [high_imp.id, low_imp.id]

        with MemoryStore(":memory:") as store:
            now = time.time()
            # Same importance and comparable text, different recency
            old_item = store.save("Benchmark latency target under 200ms on local server", importance=0.7)
            new_item = store.save("Benchmark latency target under 180ms on local server", importance=0.7)
            store._conn.execute(
                "UPDATE memories SET updated_at = ? WHERE id = ?",
                (now - 90 * 86400.0, old_item.id),
            )
            store._conn.execute(
                "UPDATE memories SET updated_at = ? WHERE id = ?",
                (now, new_item.id),
            )
            store._conn.commit()

            rec_results = store.search("Benchmark latency target local server", limit=2)
            assert [r.id for r in rec_results] == [new_item.id, old_item.id]

    def test_fallback_search_without_fts5(self) -> None:
        with MemoryStore(":memory:", enable_fts=False) as store:
            assert store.fts_enabled is False
            m1 = store.save(
                "Windows launcher uses PowerShell script for llama-server",
                category="platform",
                tags=["windows", "powershell"],
                importance=0.9,
            )
            store.save(
                "Linux launcher uses Bash script",
                category="platform",
                tags=["linux", "bash"],
                importance=0.7,
            )

            results = store.search("PowerShell llama-server", limit=5)
            assert len(results) >= 1
            assert results[0].id == m1.id
            assert results[0].access_count == 1

            # Verify FTS table does not exist in fallback mode
            fts_row = store._conn.execute(
                "SELECT 1 FROM sqlite_master WHERE name='memories_fts'"
            ).fetchone()
            assert fts_row is None

    def test_fts5_rebuilds_when_upgrading_non_fts_db(self, tmp_path: Path) -> None:
        db_file = tmp_path / "upgrade.db"
        with MemoryStore(db_file, enable_fts=False) as s1:
            s1.save("Preexisting memory before FTS5 activation", tags=["upgrade"])

        with MemoryStore(db_file, enable_fts=True) as s2:
            assert s2.fts_enabled is True
            hits = s2.search("Preexisting activation")
            assert len(hits) == 1


class TestEpisodesAndEpochPreamble:
    def test_episodes_and_sessions(self) -> None:
        with MemoryStore(":memory:") as store:
            e1 = store.record_episode("sess-1", epoch=1, summary="Initialized repo and core types.")
            e2 = store.record_episode("sess-1", epoch=2, summary="Implemented SQLite FTS5 store.")
            e3 = store.record_episode("sess-2", epoch=1, summary="Tuned 30B MoE offload flags.")

            recent_all = store.recent_episodes(limit=2)
            assert [e["id"] for e in recent_all] == [e3["id"], e2["id"]]

            recent_s1 = store.recent_episodes(limit=5, session_id="sess-1")
            assert [e["id"] for e in recent_s1] == [e2["id"], e1["id"]]

            st = store.stats()
            assert st["total_sessions"] == 2
            assert st["total_episodes"] == 3

            # Verify sessions table has latest summary for sess-1
            row = store._conn.execute("SELECT summary FROM sessions WHERE id = 'sess-1'").fetchone()
            assert row["summary"] == "Implemented SQLite FTS5 store."

    def test_epoch_preamble_empty_store(self) -> None:
        with MemoryStore(":memory:") as store:
            assert store.build_epoch_preamble() == ""
            assert store.build_epoch_preamble(max_chars=0) == ""

    def test_epoch_preamble_determinism_and_no_side_effects(self) -> None:
        with MemoryStore(":memory:") as store:
            p1 = store.save("Pinned GPU spec: RTX 4070 SUPER 12GB", importance=0.95, pinned=True)
            p2 = store.save("Pinned RAM spec: 64GB DDR5", importance=0.90, pinned=True)
            f1 = store.save("Uses hatchling src layout with Python 3.11+", importance=0.85)
            store.save("Prefers concise git commit messages", importance=0.5)
            store.record_episode("sess-a", epoch=2, summary="Completed epoch compaction tests.")

            preamble_1 = store.build_epoch_preamble(max_chars=1600, query_hint="hatchling")
            # Searching mid-epoch increments access_count, must NOT perturb preamble determinism
            store.search("RTX 4070")
            preamble_2 = store.build_epoch_preamble(max_chars=1600, query_hint="hatchling")

            assert preamble_1 == preamble_2
            assert len(preamble_1) <= 1600
            assert "[Persistent Memory]" in preamble_1
            assert "Pinned:" in preamble_1
            assert f"(#{p1.id})" in preamble_1
            assert f"(#{p2.id})" in preamble_1
            assert "Relevant:" in preamble_1
            assert f"(#{f1.id})" in preamble_1
            assert "Last Session (epoch 2):" in preamble_1
            assert "Completed epoch compaction tests." in preamble_1

            # Ensure build_epoch_preamble did NOT bump access_count on f1 or p2
            assert store.get(f1.id).access_count == 0
            assert store.get(p2.id).access_count == 0

    @pytest.mark.parametrize("max_chars", [15, 50, 120, 300, 800, 1600])
    def test_epoch_preamble_strict_max_chars_bound(self, max_chars: int) -> None:
        with MemoryStore(":memory:") as store:
            for i in range(25):
                store.save(
                    f"Memory entry number {i}: " + ("important detail " * 15),
                    category="fact",
                    importance=0.5 + (i % 5) * 0.1,
                    pinned=(i < 5),
                )
            store.record_episode(
                "sess-big",
                epoch=4,
                summary="Long episode summary describing many refactors and benchmarks " * 10,
            )

            preamble = store.build_epoch_preamble(max_chars=max_chars, query_hint="detail")
            assert len(preamble) <= max_chars
            assert preamble == store.build_epoch_preamble(max_chars=max_chars, query_hint="detail")


class TestMemoryTools:
    async def test_build_memory_tools_compact_and_deterministic(self) -> None:
        with MemoryStore(":memory:") as store:
            tools_a = build_memory_tools(store)
            tools_b = build_memory_tools(store)

            names = [spec.name for spec, _ in tools_a]
            assert names == ["memory_forget", "memory_save", "memory_search"]

            # Byte-for-byte deterministic OpenAI tool schema serialization
            payload_a = json.dumps([spec.to_openai_tool() for spec, _ in tools_a], sort_keys=True)
            payload_b = json.dumps([spec.to_openai_tool() for spec, _ in tools_b], sort_keys=True)
            assert payload_a == payload_b
            # Ultra-compact schema budget (< 1200 chars for all 3 tools combined)
            assert len(payload_a) < 1200

    async def test_tool_handlers_kwargs_and_dict_calls(self) -> None:
        with MemoryStore(":memory:") as store:
            tool_map = {spec.name: handler for spec, handler in build_memory_tools(store)}

            # Save via kwargs
            save_out = await tool_map["memory_save"](
                content="Gaming PC runs llama-server on LAN port 8080",
                category="network",
                tags=["lan", "llama-server"],
                pinned=True,
            )
            assert "Saved memory #1" in save_out
            assert "(pinned)" in save_out

            # Save via dict argument (with comma-separated tags string quirk from local LLMs)
            save_out_2 = await tool_map["memory_save"](
                {
                    "content": "Favorite editor is Neovim",
                    "category": "preference",
                    "tags": "editor, neovim",
                }
            )
            assert "Saved memory #2" in save_out_2
            saved_2 = store.get(2)
            assert saved_2 is not None
            assert saved_2.tags == ["editor", "neovim"]

            # Search via kwargs
            search_out = await tool_map["memory_search"](query="llama-server LAN", limit=3)
            assert "(#1)" in search_out
            assert "[pinned]" in search_out
            assert "port 8080" in search_out

            # Search with no hits
            empty_out = await tool_map["memory_search"]({"query": "nonexistent_xyz_token"})
            assert "No matching memories found" in empty_out

            # Forget via kwargs and dict
            forget_out = await tool_map["memory_forget"](memory_id=2)
            assert "Deleted memory #2" in forget_out

            forget_missing = await tool_map["memory_forget"]({"memory_id": 2})
            assert "not found" in forget_missing

            # Error handling on invalid inputs
            bad_save = await tool_map["memory_save"](content="   ")
            assert bad_save.startswith("Error:")

            bad_forget = await tool_map["memory_forget"](memory_id="not-an-int")
            assert bad_forget.startswith("Error:")

    def test_sqlite_closed_idempotent(self) -> None:
        store = MemoryStore(":memory:")
        store.close()
        store.close()
        with pytest.raises(sqlite3.ProgrammingError):
            store.stats()
