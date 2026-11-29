"""Antigravity transcript collector (llm_relay.antigravity.ingest) and its store functions.

Everything runs on tmp SQLite files (conftest points LLM_RELAY_DB at a temporary
file) and on synthetic agy homes built under tmp_path: no real conversation, path
or account appears here, and nothing reads ~/.gemini.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone

import pytest

from llm_relay.antigravity import PROVIDER, store
from llm_relay.proxy import db
from llm_relay.proxy.db import get_conn

NUL = chr(0)
REPLACEMENT = chr(0xFFFD)
LONE_SURROGATE = chr(0xD800)


@pytest.fixture(autouse=True)
def _sqlite_only():
    # conftest points LLM_RELAY_DB at a temporary SQLite file; refuse to run against anything else.
    assert not db._USE_PG


@pytest.fixture
def conn(tmp_path):
    connection = get_conn(tmp_path / "ingest.db")
    store.ensure_schema(connection)
    yield connection
    connection.close()


def _rows(connection, table, order="id"):
    return [dict(r) for r in connection.execute("SELECT * FROM {} ORDER BY {}".format(table, order)).fetchall()]


# ── store: time helpers and log_quota(ts=...) ──


class _NotSqlite:
    """Stands in for the PostgreSQL wrapper: store picks the dialect by connection type."""


def test_ts_value_and_ts_epoch_by_dialect(conn):
    assert store.ts_value(conn, 1795934289) == 1795934289.0
    pg = store.ts_value(_NotSqlite(), 1795934289.5)
    assert pg == datetime(2026, 11, 29, 6, 38, 9, 500000, tzinfo=timezone.utc)
    assert store.ts_epoch(pg) == 1795934289.5
    assert store.ts_epoch(12.5) == 12.5 and store.ts_epoch(None) is None


def test_log_quota_takes_the_snapshot_time_and_keeps_now_as_the_default(conn, monkeypatch):
    monkeypatch.setattr(db, "_ts_now", lambda: 999.0)
    assert store.log_quota(conn, provider=PROVIDER, buckets=[{"bucket_id": "a", "remaining_fraction": 0.5}],
                           ts=123.25) == 1
    assert store.log_quota(conn, provider=PROVIDER, buckets=[{"bucket_id": "b", "remaining_fraction": 0.5}]) == 1
    assert [(r["bucket_id"], r["ts"]) for r in _rows(conn, "provider_quota")] == [("a", 123.25), ("b", 999.0)]


# ── store: transcript rows ──


def _step(index, **overrides):
    step = {"step_index": index, "ts": 1000.0 + index, "source": "MODEL", "step_type": "GENERIC",
            "status": "DONE", "model": None, "input_tokens": None, "cache_read": None, "output_tokens": None,
            "content": "c{}".format(index), "thinking": None, "error": None, "tool_calls": None, "media": None,
            "extra": None, "line_sha256": hashlib.sha256(str(index).encode()).hexdigest()}
    step.update(overrides)
    return step


def test_write_transcript_steps_inserts_updates_and_reads_back(conn):
    inserted, updated, failures = store.write_transcript_steps(
        conn, provider=PROVIDER, session_id="s-1", inserts=[_step(0), _step(1, extra={"k": [1]})], updates=[],
        ingested_at=50.0)
    assert (inserted, updated, failures) == (2, 0, [])
    hashes = store.get_transcript_step_hashes(conn, PROVIDER, "s-1")
    assert hashes == {0: (_step(0)["line_sha256"], 1000.0), 1: (_step(1)["line_sha256"], 1001.0)}
    assert store.get_transcript_step_hashes(conn, "other-cli", "s-1") == {}

    changed = _step(1, content="new", line_sha256="f" * 64, tool_calls=[{"name": "t", "args": {}}])
    assert store.write_transcript_steps(conn, provider=PROVIDER, session_id="s-1", inserts=[], updates=[changed],
                                        ingested_at=60.0) == (0, 1, [])
    rows = _rows(conn, "provider_transcript_steps")
    assert len(rows) == 2
    assert (rows[1]["content"], rows[1]["line_sha256"], rows[1]["ingested_at"]) == ("new", "f" * 64, 60.0)
    assert json.loads(rows[1]["tool_calls"]) == [{"name": "t", "args": {}}]
    assert rows[1]["extra"] is None  # an UPDATE rewrites every column
    assert rows[0]["ingested_at"] == 50.0


def test_write_transcript_steps_skips_a_failing_row_and_keeps_the_others(conn):
    store.write_transcript_steps(conn, provider=PROVIDER, session_id="s-1", inserts=[_step(0)], updates=[],
                                 ingested_at=1.0)
    # step 0 again: the unique key rejects it, step 1 still goes in.
    inserted, updated, failures = store.write_transcript_steps(
        conn, provider=PROVIDER, session_id="s-1", inserts=[_step(0), _step(1)], updates=[], ingested_at=2.0)
    assert (inserted, updated) == (1, 0)
    assert failures == [(0, "IntegrityError")]
    assert conn.execute("SELECT count(*) FROM provider_transcript_steps").fetchone()[0] == 2


def test_upsert_transcript_session_creates_then_updates_only_the_given_columns(conn):
    assert store.upsert_transcript_session(conn, provider=PROVIDER, session_id="s-1",
                                           values={"title": "t", "meta_sha256": "m1"}, now=10.0) is True
    row = _rows(conn, "provider_transcript_sessions")[0]
    assert (row["ts"], row["updated_at"], row["steps"], row["file_size"], row["title"]) == (10.0, 10.0, 0, None, "t")
    assert store.upsert_transcript_session(
        conn, provider=PROVIDER, session_id="s-1", now=20.0,
        values={"steps": 3, "first_step_ts": 5.0, "last_step_ts": 7.0, "file_size": 99, "file_mtime_ns": 2 ** 62},
    ) is False
    rows = _rows(conn, "provider_transcript_sessions")
    assert len(rows) == 1
    assert (rows[0]["ts"], rows[0]["updated_at"], rows[0]["title"], rows[0]["steps"]) == (10.0, 20.0, "t", 3)
    assert rows[0]["file_mtime_ns"] == 2 ** 62
    assert store.get_transcript_sessions(conn, PROVIDER) == {"s-1": {
        "session_id": "s-1", "meta_sha256": "m1", "steps": 3, "first_step_ts": 5.0, "last_step_ts": 7.0,
        "file_size": 99, "file_mtime_ns": 2 ** 62}}
    with pytest.raises(ValueError):
        store.upsert_transcript_session(conn, provider=PROVIDER, session_id="s-1", values={"ts": 1}, now=1.0)


def test_transcript_writes_strip_nul_and_lone_surrogates(conn):
    step = _step(0, content="a" + NUL + "b" + LONE_SURROGATE, thinking=LONE_SURROGATE,
                 tool_calls=[{"name": "x" + NUL, "args": {"k" + NUL: "v" + LONE_SURROGATE}}],
                 extra={"note": NUL, "n": float("nan")})
    assert store.write_transcript_steps(conn, provider=PROVIDER, session_id="s" + NUL, inserts=[step], updates=[],
                                        ingested_at=1.0)[2] == []
    row = _rows(conn, "provider_transcript_steps")[0]
    assert row["session_id"] == "s" + REPLACEMENT
    assert row["content"] == "a" + REPLACEMENT + "b" + REPLACEMENT and row["thinking"] == REPLACEMENT
    assert json.loads(row["tool_calls"]) == [
        {"name": "x" + REPLACEMENT, "args": {"k" + REPLACEMENT: "v" + REPLACEMENT}}]
    assert json.loads(row["extra"]) == {"note": REPLACEMENT, "n": "NaN"}
    store.upsert_transcript_session(conn, provider=PROVIDER, session_id="s" + NUL, values={"title": NUL}, now=1.0)
    assert _rows(conn, "provider_transcript_sessions")[0]["title"] == REPLACEMENT
