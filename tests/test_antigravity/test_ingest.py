"""Antigravity transcript collector (llm_relay.antigravity.ingest) and its store functions.

Everything runs on tmp SQLite files (conftest points LLM_RELAY_DB at a temporary
file) and on synthetic agy homes built under tmp_path: no real conversation, path
or account appears here, and nothing reads ~/.gemini.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import struct
import tempfile
import time
from datetime import datetime, timezone

import pytest

from llm_relay.antigravity import PROVIDER, ingest, store
from llm_relay.proxy import db
from llm_relay.proxy.db import get_conn

NUL = chr(0)
REPLACEMENT = chr(0xFFFD)
LONE_SURROGATE = chr(0xD800)


@pytest.fixture(autouse=True)
def _sqlite_only():
    # conftest points LLM_RELAY_DB at a temporary SQLite file; refuse to run against anything else.
    assert not db._USE_PG


@pytest.fixture(autouse=True)
def _fresh_warning_memory():
    # The once-an-hour WARNING memory lives for the process; each test starts without it.
    ingest._last_warned.clear()
    yield
    ingest._last_warned.clear()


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


# ── Synthetic agy home ──

SID_A = "0000000a-0000-4000-8000-00000000000a"
SID_B = "0000000b-0000-4000-8000-00000000000b"
SID_SUB = "0000000c-0000-4000-8000-00000000000c"
T0 = "2026-11-29T05:54:09Z"
T0_EPOCH = datetime(2026, 11, 29, 5, 54, 9, tzinfo=timezone.utc).timestamp()
# Fresh mtimes (now and later): a file the tests write is one agy is still writing, so an unfinished
# last line waits (TAIL_GRACE_SECONDS); the tests that need a settled file move its mtime back.
_MTIME = [time.time_ns()]


def _line(**obj):
    return json.dumps(obj, ensure_ascii=False).encode("utf-8")


def _base(index, step_type, source="MODEL", status="DONE", created_at=T0, **rest):
    return dict(step_index=index, source=source, type=step_type, status=status, created_at=created_at, **rest)


SIX_TYPES = [
    _line(**_base(0, "USER_INPUT", source="USER_EXPLICIT", content="합성 질문 하나")),
    _line(**_base(1, "PLANNER_RESPONSE", model="gemini-test-high", input_tokens=1200, cache_read_tokens=800,
                  output_tokens=95, thinking="합성 사고 요약", content="합성 답",
                  tool_calls=[{"name": "read_file", "args": {"path": "/synthetic/a.txt"}}])),
    _line(**_base(2, "GENERIC", content="합성 도구 결과",
                  media=[{"mime_type": "image/png", "uri": "file:///synthetic/shot.png"}])),
    _line(**_base(3, "SYSTEM_MESSAGE", source="SYSTEM", content="합성 시스템 메시지")),
    _line(**_base(4, "CHECKPOINT", source="SYSTEM_SDK", input_tokens=5000, cache_read_tokens=0, output_tokens=300,
                  content="합성 압축 요약")),
    _line(**_base(5, "ERROR_MESSAGE", status="ERROR", error="합성 오류")),
]


def _transcript_path(root, session_id):
    return root / "brain" / session_id / ".system_generated" / "logs" / "transcript_full.jsonl"


def _write_transcript(root, session_id, lines, tail=b"\n"):
    """Write the file and give it a fresh mtime_ns (a rewrite of the same size must not look unchanged)."""
    path = _transcript_path(root, session_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\n".join(lines) + tail if lines else tail)
    _MTIME[0] += 10 ** 9
    os.utime(path, ns=(_MTIME[0], _MTIME[0]))
    return path


@pytest.fixture
def home(tmp_path):
    root = tmp_path / "agy-home"
    (root / "brain").mkdir(parents=True)
    return root


def _pass(connection, root, **kwargs):
    kwargs.setdefault("summaries", False)
    kwargs.setdefault("quota", False)
    return ingest.run_pass(connection, root, **kwargs)


def _steps(connection, session_id=SID_A):
    return {r["step_index"]: r for r in _rows(connection, "provider_transcript_steps", "step_index")
            if r["session_id"] == session_id}


def _write_count(counters):
    return sum(counters[name] for name in ingest.WRITE_COUNTERS)


# ── Parsing and column mapping ──


def test_six_step_types_map_to_their_columns(conn, home):
    _write_transcript(home, SID_A, SIX_TYPES)
    counters = _pass(conn, home)
    assert (counters["files"], counters["files_read"], counters["steps_inserted"], counters["sessions_written"]) == (
        1, 1, 6, 1)
    assert counters["bad_lines"] == counters["unknown_types"] == counters["unknown_keys"] == counters["errors"] == 0
    rows = _steps(conn)
    assert [rows[i]["step_type"] for i in range(6)] == [
        "USER_INPUT", "PLANNER_RESPONSE", "GENERIC", "SYSTEM_MESSAGE", "CHECKPOINT", "ERROR_MESSAGE"]
    assert all(r["provider"] == PROVIDER and r["ts"] == T0_EPOCH and r["extra"] is None for r in rows.values())
    assert (rows[0]["source"], rows[0]["status"], rows[0]["content"]) == ("USER_EXPLICIT", "DONE", "합성 질문 하나")
    planner = rows[1]
    assert (planner["model"], planner["input_tokens"], planner["cache_read"], planner["output_tokens"]) == (
        "gemini-test-high", 1200, 800, 95)
    assert (planner["thinking"], planner["content"]) == ("합성 사고 요약", "합성 답")
    assert json.loads(planner["tool_calls"]) == [{"name": "read_file", "args": {"path": "/synthetic/a.txt"}}]
    assert json.loads(rows[2]["media"]) == [{"mime_type": "image/png", "uri": "file:///synthetic/shot.png"}]
    assert rows[3]["source"] == "SYSTEM" and rows[4]["source"] == "SYSTEM_SDK"
    assert (rows[4]["model"], rows[4]["input_tokens"], rows[4]["output_tokens"]) == (None, 5000, 300)
    assert (rows[5]["status"], rows[5]["error"], rows[5]["content"]) == ("ERROR", "합성 오류", None)
    raw_lines = SIX_TYPES
    assert [rows[i]["line_sha256"] for i in range(6)] == [hashlib.sha256(raw).hexdigest() for raw in raw_lines]
    session = _rows(conn, "provider_transcript_sessions")[0]
    stat = _transcript_path(home, SID_A).stat()
    assert (session["session_id"], session["steps"], session["first_step_ts"], session["last_step_ts"]) == (
        SID_A, 6, T0_EPOCH, T0_EPOCH)
    assert (session["file_size"], session["file_mtime_ns"]) == (stat.st_size, stat.st_mtime_ns)
    assert session["title"] is None and session["meta_sha256"] is None  # no summaries in this pass


def test_unknown_keys_and_types_are_stored_in_extra_and_counted(conn, home):
    _write_transcript(home, SID_A, [
        _line(**_base(0, "PLANNER_RESPONSE", future_field={"x": [1, 2]}, other="v")),
        _line(**_base(1, "NEW_KIND_OF_STEP", content="합성")),
        _line(**_base(2, "GENERIC", content=["not", "a", "string"], input_tokens="12")),
        _line(**_base(3, "GENERIC", created_at="yesterday-ish")),
    ])
    counters = _pass(conn, home)
    assert (counters["unknown_keys"], counters["unknown_types"], counters["steps_inserted"]) == (4, 1, 4)
    rows = _steps(conn)
    assert json.loads(rows[0]["extra"]) == {"future_field": {"x": [1, 2]}, "other": "v"}
    assert rows[1]["step_type"] == "NEW_KIND_OF_STEP" and rows[1]["extra"] is None
    # A known key with a value of the wrong type goes to extra too; the column stays NULL.
    assert (rows[2]["content"], rows[2]["input_tokens"]) == (None, None)
    assert json.loads(rows[2]["extra"]) == {"content": ["not", "a", "string"], "input_tokens": "12"}
    # An unreadable created_at: ts = collection time, the original text is kept.
    assert json.loads(rows[3]["extra"]) == {"created_at_raw": "yesterday-ish"}
    assert abs(rows[3]["ts"] - time.time()) < 60


def test_steps_without_token_keys_store_null_not_zero(conn, home):
    _write_transcript(home, SID_A, SIX_TYPES)
    _pass(conn, home)
    rows = _steps(conn)
    for index in (0, 2, 3, 5):
        assert (rows[index]["input_tokens"], rows[index]["cache_read"], rows[index]["output_tokens"]) == (
            None, None, None), index
    assert rows[4]["cache_read"] == 0  # a real zero stays a zero
    total = conn.execute("SELECT count(input_tokens), sum(output_tokens) FROM provider_transcript_steps").fetchone()
    assert tuple(total) == (2, 395)


def test_bad_lines_duplicates_and_blank_lines(conn, home):
    _write_transcript(home, SID_A, [
        SIX_TYPES[0], b"", b"   ", b"{not json", b"[1, 2]", _line(step_index="3", type="GENERIC"),
        _line(step_index=True, type="GENERIC"), _line(step_index=1.0, type="GENERIC"), b"\xff\xfe",
        _line(**_base(1, "GENERIC", content="first")), _line(**_base(1, "GENERIC", content="second")),
    ])
    counters = _pass(conn, home)
    assert (counters["bad_lines"], counters["dup_steps"], counters["steps_inserted"], counters["errors"]) == (
        6, 1, 2, 0)
    assert _steps(conn)[1]["content"] == "second"  # the later line wins


def test_parse_created_at_variants():
    assert ingest.parse_created_at(T0) == T0_EPOCH
    assert ingest.parse_created_at("2026-11-29T05:54:09.250Z") == T0_EPOCH + 0.25
    assert ingest.parse_created_at("2026-11-29T05:54:09.123456789Z") == pytest.approx(T0_EPOCH + 0.123456789)
    assert ingest.parse_created_at("2026-11-29T14:54:09+09:00") == T0_EPOCH
    assert ingest.parse_created_at("2026-11-29T00:54:09-0500") == T0_EPOCH
    assert ingest.parse_created_at("2026-11-29T05:54:09") == T0_EPOCH  # no offset = UTC
    for bad in (None, 17, "", "2026-13-01T00:00:00Z", "2026-11-29 05:54:09Z", "now"):
        assert ingest.parse_created_at(bad) is None, bad


def test_parse_transcript_never_raises_and_reports_a_partial_tail():
    result = ingest.parse_transcript(b"\n".join(SIX_TYPES[:2]) + b"\n" + SIX_TYPES[2][:10], now=1.0)
    assert sorted(result["steps"]) == [0, 1] and result["partial_tail"] is True and result["bad_lines"] == 0
    assert ingest.parse_transcript(b"")["steps"] == {}
    deep = b"[" * 100000 + b"]" * 100000
    assert ingest.parse_transcript(deep + b"\n")["bad_lines"] == 1


# ── Incremental passes ──


def test_partial_last_line_is_skipped_until_its_newline_arrives(conn, home):
    path = _write_transcript(home, SID_A, SIX_TYPES[:2] + [SIX_TYPES[2][:15]], tail=b"")
    first = _pass(conn, home)
    assert (first["steps_inserted"], first["partial_tail"], first["bad_lines"], first["errors"]) == (2, 1, 0, 0)
    session = _rows(conn, "provider_transcript_sessions")[0]
    assert (session["steps"], session["file_size"], session["file_mtime_ns"]) == (2, None, None)  # cursor kept

    again = _pass(conn, home)  # still being written: read again, nothing new
    assert (again["files_read"], again["partial_tail"], _write_count(again)) == (1, 1, 0)

    _write_transcript(home, SID_A, SIX_TYPES[:3])  # the line is complete now
    done = _pass(conn, home)
    assert (done["steps_inserted"], done["partial_tail"]) == (1, 0)
    session = _rows(conn, "provider_transcript_sessions")[0]
    assert (session["steps"], session["file_size"]) == (3, path.stat().st_size)
    assert sorted(_steps(conn)) == [0, 1, 2]


def test_second_pass_on_the_same_input_writes_nothing_and_reads_no_file(conn, home, monkeypatch):
    _write_transcript(home, SID_A, SIX_TYPES)
    _write_transcript(home, SID_B, SIX_TYPES[:2])
    assert _pass(conn, home)["steps_inserted"] == 8
    before = (_rows(conn, "provider_transcript_steps"), _rows(conn, "provider_transcript_sessions"))
    reads = []
    monkeypatch.setattr(ingest, "_read_bytes", lambda path: reads.append(path) or b"")
    second = _pass(conn, home)
    assert reads == []
    assert (second["files"], second["files_read"], second["files_changed"], _write_count(second)) == (2, 0, 0, 0)
    assert (_rows(conn, "provider_transcript_steps"), _rows(conn, "provider_transcript_sessions")) == before


def test_a_changed_line_updates_its_row_in_place(conn, home):
    _write_transcript(home, SID_A, SIX_TYPES)
    _pass(conn, home)
    before = _steps(conn)
    changed = list(SIX_TYPES)
    changed[1] = _line(**_base(1, "PLANNER_RESPONSE", status="DONE", model="gemini-test-high", input_tokens=1200,
                               cache_read_tokens=800, output_tokens=120, content="고친 합성 답"))
    _write_transcript(home, SID_A, changed)
    counters = _pass(conn, home)
    assert (counters["steps_inserted"], counters["steps_updated"], counters["files_changed"]) == (0, 1, 1)
    after = _steps(conn)
    assert len(after) == 6 and after[1]["id"] == before[1]["id"]
    assert (after[1]["content"], after[1]["output_tokens"], after[1]["tool_calls"], after[1]["thinking"]) == (
        "고친 합성 답", 120, None, None)
    assert after[1]["line_sha256"] == hashlib.sha256(changed[1]).hexdigest()
    assert after[1]["ingested_at"] >= before[1]["ingested_at"]
    assert {i: after[i] for i in after if i != 1} == {i: before[i] for i in before if i != 1}


def test_full_reads_every_file_again_without_writing(conn, home):
    _write_transcript(home, SID_A, SIX_TYPES)
    _write_transcript(home, SID_B, SIX_TYPES[:3])
    _pass(conn, home)
    before = (_rows(conn, "provider_transcript_steps"), _rows(conn, "provider_transcript_sessions"))
    counters = _pass(conn, home, full=True)
    assert (counters["files_read"], counters["files_changed"], _write_count(counters)) == (2, 0, 0)
    assert (_rows(conn, "provider_transcript_steps"), _rows(conn, "provider_transcript_sessions")) == before


def test_steps_gone_from_the_file_are_kept_and_counted(conn, home, caplog):
    _write_transcript(home, SID_A, SIX_TYPES)
    _pass(conn, home)
    _write_transcript(home, SID_A, SIX_TYPES[:2] + SIX_TYPES[3:4])  # steps 2, 4 and 5 gone
    with caplog.at_level("WARNING", logger="llm-relay.agy-ingest"):
        counters = _pass(conn, home)
    assert (counters["missing_in_file"], _write_count(counters) - counters["sessions_written"]) == (3, 0)
    assert sorted(_steps(conn)) == [0, 1, 2, 3, 4, 5]
    assert _rows(conn, "provider_transcript_sessions")[0]["steps"] == 6  # every stored row of the conversation
    assert [r.getMessage() for r in caplog.records] == [
        "session {}: 3 stored steps are not in the transcript (kept)".format(SID_A)]


def test_session_filter_and_first_last_step_ts(conn, home):
    _write_transcript(home, SID_A, [_line(**_base(0, "USER_INPUT", created_at="2026-11-29T01:00:00Z")),
                                    _line(**_base(7, "GENERIC", created_at="2026-11-29T03:00:00Z"))])
    _write_transcript(home, SID_B, SIX_TYPES)
    counters = _pass(conn, home, sessions=[SID_A])
    assert (counters["files"], counters["steps_inserted"]) == (1, 2)
    session = _rows(conn, "provider_transcript_sessions")[0]
    assert session["session_id"] == SID_A
    assert session["last_step_ts"] - session["first_step_ts"] == 7200
    assert _steps(conn, SID_B) == {}


def test_bodies_with_nul_lone_surrogates_and_invalid_utf8_are_stored(conn, home):
    line = json.dumps({"step_index": 0, "source": "MODEL", "type": "PLANNER_RESPONSE", "status": "DONE",
                       "created_at": T0, "content": "a" + NUL + "b", "thinking": "c" + LONE_SURROGATE,
                       "tool_calls": [{"name": "t", "args": {"q" + NUL: LONE_SURROGATE}}],
                       "odd" + NUL: 1}).encode("ascii")
    assert b"\\u0000" in line and b"\\ud800" in line
    raw_bytes = _line(**_base(1, "GENERIC", content="x")).replace(b'"x"', b'"x\xff"')
    _write_transcript(home, SID_A, [line, raw_bytes])
    counters = _pass(conn, home)
    assert (counters["steps_inserted"], counters["errors"], counters["bad_lines"]) == (2, 0, 0)
    rows = _steps(conn)
    assert rows[0]["content"] == "a" + REPLACEMENT + "b" and rows[0]["thinking"] == "c" + REPLACEMENT
    assert json.loads(rows[0]["tool_calls"]) == [{"name": "t", "args": {"q" + REPLACEMENT: REPLACEMENT}}]
    assert json.loads(rows[0]["extra"]) == {"odd" + REPLACEMENT: 1}
    assert rows[1]["content"] == "x" + REPLACEMENT
    assert rows[1]["line_sha256"] == hashlib.sha256(raw_bytes).hexdigest()  # of the bytes as they are


def test_dry_run_counts_what_it_would_write_and_writes_nothing(conn, home, tmp_path):
    _write_transcript(home, SID_A, SIX_TYPES)
    _make_summaries(home, [_summary_row(SID_A), _summary_row(SID_B)])
    snapshot = _write_snapshot(tmp_path, ts=1795900000.0)
    counters = ingest.run_pass(conn, home, dry_run=True, quota_path=snapshot)
    assert (counters["steps_inserted"], counters["sessions_written"], counters["quota_rows"]) == (6, 2, 3)
    for table in store.TRANSCRIPT_TABLES + ("provider_quota",):
        assert conn.execute("SELECT count(*) FROM {}".format(table)).fetchone()[0] == 0, table
    real = ingest.run_pass(conn, home, quota_path=snapshot)
    assert {k: real[k] for k in ingest.WRITE_COUNTERS} == {k: counters[k] for k in ingest.WRITE_COUNTERS}


def test_a_failing_row_keeps_the_cursor_and_does_not_stop_other_files(conn, home, monkeypatch, caplog):
    _write_transcript(home, SID_A, SIX_TYPES)
    _write_transcript(home, SID_B, SIX_TYPES[:2])
    original = store.write_transcript_steps

    def flaky(connection, **kwargs):
        if kwargs["session_id"] == SID_A:
            inserted, updated, _ = original(connection, **dict(kwargs, inserts=kwargs["inserts"][:-1]))
            return inserted, updated, [(5, "DataError")]
        return original(connection, **kwargs)

    monkeypatch.setattr(store, "write_transcript_steps", flaky)
    with caplog.at_level("WARNING", logger="llm-relay.agy-ingest"):
        counters = _pass(conn, home)
    assert (counters["errors"], counters["steps_inserted"]) == (1, 7)
    sessions = {r["session_id"]: r for r in _rows(conn, "provider_transcript_sessions")}
    # The failed file has no cursor, but its row counts the five steps that did go in.
    assert (sessions[SID_A]["steps"], sessions[SID_A]["file_size"], sessions[SID_A]["file_mtime_ns"]) == (
        5, None, None)
    assert sessions[SID_B]["file_size"] == _transcript_path(home, SID_B).stat().st_size
    assert "first: step 5, DataError" in caplog.records[0].getMessage()
    assert "합성" not in caplog.text  # never a body in the log

    monkeypatch.setattr(store, "write_transcript_steps", original)
    retry = _pass(conn, home)
    assert (retry["files_read"], retry["steps_inserted"], retry["errors"]) == (1, 1, 0)
    assert len(_steps(conn)) == 6


def test_values_postgres_would_refuse_are_filtered_while_parsing(conn, home):
    _write_transcript(home, SID_A, [
        _line(**_base(-1, "GENERIC")), _line(**_base(2 ** 31, "GENERIC")),  # bad lines: no row could take them
        _line(**_base(0, "GENERIC")), _line(**_base(ingest.INT32_MAX, "GENERIC")),
        _line(**_base(1, "PLANNER_RESPONSE", input_tokens=2 ** 31, cache_read_tokens=-5,
                      output_tokens=ingest.INT32_MAX)),
        _line(**_base(2, "GENERIC", created_at="1969-12-31T23:59:59Z")),
        _line(**_base(3, "GENERIC", created_at="9999-12-31T23:00:00-05:00")),  # year 10000 in UTC
    ])
    counters = _pass(conn, home)
    assert (counters["bad_lines"], counters["steps_inserted"], counters["unknown_keys"], counters["errors"]) == (
        2, 5, 2, 0)
    rows = _steps(conn)
    assert sorted(rows) == [0, 1, 2, 3, ingest.INT32_MAX]
    assert (rows[1]["input_tokens"], rows[1]["cache_read"], rows[1]["output_tokens"]) == (None, None, ingest.INT32_MAX)
    assert json.loads(rows[1]["extra"]) == {"input_tokens": 2 ** 31, "cache_read_tokens": -5}
    for index, raw in ((2, "1969-12-31T23:59:59Z"), (3, "9999-12-31T23:00:00-05:00")):
        assert json.loads(rows[index]["extra"]) == {"created_at_raw": raw}
        assert abs(rows[index]["ts"] - time.time()) < 60  # collection time


def test_parse_created_at_keeps_to_1970_through_9999():
    assert ingest.parse_created_at("1970-01-01T00:00:00Z") == 0.0
    assert ingest.parse_created_at("1970-01-01T08:59:59+09:00") is None  # 1969 in UTC
    assert ingest.parse_created_at("9999-12-31T23:59:59Z") == datetime(
        9999, 12, 31, 23, 59, 59, tzinfo=timezone.utc).timestamp()
    assert ingest.parse_created_at("9999-12-31T23:59:59.5Z") is None
    assert ingest.parse_created_at("0001-01-01T00:00:00Z") is None


def test_a_failed_update_keeps_the_stored_ts_in_the_conversation_row(conn, home, monkeypatch):
    _write_transcript(home, SID_A, [_line(**_base(0, "GENERIC", created_at="2026-11-29T01:00:00Z")),
                                    _line(**_base(1, "GENERIC", created_at="2026-11-29T02:00:00Z"))])
    _pass(conn, home)
    _write_transcript(home, SID_A, [_line(**_base(0, "GENERIC", created_at="2026-11-29T01:00:00Z")),
                                    _line(**_base(1, "GENERIC", created_at="2026-11-29T05:00:00Z")),
                                    _line(**_base(2, "GENERIC", created_at="2026-11-29T03:00:00Z"))])
    original = store.write_transcript_steps

    def update_fails(connection, **kwargs):
        inserted, _, _ = original(connection, **dict(kwargs, updates=[]))
        return inserted, 0, [(step["step_index"], "DataError") for step in kwargs["updates"]]

    monkeypatch.setattr(store, "write_transcript_steps", update_fails)
    counters = _pass(conn, home)
    assert (counters["errors"], counters["steps_inserted"], counters["steps_updated"]) == (1, 1, 0)
    session = _rows(conn, "provider_transcript_sessions")[0]
    hour = 3600.0
    assert session["steps"] == 3 and session["last_step_ts"] - session["first_step_ts"] == 2 * hour  # not 4 h
    assert session["file_size"] != _transcript_path(home, SID_A).stat().st_size  # the old cursor stays


def test_the_same_write_failure_is_logged_once_then_hourly(conn, home, monkeypatch, caplog):
    _write_transcript(home, SID_A, SIX_TYPES)
    monkeypatch.setattr(store, "write_transcript_steps",
                        lambda connection, **kwargs: (0, 0, [(0, "DataError")]))
    clock = iter([100.0, 130.0, 100.0 + 3599, 100.0 + 3600, 100.0 + 3630])
    monkeypatch.setattr(ingest, "_monotonic", lambda: next(clock))
    with caplog.at_level("WARNING", logger="llm-relay.agy-ingest"):
        for _ in range(5):
            assert _pass(conn, home)["errors"] == 1  # every pass retries and counts
    assert [r.getMessage() for r in caplog.records] == [
        "session {}: 1 of 6 step writes failed (first: step 0, DataError)".format(SID_A)] * 2


def _settle(path, seconds):
    """Make the file look untouched for ``seconds``."""
    mtime = time.time_ns() - int(seconds * 10 ** 9)
    os.utime(path, ns=(mtime, mtime))


def test_a_settled_unfinished_last_line_that_is_whole_json_is_loaded(conn, home):
    path = _write_transcript(home, SID_A, SIX_TYPES[:3], tail=b"")  # the last line lacks only its newline
    fresh = _pass(conn, home)
    assert (fresh["steps_inserted"], fresh["partial_tail"]) == (2, 1)  # still being written: waits
    _settle(path, ingest.TAIL_GRACE_SECONDS - 20)
    assert _pass(conn, home)["partial_tail"] == 1  # 100 s: still waits
    _settle(path, ingest.TAIL_GRACE_SECONDS + 1)
    settled = _pass(conn, home)
    assert (settled["steps_inserted"], settled["partial_tail"], settled["bad_lines"]) == (1, 0, 0)
    session = _rows(conn, "provider_transcript_sessions")[0]
    assert (session["steps"], session["file_size"]) == (3, path.stat().st_size)  # the cursor moved
    assert _steps(conn)[2]["line_sha256"] == hashlib.sha256(SIX_TYPES[2]).hexdigest()
    assert _write_count(_pass(conn, home)) == 0
    # agy adds the newline after all: the same line, nothing to write.
    path.write_bytes(path.read_bytes() + b"\n")
    again = _pass(conn, home)
    assert (again["files_read"], again["steps_inserted"], again["steps_updated"]) == (1, 0, 0)


def test_a_settled_unfinished_last_line_that_is_not_json_is_a_bad_line(conn, home):
    path = _write_transcript(home, SID_A, SIX_TYPES[:2] + [SIX_TYPES[2][:20]], tail=b"")
    _settle(path, ingest.TAIL_GRACE_SECONDS + 60)
    counters = _pass(conn, home)
    assert (counters["steps_inserted"], counters["bad_lines"], counters["partial_tail"]) == (2, 1, 0)
    assert _rows(conn, "provider_transcript_sessions")[0]["file_size"] == path.stat().st_size
    assert _pass(conn, home)["files_read"] == 0  # the cursor moved on
    _write_transcript(home, SID_A, SIX_TYPES[:3])  # the file changes later: read again
    assert _pass(conn, home)["steps_inserted"] == 1


# ── conversation_summaries.db ──

SUMMARY_COLUMNS = ("conversation_id", "title", "preview", "step_count", "last_modified_time", "workspace_uris",
                   "status", "source", "project_id", "agent_name", "parent_conversation_id", "nesting_depth",
                   "last_user_input_time", "raw_summary")


def _summary_row(session_id, **overrides):
    row = {"conversation_id": session_id, "title": "합성 제목", "preview": "합성 미리보기", "step_count": 6,
           "last_modified_time": "2026-11-29T06:00:00Z", "workspace_uris": "file:///synthetic/ws",
           "status": "IDLE", "source": "CLI", "project_id": "p", "agent_name": "default",
           "parent_conversation_id": "", "nesting_depth": 0, "last_user_input_time": "2026-11-29T05:59:00Z",
           "raw_summary": b"\x00\x01"}
    row.update(overrides)
    return row


def _make_summaries(root, rows, columns=SUMMARY_COLUMNS):
    path = root / ingest.SUMMARIES_DB
    connection = sqlite3.connect(str(path))
    try:
        connection.execute("CREATE TABLE conversation_summaries ({})".format(", ".join(columns)))
        for row in rows:
            connection.execute("INSERT INTO conversation_summaries VALUES ({})".format(", ".join("?" * len(columns))),
                               tuple(row.get(c) for c in columns))
        connection.commit()
    finally:
        connection.close()
    return path


def test_summaries_fill_the_conversation_rows_including_the_parent(conn, home):
    _write_transcript(home, SID_A, SIX_TYPES)
    _make_summaries(home, [_summary_row(SID_A),
                           _summary_row(SID_SUB, title="하위", parent_conversation_id=SID_A, nesting_depth=1,
                                        agent_name="sub-agent", step_count=0)])
    counters = _pass(conn, home, summaries=True)
    assert (counters["summaries_error"], counters["sessions_written"]) == (0, 2)
    sessions = {r["session_id"]: r for r in _rows(conn, "provider_transcript_sessions")}
    top, sub = sessions[SID_A], sessions[SID_SUB]
    assert (top["parent_session_id"], top["nesting_depth"], top["summary_step_count"], top["steps"]) == (None, 0, 6, 6)
    assert (top["title"], top["preview"], top["workspace_uris"], top["status"], top["conv_source"]) == (
        "합성 제목", "합성 미리보기", "file:///synthetic/ws", "IDLE", "CLI")
    assert (top["last_modified_time"], top["last_user_input_time"], top["agent_name"]) == (
        "2026-11-29T06:00:00Z", "2026-11-29T05:59:00Z", "default")
    assert top["meta_sha256"] == ingest.meta_sha256(ingest.summary_meta(_summary_row(SID_A)))
    # A conversation without a transcript still gets its row.
    assert (sub["parent_session_id"], sub["nesting_depth"], sub["agent_name"], sub["title"]) == (
        SID_A, 1, "sub-agent", "하위")
    assert (sub["steps"], sub["file_size"], sub["file_mtime_ns"], sub["first_step_ts"]) == (0, None, None, None)

    assert _write_count(_pass(conn, home, summaries=True)) == 0  # same metadata: nothing written
    connection = sqlite3.connect(str(home / ingest.SUMMARIES_DB))
    connection.execute("UPDATE conversation_summaries SET title = ? WHERE conversation_id = ?", ("새 제목", SID_SUB))
    connection.commit()
    connection.close()
    changed = _pass(conn, home, summaries=True, sessions=[SID_SUB, SID_A])
    assert (changed["sessions_written"], _rows(conn, "provider_transcript_sessions")[1]["title"]) == (1, "새 제목")


def test_summaries_missing_broken_or_reshaped_do_not_stop_the_steps(conn, home, caplog):
    _write_transcript(home, SID_A, SIX_TYPES)
    with caplog.at_level("WARNING", logger="llm-relay.agy-ingest"):
        missing = _pass(conn, home, summaries=True)
    assert (missing["summaries_error"], missing["steps_inserted"], missing["errors"]) == (1, 6, 0)
    assert "conversation_summaries.db not read (missing)" in caplog.text

    (home / ingest.SUMMARIES_DB).write_bytes(b"this is not a SQLite database at all" * 100)
    _write_transcript(home, SID_B, SIX_TYPES[:1])
    broken = _pass(conn, home, summaries=True)
    assert (broken["summaries_error"], broken["steps_inserted"], broken["errors"]) == (1, 1, 0)


def test_summaries_without_the_expected_columns(conn, home):
    _make_summaries(home, [{"id": SID_A}], columns=("id",))
    assert _pass(conn, home, summaries=True)["summaries_error"] == 1
    other = home.parent / "other-home"
    (other / "brain").mkdir(parents=True)
    _make_summaries(other, [{"conversation_id": SID_A}], columns=("conversation_id",))
    counters = _pass(conn, other, summaries=True)
    assert (counters["summaries_error"], counters["sessions_written"]) == (0, 1)
    row = _rows(conn, "provider_transcript_sessions")[0]
    assert all(row[f] is None for f in store.TRANSCRIPT_SESSION_META_FIELDS)


def _names(directory):
    return sorted(os.listdir(str(directory)))


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


@pytest.fixture
def private_tmp(tmp_path, monkeypatch):
    """Where tempfile.mkdtemp puts the collector's copy, so a test can see that nothing is left there."""
    base = tmp_path / "private-tmp"
    base.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(base))
    return base


@pytest.fixture
def connect_spy(monkeypatch):
    targets = []
    real_connect = sqlite3.connect

    def spy(target, *args, **kwargs):
        targets.append(str(target))
        return real_connect(target, *args, **kwargs)

    monkeypatch.setattr(ingest.sqlite3, "connect", spy)
    return targets


def _make_wal_summaries(root, session_ids):
    """A WAL-mode conversation list closed cleanly: SQLite removes -wal and -shm on the last close."""
    path = root / ingest.SUMMARIES_DB
    connection = sqlite3.connect(str(path))
    assert connection.execute("PRAGMA journal_mode=WAL").fetchone()[0] == "wal"
    connection.execute("CREATE TABLE conversation_summaries (conversation_id, title, parent_conversation_id)")
    connection.executemany("INSERT INTO conversation_summaries VALUES (?, ?, ?)",
                           [(sid, "합성", "") for sid in session_ids])
    connection.commit()
    connection.close()
    return path


def test_summaries_copy_leaves_no_wal_or_shm_in_the_agy_folder(home, private_tmp, connect_spy):
    path = _make_wal_summaries(home, [SID_A])
    before = _names(home)
    assert before == ["brain", ingest.SUMMARIES_DB]  # clean close: no -wal / -shm
    del connect_spy[:]  # sqlite3.connect is patched module-wide: drop the fixture's own calls
    rows, reason = ingest.read_summaries(path)
    assert reason is None and [r["conversation_id"] for r in rows] == [SID_A]
    assert _names(home) == before
    assert connect_spy and not [t for t in connect_spy if t.startswith(str(home))]  # only the copy is opened
    assert _names(private_tmp) == []  # the temporary directory is gone


def test_summaries_rows_only_in_the_wal_of_an_open_writer_are_read(home, private_tmp, connect_spy):
    path = _make_wal_summaries(home, [SID_A])
    writer = sqlite3.connect(str(path))  # agy, running: its last commit is still in the -wal
    try:
        writer.execute("PRAGMA wal_autocheckpoint=0")
        writer.execute("INSERT INTO conversation_summaries VALUES (?, ?, ?)", (SID_SUB, "하위", SID_A))
        writer.commit()
        before = _names(home)
        assert before == ["brain", ingest.SUMMARIES_DB, ingest.SUMMARIES_DB + "-shm", ingest.SUMMARIES_DB + "-wal"]
        wal = home / (ingest.SUMMARIES_DB + "-wal")
        digests = (_digest(path), _digest(wal))
        assert wal.stat().st_size > 0
        del connect_spy[:]
        rows, reason = ingest.read_summaries(path)
        assert reason is None
        assert {r["conversation_id"]: r["parent_conversation_id"] for r in rows} == {SID_A: "", SID_SUB: SID_A}
        assert _names(home) == before and (_digest(path), _digest(wal)) == digests
        assert not [t for t in connect_spy if t.startswith(str(home))]
        # The writer is not blocked by the reader: it can still commit and checkpoint.
        writer.execute("INSERT INTO conversation_summaries VALUES (?, ?, ?)", (SID_B, "b", ""))
        writer.commit()
        assert writer.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0] == 0
    finally:
        writer.close()
    assert _names(private_tmp) == []


def test_summaries_temporary_directory_is_removed_after_a_failure_too(home, private_tmp):
    (home / ingest.SUMMARIES_DB).write_bytes(b"torn copy, not a database" * 200)
    rows, reason = ingest.read_summaries(home / ingest.SUMMARIES_DB)
    assert rows is None and reason == "DatabaseError"
    assert _names(private_tmp) == []
    assert ingest.read_summaries(home / "nowhere.db") == (None, "missing")


def test_summaries_over_the_size_limit_are_not_copied(home, private_tmp, monkeypatch):
    path = _make_summaries(home, [_summary_row(SID_A)])
    monkeypatch.setattr(ingest, "SUMMARIES_MAX_BYTES", path.stat().st_size - 1)
    copies = []
    monkeypatch.setattr(ingest, "_copy_file", lambda *a: copies.append(a))
    assert ingest.read_summaries(path) == (None, "too large")
    assert copies == [] and _names(private_tmp) == []
    assert ingest.SUMMARIES_MAX_BYTES < 256 * 1024 * 1024
    monkeypatch.undo()
    assert ingest.SUMMARIES_MAX_BYTES == 256 * 1024 * 1024


def test_summaries_state_skips_an_unchanged_list_between_watch_passes(conn, home, monkeypatch):
    path = _make_summaries(home, [_summary_row(SID_A)])
    copies = []
    real_copy = ingest._copy_file
    monkeypatch.setattr(ingest, "_copy_file", lambda src, dst: copies.append(src) or real_copy(src, dst))
    state = {}
    first = _pass(conn, home, summaries=True, state=state)
    assert (first["sessions_written"], first["summaries_skipped"], len(copies)) == (1, 0, 1)
    second = _pass(conn, home, summaries=True, state=state)
    assert (second["summaries_skipped"], _write_count(second), len(copies)) == (1, 0, 1)  # not copied again
    assert _pass(conn, home, summaries=True, state=state, full=True)["summaries_skipped"] == 0  # --full reads
    assert _pass(conn, home, summaries=True)["summaries_skipped"] == 0  # no state: every pass reads
    copied = len(copies)

    connection = sqlite3.connect(str(path))
    connection.execute("UPDATE conversation_summaries SET title = ?", ("바뀐 제목",))
    connection.commit()
    connection.close()
    os.utime(path, ns=(path.stat().st_mtime_ns + 10 ** 9,) * 2)
    third = _pass(conn, home, summaries=True, state=state)
    assert (third["summaries_skipped"], third["sessions_written"], len(copies)) == (0, 1, copied + 1)
    assert _rows(conn, "provider_transcript_sessions")[0]["title"] == "바뀐 제목"


def test_summaries_state_is_not_kept_after_a_failed_read(conn, home):
    (home / ingest.SUMMARIES_DB).write_bytes(b"not a database" * 100)
    state = {}
    assert _pass(conn, home, summaries=True, state=state)["summaries_error"] == 1
    again = _pass(conn, home, summaries=True, state=state)
    assert (again["summaries_error"], again["summaries_skipped"]) == (1, 0)  # tried again, not skipped


# ── Quota snapshot ──

Q0 = 1795900000.0  # 2026-11-28T21:06:40Z: snapshot times must be plausible (QUOTA_TS_MIN .. now + 300 s)


def _write_snapshot(directory, ts, quota=None, **top):
    snapshot = {"schema": 1, "ts": ts, "conversation_id": None, "version": "0.0.0-test",
                "quota": quota if quota is not None else {
                    "gemini-5h": {"remaining_fraction": 0.5, "reset_time": "2026-11-29T09:00:00Z",
                                  "reset_in_seconds": 100},
                    "gemini-weekly": {"remaining_fraction": 0.8, "reset_time": "2026-12-06T04:00:00Z"},
                    "3p-5h": {"remaining_fraction": 1, "reset_time": "1970-01-01T00:00:00Z"},
                    "broken": {"remaining_fraction": "n/a"},
                }}
    snapshot.update(top)
    path = directory / "quota-snapshot.json"
    path.write_text(json.dumps(snapshot), encoding="utf-8")
    return path


def _quota(connection):
    return [(r["bucket_id"], r["ts"], r["remaining_fraction"]) for r in _rows(connection, "provider_quota")]


def test_quota_snapshot_rows_map_buckets_and_take_the_snapshot_time(conn, home, tmp_path):
    path = _write_snapshot(tmp_path, ts=1795934289.003)
    counters = _pass(conn, home, quota=True, quota_path=path)
    assert (counters["quota_rows"], counters["quota_errors"]) == (3, 0)
    rows = {r["bucket_id"]: r for r in _rows(conn, "provider_quota")}
    assert set(rows) == {"gemini-5h", "gemini-weekly", "3p-5h"}  # "broken" has no numeric fraction
    assert all(r["ts"] == 1795934289.003 and r["provider"] == PROVIDER for r in rows.values())
    assert all(r["group_name"] is None and r["display_name"] is None for r in rows.values())
    assert (rows["gemini-5h"]["quota_window"], rows["gemini-5h"]["reset_time"]) == ("5h", "2026-11-29T09:00:00Z")
    assert rows["gemini-weekly"]["quota_window"] == "weekly"
    assert (rows["3p-5h"]["reset_time"], rows["3p-5h"]["remaining_fraction"]) == (None, 1.0)  # 1970- = NULL
    odd = _write_snapshot(tmp_path, ts=1795934400.0, quota={"plain": {"remaining_fraction": 0.1},
                                                            "x-daily": {"remaining_fraction": 0.2}})
    _pass(conn, home, quota=True, quota_path=odd)
    rows = {r["bucket_id"]: r for r in _rows(conn, "provider_quota")}
    assert rows["plain"]["quota_window"] is None and rows["x-daily"]["quota_window"] is None


def test_quota_thinning_branches(conn, home, tmp_path):
    def snap(ts, fraction):
        return _write_snapshot(tmp_path, ts=Q0 + ts, quota={"gemini-5h": {"remaining_fraction": fraction}})

    def run(ts, fraction):
        return _pass(conn, home, quota=True, quota_path=snap(ts, fraction))["quota_rows"]

    assert run(1000.0, 0.50) == 1   # no row yet
    assert run(1000.0, 0.50) == 0   # the same snapshot again: newest row is as new
    assert run(900.0, 0.10) == 0    # an older snapshot never goes behind a newer row
    assert run(1010.0, 0.50) == 0   # same fraction
    assert run(1020.0, 0.49) == 1   # a change of 0.01 (0.50 - 0.49 in floats)
    assert run(1030.0, 0.485) == 0  # a smaller change, 10 s later
    assert run(1319.0, 0.485) == 0  # 299 s after the newest row
    assert run(1320.0, 0.485) == 1  # 300 s after it
    assert _quota(conn) == [("gemini-5h", Q0 + 1000.0, 0.5), ("gemini-5h", Q0 + 1020.0, 0.49),
                            ("gemini-5h", Q0 + 1320.0, 0.485)]


def _float4(value):
    return struct.unpack("f", struct.pack("f", value))[0]


def test_quota_value_that_went_through_float4_counts_as_unchanged():
    stored = _float4(0.24075094)
    assert stored != 0.24075094  # what PostgreSQL REAL gives back
    latest = {"ts": 1000.0, "remaining_fraction": stored}
    assert ingest.quota_due({"remaining_fraction": 0.24075094}, latest, 1300.0) is False
    assert ingest.quota_due({"remaining_fraction": 0.24075094}, latest, 1000.0 + 86400) is False
    # The other branches stay: a small real change after 300 s, a big one at once, none for an old snapshot.
    assert ingest.quota_due({"remaining_fraction": 0.24075094 + 0.004}, latest, 1299.0) is False
    assert ingest.quota_due({"remaining_fraction": 0.24075094 + 0.004}, latest, 1300.0) is True
    assert ingest.quota_due({"remaining_fraction": 0.25075094}, latest, 1001.0) is True
    assert ingest.quota_due({"remaining_fraction": 0.5}, latest, 1000.0) is False
    assert ingest.quota_due({"remaining_fraction": 0.5}, {"ts": 1000.0, "remaining_fraction": None}, 1001.0)


def test_quota_float4_row_is_not_rewritten_every_300_seconds(conn, home, tmp_path):
    conn.execute("INSERT INTO provider_quota (ts, provider, bucket_id, remaining_fraction) VALUES (?, ?, ?, ?)",
                 (Q0 + 1000.0, PROVIDER, "gemini-5h", _float4(0.24075094)))
    conn.commit()

    def run(ts, fraction):
        path = _write_snapshot(tmp_path, ts=Q0 + ts, quota={"gemini-5h": {"remaining_fraction": fraction}})
        return _pass(conn, home, quota=True, quota_path=path)["quota_rows"]

    assert run(1300.0, 0.24075094) == 0
    assert run(5000.0, 0.24075094) == 0
    assert run(5000.0 + 300, 0.24075094 + 0.004) == 1  # a change of 0.004, 300 s on: written as before


def test_quota_thinning_compares_with_relay_rows_too(conn, home, tmp_path, monkeypatch):
    monkeypatch.setattr(db, "_ts_now", lambda: Q0 + 5000.0)
    store.log_quota(conn, provider=PROVIDER, buckets=[{"bucket_id": "gemini-5h", "group_name": "g",
                                                       "display_name": "d", "remaining_fraction": 0.3}])
    stale = _write_snapshot(tmp_path, ts=Q0 + 4000.0, quota={"gemini-5h": {"remaining_fraction": 0.9}})
    assert _pass(conn, home, quota=True, quota_path=stale)["quota_rows"] == 0


@pytest.mark.parametrize("content", [
    b"{not json", b"[]", json.dumps({"schema": 2, "ts": 1.0, "quota": {}}).encode(),
    json.dumps({"ts": 1.0, "quota": {}}).encode(), json.dumps({"schema": 1, "ts": "1", "quota": {}}).encode(),
    json.dumps({"schema": 1, "ts": True, "quota": {}}).encode(), json.dumps({"schema": 1, "ts": 1.0}).encode(),
    json.dumps({"schema": 1, "ts": 1.0, "quota": []}).encode(),
])
def test_unusable_quota_snapshots_are_counted_not_written(conn, home, tmp_path, content, caplog):
    path = tmp_path / "quota-snapshot.json"
    path.write_bytes(content)
    with caplog.at_level("WARNING", logger="llm-relay.agy-ingest"):
        counters = _pass(conn, home, quota=True, quota_path=path)
    assert (counters["quota_errors"], counters["quota_rows"], counters["errors"]) == (1, 0, 0)
    assert "quota snapshot not used" in caplog.text
    assert _quota(conn) == []


def test_missing_quota_snapshot_is_silent(conn, home, tmp_path, caplog, monkeypatch):
    monkeypatch.setenv("LLM_RELAY_AGY_QUOTA_SNAPSHOT", str(tmp_path / "nowhere.json"))
    with caplog.at_level("WARNING", logger="llm-relay.agy-ingest"):
        counters = _pass(conn, home, quota=True)
    assert (counters["quota_errors"], counters["quota_rows"]) == (0, 0) and caplog.records == []
    monkeypatch.setenv("LLM_RELAY_AGY_QUOTA_SNAPSHOT", str(_write_snapshot(tmp_path, ts=Q0 + 10.0)))
    assert _pass(conn, home, quota=True)["quota_rows"] == 3  # the env path is the default


def test_snapshot_ts_out_of_range_is_not_used(conn, home, tmp_path, caplog):
    now = time.time()
    for ts in (ingest.QUOTA_TS_MIN - 1, now * 1000, now + ingest.QUOTA_TS_AHEAD_SECONDS + 60):
        path = _write_snapshot(tmp_path, ts=ts)
        with caplog.at_level("WARNING", logger="llm-relay.agy-ingest"):
            counters = _pass(conn, home, quota=True, quota_path=path)
        assert (counters["quota_errors"], counters["quota_rows"]) == (1, 0), ts
    assert caplog.text.count("quota snapshot not used (ts out of range)") == 3
    assert _quota(conn) == []
    # The edges are accepted, and a normal snapshot afterwards is not blocked by anything.
    assert ingest.read_quota_snapshot(_write_snapshot(tmp_path, ts=ingest.QUOTA_TS_MIN))[1] is None
    assert ingest.read_quota_snapshot(_write_snapshot(tmp_path, ts=now + 290), now=now)[1] is None
    assert _pass(conn, home, quota=True, quota_path=_write_snapshot(tmp_path, ts=now))["quota_rows"] == 3


def test_quota_bucket_ids_with_nul_or_surrogates_match_their_stored_row(conn, home, tmp_path):
    def run(ts, fraction):
        quota = {"odd" + NUL + "-5h": {"remaining_fraction": fraction},
                 "x" + LONE_SURROGATE + "-weekly": {"remaining_fraction": fraction}}
        return _pass(conn, home, quota=True, quota_path=_write_snapshot(tmp_path, ts=Q0 + ts, quota=quota))

    assert run(0, 0.5)["quota_rows"] == 2
    assert run(400, 0.5)["quota_rows"] == 0  # the same fraction: found by the stored id, not written again
    assert run(800, 0.3)["quota_rows"] == 2
    ids = sorted({row[0] for row in _quota(conn)})
    assert ids == sorted(["odd" + REPLACEMENT + "-5h", "x" + REPLACEMENT + "-weekly"])
    assert len(_quota(conn)) == 4


def test_quota_database_failures_end_the_step_not_the_pass(conn, home, tmp_path, monkeypatch, caplog):
    path = _write_snapshot(tmp_path, ts=Q0)
    _write_transcript(home, SID_A, SIX_TYPES[:1])

    def boom(*args, **kwargs):
        raise sqlite3.OperationalError("synthetic: " + "합성")

    for name in ("tables_present", "get_latest_quota"):
        with monkeypatch.context() as patch:
            patch.setattr(store, name, boom)
            with caplog.at_level("WARNING", logger="llm-relay.agy-ingest"):
                counters = _pass(conn, home, quota=True, quota_path=path)
        assert (counters["errors"], counters["quota_rows"]) == (1, 0), name
        assert "elapsed_s" in counters and counters["files"] == 1
    assert "(OperationalError)" in caplog.text and "합성" not in caplog.text and "synthetic" not in caplog.text


def test_read_summaries_without_a_temporary_directory(home, monkeypatch):
    path = _make_summaries(home, [_summary_row(SID_A)])

    def no_space(*args, **kwargs):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(ingest.tempfile, "mkdtemp", no_space)
    assert ingest.read_summaries(path) == (None, "OSError")


# ── CLI ──


@pytest.fixture
def cli_db(tmp_path, monkeypatch):
    """main() opens and closes its own connection: hand it a fresh one on a tmp file each time."""
    path = tmp_path / "cli.db"

    def open_conn():
        connection = get_conn(path)
        store.ensure_schema(connection)
        return connection

    monkeypatch.setattr(ingest, "_open_conn", open_conn)
    monkeypatch.setenv("LLM_RELAY_AGY_QUOTA_SNAPSHOT", str(tmp_path / "no-snapshot.json"))
    return path


def test_main_runs_one_pass_and_prints_one_line(cli_db, home, capsys):
    _write_transcript(home, SID_A, SIX_TYPES)
    _make_summaries(home, [_summary_row(SID_A)])
    assert ingest.main(["--root", str(home)]) == 0
    out = capsys.readouterr().out.strip().splitlines()
    assert len(out) == 1 and out[0].startswith("agy-ingest: files=1 read=1 changed=1 steps +6 ~0 sessions 1 ")
    for part in ("quota +0", "bad=0", "dup=0", "missing=0", "partial=0", "unknown_types=0", "unknown_keys=0",
                 "summaries_error=0", "quota_errors=0", "errors=0"):
        assert part in out[0], part
    connection = get_conn(cli_db)
    try:
        assert len(_steps(connection)) == 6
        assert _rows(connection, "provider_transcript_sessions")[0]["title"] == "합성 제목"
    finally:
        connection.close()


def test_main_root_from_the_environment_json_and_quiet(cli_db, home, capsys, monkeypatch):
    monkeypatch.setenv("LLM_RELAY_AGY_HOME", str(home))
    _write_transcript(home, SID_A, SIX_TYPES[:2])
    assert ingest.main(["--json", "--no-summaries", "-q"]) == 0
    counters = json.loads(capsys.readouterr().out)
    assert set(counters) == set(ingest.COUNTERS) | {"elapsed_s", "dry_run"}
    assert (counters["steps_inserted"], counters["dry_run"]) == (2, False)
    assert ingest.main(["--no-summaries", "-q"]) == 0  # nothing new: a quiet pass prints nothing
    assert capsys.readouterr().out == ""
    assert ingest.main(["--no-summaries"]) == 0
    assert capsys.readouterr().out.startswith("agy-ingest: files=1 read=0 ")


def test_main_dry_run_writes_nothing(cli_db, home, capsys):
    _write_transcript(home, SID_A, SIX_TYPES)
    assert ingest.main(["--root", str(home), "--dry-run", "--no-summaries"]) == 0
    assert capsys.readouterr().out.startswith("agy-ingest (dry run): files=1 read=1 changed=1 steps +6 ")
    connection = get_conn(cli_db)
    try:
        assert all(connection.execute("SELECT count(*) FROM {}".format(t)).fetchone()[0] == 0
                   for t in store.TRANSCRIPT_TABLES)
    finally:
        connection.close()


def test_main_exits_1_when_the_pass_counted_errors(cli_db, home, monkeypatch, capsys):
    monkeypatch.setattr(ingest, "run_pass", lambda *a, **k: dict(ingest.new_counters(), errors=2))
    assert ingest.main(["--root", str(home)]) == 1
    assert "errors=2" in capsys.readouterr().out


def test_main_exits_3_without_writing_when_a_transcript_table_is_missing(tmp_path, home, monkeypatch, capsys):
    path = tmp_path / "old.db"
    opened = []

    def old_store():  # a store migrated before the transcript tables
        connection = get_conn(path)
        for statement in store.SQLITE_SCHEMA.split(";"):
            if "provider_transcript" not in statement and statement.strip():
                connection.execute(statement)
        connection.commit()
        opened.append(connection)
        return connection

    monkeypatch.setattr(ingest, "_open_conn", old_store)
    monkeypatch.setattr(ingest, "run_pass", lambda *a, **k: pytest.fail("must not run a pass"))
    _write_transcript(home, SID_A, SIX_TYPES)
    assert ingest.main(["--root", str(home)]) == 3
    err = capsys.readouterr().err
    assert "provider_transcript_steps, provider_transcript_sessions" in err
    assert "docs/migrate-provider-tables.py --pg" in err and "--apply" in err
    connection = get_conn(path)
    try:
        assert ingest.missing_tables(connection) == list(store.TRANSCRIPT_TABLES)
        assert connection.execute("SELECT count(*) FROM provider_quota").fetchone()[0] == 0
    finally:
        connection.close()
    assert len(opened) == 1


@pytest.mark.parametrize("argv", [["--watch", "1"], ["--watch", "nan"], ["--bogus"], ["--watch"],
                                  ["--watch", "inf"], ["--watch", "-inf"], ["--watch", "1e309"]])
def test_main_usage_errors_exit_2(argv, capsys):
    with pytest.raises(SystemExit) as excinfo:
        ingest.main(argv)
    assert excinfo.value.code == 2
    capsys.readouterr()


def test_watch_keeps_going_after_a_failed_pass_and_stops_on_sigterm(monkeypatch, capsys, caplog):
    import signal

    monkeypatch.setattr(ingest, "MIN_WATCH_SECONDS", 0.0)
    calls = []

    def one_pass(args, should_stop=None, state=None):
        calls.append(should_stop())
        if len(calls) == 1:
            raise RuntimeError("synthetic failure with a body that must not be logged")
        os.kill(os.getpid(), signal.SIGTERM)  # the handler main installed turns this into a stop request
        return [], dict(ingest.new_counters(), steps_inserted=1)

    monkeypatch.setattr(ingest, "_one_pass", one_pass)
    before = signal.getsignal(signal.SIGTERM)
    with caplog.at_level("WARNING", logger="llm-relay.agy-ingest"):
        assert ingest.main(["--watch", "0.01"]) == 0
    assert calls == [False, False]  # two passes, no stop requested before either
    assert "pass failed (RuntimeError)" in caplog.text and "synthetic failure" not in caplog.text
    assert "steps +1" in capsys.readouterr().out
    assert signal.getsignal(signal.SIGTERM) == before  # handlers restored


def test_watch_exits_3_when_the_tables_are_missing(monkeypatch, capsys):
    monkeypatch.setattr(ingest, "MIN_WATCH_SECONDS", 0.0)
    monkeypatch.setattr(ingest, "_one_pass", lambda args, should_stop=None, state=None: (["provider_transcript_steps"],
                                                                             ingest.new_counters()))
    assert ingest.main(["--watch", "0.01"]) == 3
    assert "missing table(s) provider_transcript_steps" in capsys.readouterr().err


def test_should_stop_ends_the_pass_after_the_current_file(conn, home):
    for session_id in (SID_A, SID_B, SID_SUB):
        _write_transcript(home, session_id, SIX_TYPES[:1])
    asked = []

    def should_stop():
        asked.append(1)
        return len(asked) > 1

    counters = ingest.run_pass(conn, home, should_stop=should_stop)
    assert (counters["files"], counters["steps_inserted"], counters["summaries_error"]) == (1, 1, 0)


def _watch_with_passes(monkeypatch, results, clock):
    """Run main(--watch) over the given pass results (fake monotonic times), SIGTERM after the last."""
    import signal

    monkeypatch.setattr(ingest, "MIN_WATCH_SECONDS", 0.0)
    monkeypatch.setattr(ingest, "_monotonic", lambda: next(clock))
    pending = list(results)

    def one_pass(args, should_stop=None, state=None):
        counters = pending.pop(0)
        if not pending:
            os.kill(os.getpid(), signal.SIGTERM)
        return [], dict(ingest.new_counters(), files=74, **counters)

    monkeypatch.setattr(ingest, "_one_pass", one_pass)


def test_watch_quiet_prints_an_unchanged_failing_pass_once_per_ten_minutes(monkeypatch, capsys):
    same = {"errors": 1, "files_read": 1, "files_changed": 1}
    _watch_with_passes(monkeypatch, [same, same, same, same, dict(same, errors=2), dict(same, errors=2)],
                       iter([0.0, 30.0, 599.0, 600.0, 610.0, 640.0]))
    assert ingest.main(["--watch", "0.01", "-q"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert [line.split(" errors=")[1].split()[0] for line in lines] == ["1", "1", "2"]  # t=0, t=600, the change


def test_watch_without_quiet_prints_every_pass(monkeypatch, capsys):
    same = {"errors": 1}
    _watch_with_passes(monkeypatch, [same, same, same], iter([0.0, 1.0, 2.0]))
    assert ingest.main(["--watch", "0.01"]) == 0
    assert len(capsys.readouterr().out.splitlines()) == 3


def test_open_conn_closes_the_connection_when_ensure_schema_fails(tmp_path, monkeypatch):
    closed = []

    class Recording(sqlite3.Connection):
        def close(self):
            closed.append(True)
            super().close()

    monkeypatch.setattr(db, "get_conn", lambda: sqlite3.connect(str(tmp_path / "x.db"), factory=Recording))

    def broken(connection):
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(store, "ensure_schema", broken)
    with pytest.raises(sqlite3.OperationalError):
        ingest._open_conn()
    assert closed == [True]


# ── Module hygiene ──


def test_ingest_has_no_module_level_import_of_proxy_db():
    import ast
    from pathlib import Path

    tree = ast.parse(Path(ingest.__file__).read_text(encoding="utf-8"))
    names = [node.module or "" for node in tree.body if isinstance(node, ast.ImportFrom)]
    names += [alias.name for node in tree.body if isinstance(node, ast.Import) for alias in node.names]
    assert names and not [name for name in names if "proxy" in name]


# ── Review additions (2026-11-29): each pins a behaviour a seeded defect slipped past ──


def test_summaries_state_is_not_kept_after_a_failed_metadata_write(conn, home, monkeypatch):
    _make_summaries(home, [_summary_row(SID_A)])
    real_upsert = store.upsert_transcript_session

    def failing(connection, **kwargs):
        if "meta_sha256" in kwargs["values"]:
            raise sqlite3.OperationalError("synthetic")
        return real_upsert(connection, **kwargs)

    state = {}
    monkeypatch.setattr(store, "upsert_transcript_session", failing)
    assert _pass(conn, home, summaries=True, state=state)["errors"] == 1
    monkeypatch.setattr(store, "upsert_transcript_session", real_upsert)
    retry = _pass(conn, home, summaries=True, state=state)  # the list did not change, the write must be retried
    assert (retry["summaries_skipped"], retry["sessions_written"], retry["errors"]) == (0, 1, 0)


def test_summaries_state_notices_a_change_that_is_only_in_the_wal(conn, home, private_tmp):
    path = _make_wal_summaries(home, [SID_A])
    writer = sqlite3.connect(str(path))
    try:
        writer.execute("PRAGMA wal_autocheckpoint=0")
        state = {}
        assert _pass(conn, home, summaries=True, state=state)["sessions_written"] == 1
        main_key = (path.stat().st_size, path.stat().st_mtime_ns)
        writer.execute("INSERT INTO conversation_summaries VALUES (?, ?, ?)", (SID_SUB, "하위", SID_A))
        writer.commit()
        assert (path.stat().st_size, path.stat().st_mtime_ns) == main_key  # only the -wal moved
        again = _pass(conn, home, summaries=True, state=state)
        assert (again["summaries_skipped"], again["sessions_written"]) == (0, 1)
    finally:
        writer.close()


def test_watch_waits_the_interval_after_a_failed_pass_too(monkeypatch):
    import signal
    import threading

    monkeypatch.setattr(ingest, "MIN_WATCH_SECONDS", 0.0)
    events = []

    class RecordingEvent(threading.Event):
        def wait(self, timeout=None):
            events.append(("wait", timeout))
            return super().wait(0)

    def one_pass(args, should_stop=None, state=None):
        events.append("pass")
        if events.count("pass") == 1:
            raise RuntimeError("synthetic")
        os.kill(os.getpid(), signal.SIGTERM)
        return [], ingest.new_counters()

    monkeypatch.setattr(ingest.threading, "Event", RecordingEvent)
    monkeypatch.setattr(ingest, "_one_pass", one_pass)
    assert ingest.main(["--watch", "0.01", "-q"]) == 0
    assert events[:3] == ["pass", ("wait", 0.01), "pass"]  # no busy retry after a failure


def test_cursor_is_the_stat_taken_before_reading_a_file_that_grows_meanwhile(conn, home, monkeypatch):
    path = _write_transcript(home, SID_A, SIX_TYPES[:2])
    before = path.stat().st_size
    real_read = ingest._read_bytes

    def growing(target):
        with open(target, "ab") as handle:  # agy appends while the collector reads
            handle.write(SIX_TYPES[2] + b"\n")
        _MTIME[0] += 10 ** 9
        os.utime(target, ns=(_MTIME[0], _MTIME[0]))
        return real_read(target)

    monkeypatch.setattr(ingest, "_read_bytes", growing)
    assert _pass(conn, home)["steps_inserted"] == 3
    assert _rows(conn, "provider_transcript_sessions")[0]["file_size"] == before
    monkeypatch.setattr(ingest, "_read_bytes", real_read)
    again = _pass(conn, home)  # the stored cursor is older than the file: read again, nothing new
    assert (again["files_changed"], _write_count(again)) == (1, 1)  # only the cursor moves
    assert _rows(conn, "provider_transcript_sessions")[0]["file_size"] == path.stat().st_size


@pytest.mark.parametrize("name", ingest.WARNING_COUNTERS)
def test_quiet_never_hides_a_warning_counter(name):
    assert ingest.is_quiet(ingest.new_counters())
    assert not ingest.is_quiet(dict(ingest.new_counters(), **{name: 1}))


def test_main_quiet_still_prints_a_pass_with_errors(cli_db, home, monkeypatch, capsys):
    monkeypatch.setattr(ingest, "run_pass", lambda *a, **k: dict(ingest.new_counters(), errors=1))
    assert ingest.main(["--root", str(home), "-q"]) == 1
    assert "errors=1" in capsys.readouterr().out
