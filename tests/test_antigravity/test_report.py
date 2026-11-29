"""Tests for the read-only report commands over the provider_* tables."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime

import pytest

from llm_relay.antigravity import PROVIDER, report, store


@pytest.fixture
def conn(tmp_path):
    connection = sqlite3.connect(str(tmp_path / "report.sqlite"))
    connection.row_factory = sqlite3.Row
    store.ensure_schema(connection)
    yield connection
    connection.close()


def _turn(conn, session, number, prompt, answer, prompt_tokens, new_messages=None):
    rid = store.log_request(conn, provider=PROVIDER, endpoint="streamGenerateContent", session_id=session,
                            model="gemini-4-neon-xhigh", prompt_tokens=prompt_tokens, output_tokens=10,
                            thinking_tokens=100, latency_ms=2500.0, status_code=200)
    store.log_turn(conn, provider=PROVIDER, session_id=session, turn_number=number,
                   storage_mode="full" if number == 1 else "delta",
                   request_messages=new_messages or [{"role": "user", "content": [{"type": "text", "text": prompt}]}],
                   response_message=[{"type": "text", "text": answer}], model="gemini-4-neon-xhigh",
                   request_row_id=rid, last_user_prompt=prompt)


def test_quota_reports_latest_row_per_bucket_as_percent(conn):
    store.log_quota(conn, provider=PROVIDER, buckets=[
        {"bucket_id": "gemini-weekly", "quota_window": "weekly", "remaining_fraction": 0.9, "reset_time": "t1"}])
    store.log_quota(conn, provider=PROVIDER, buckets=[
        {"bucket_id": "gemini-weekly", "quota_window": "weekly", "remaining_fraction": 0.8482, "reset_time": "t2"},
        {"bucket_id": "gemini-5h", "quota_window": "5h", "remaining_fraction": None, "reset_time": "t3"}])
    rows = {r["bucket_id"]: r for r in report.quota(conn)}
    assert rows["gemini-weekly"]["remaining_pct"] == 84.8 and rows["gemini-weekly"]["reset_time"] == "t2"
    assert rows["gemini-5h"]["remaining_pct"] is None


def test_recent_groups_turns_by_conversation_newest_first(conn):
    _turn(conn, "s-old", 1, "old question", "old answer", 9000)
    _turn(conn, "s-new", 1, "first prompt", "a1", 10000)
    _turn(conn, "s-new", 2, "first prompt", "a2", 14000)
    rows = report.recent(conn, 5)
    assert [r["session_id"] for r in rows] == ["s-new", "s-old"]
    new = rows[0]
    assert new["turns"] == 2 and new["peak_context"] == 14000 and new["output_tokens"] == 20
    assert new["thinking_tokens"] == 200 and new["model_seconds"] == 5.0 and new["prompt"] == "first prompt"
    assert [r["session_id"] for r in report.recent(conn, 1)] == ["s-new"]


def test_show_prints_new_messages_and_answer_with_truncation(conn):
    _turn(conn, "s1", 1, "question " + "x" * 50, "the answer", 100)
    _turn(conn, "s1", 2, "question", "final", 200, new_messages=[
        {"role": "assistant", "content": [{"type": "tool_use", "name": "read_file", "input": {"Path": "/a"}}]},
        {"role": "user", "content": [{"type": "tool_result", "name": "read_file", "content": {"output": "data"}}]}])
    lines = report.show(conn, "s1", width=20)
    assert lines[0].startswith("=== turn 1")
    assert lines[1].endswith(" …") and "question" in lines[1]
    assert any("[tool_use read_file]" in line for line in lines)
    assert any("[tool_result" in line for line in lines)  # cut at 20 characters
    assert lines[-1].strip().endswith("final")
    assert report.show(conn, "missing") == []


def test_main_commands(conn, monkeypatch, capsys):
    _turn(conn, "s1", 1, "hello", "world", 100)
    store.log_quota(conn, provider=PROVIDER, buckets=[
        {"bucket_id": "gemini-5h", "quota_window": "5h", "remaining_fraction": 0.5, "reset_time": "soon"}])

    class _Keep:
        def __getattr__(self, name):
            return getattr(conn, name)

        def close(self):
            pass

    monkeypatch.setattr(report, "_conn", lambda: _Keep())
    assert report.main(["quota"]) == 0 and "gemini-5h" in capsys.readouterr().out
    assert report.main(["recent", "-n", "3"]) == 0 and "s1" in capsys.readouterr().out
    assert report.main(["show", "s1"]) == 0 and "world" in capsys.readouterr().out
    assert report.main(["show", "nope"]) == 1
    assert report.main([]) == 2


# ── 2026-11 extension: show --thinking, aux, blobs, blob ──


class _KeepOpen(sqlite3.Connection):
    """A real sqlite3 connection (store's dialect check needs one) that main() cannot close."""

    def close(self):
        pass


@pytest.fixture
def kept(tmp_path, monkeypatch):
    connection = sqlite3.connect(str(tmp_path / "kept.sqlite"), factory=_KeepOpen)
    connection.row_factory = sqlite3.Row
    store.ensure_schema(connection)
    monkeypatch.setattr(report, "_conn", lambda: connection)
    yield connection
    sqlite3.Connection.close(connection)


def _thinking_turn(conn, session="s-think"):
    store.log_turn(conn, provider=PROVIDER, session_id=session, turn_number=1, storage_mode="full",
                   request_messages=[{"role": "user", "content": [{"type": "text", "text": "q"}]}],
                   response_message=[{"type": "text", "text": "the answer"}],
                   thinking_blocks=[{"type": "thinking", "thinking": "let me think " + "y" * 40}],
                   model="gemini-4-neon-xhigh")


def _aux(conn, request_type, session=None, answer=None, thinking=None, provider=PROVIDER):
    return store.log_request(conn, provider=provider, endpoint="streamGenerateContent", request_type=request_type,
                             session_id=session, model="gemini-4-flash", output_tokens=7, thinking_tokens=3,
                             stream_end="completed", response_message=answer, thinking_blocks=thinking)


def _text(text):
    return [{"type": "text", "text": text}]


def test_show_thinking_puts_thinking_lines_before_the_answer(conn):
    _thinking_turn(conn)
    plain = report.show(conn, "s-think")
    assert not any("(thinking)" in line for line in plain)
    assert plain == report.show(conn, "s-think", thinking=False)
    lines = report.show(conn, "s-think", width=20, thinking=True)
    thinking_at = next(i for i, line in enumerate(lines) if "(thinking) let me" in line)
    answer_at = next(i for i, line in enumerate(lines) if line.endswith("the answer"))
    assert thinking_at < answer_at and lines[thinking_at].endswith(" …")  # --width applies
    assert [line for line in lines if "(thinking)" not in line] == plain


def test_main_show_thinking_flag(kept, capsys):
    _thinking_turn(kept)
    assert report.main(["show", "s-think"]) == 0
    assert "(thinking)" not in capsys.readouterr().out
    assert report.main(["show", "s-think", "--thinking"]) == 0
    out = capsys.readouterr().out
    assert out.index("(thinking) let me") < out.index("the answer")


def test_aux_lists_only_rows_with_a_body_newest_first(conn):
    _aux(conn, "checkpoint", session="s1", answer=_text("summary one"))
    _aux(conn, "agent", session="s1")  # no body: a normal agent call whose turn row holds the answer
    _aux(conn, "web_search", thinking=[{"type": "thinking", "thinking": "searching"}])
    _aux(conn, "checkpoint", session="s2", answer=_text("summary two " + "z" * 300))
    _aux(conn, "checkpoint", session="s3", answer=_text("other provider"), provider="other-cli")
    rows = report.aux(conn)
    assert [r["request_type"] for r in rows] == ["checkpoint", "web_search", "checkpoint"]
    assert rows[0]["body"].startswith("summary two") and rows[0]["body"].endswith(" …")
    assert len(rows[0]["body"]) == 200 + 2
    assert rows[1]["session_id"] is None and rows[1]["body"] == "(thinking) searching"
    assert rows[2] == {"when": rows[2]["when"], "request_type": "checkpoint", "session_id": "s1",
                       "model": "gemini-4-flash", "output_tokens": 7, "thinking_tokens": 3,
                       "stream_end": "completed", "body": "summary one"}
    assert [r["request_type"] for r in report.aux(conn, request_type="web_search")] == ["web_search"]
    assert [r["session_id"] for r in report.aux(conn, limit=2, request_type="checkpoint")] == ["s2", "s1"]
    assert len(report.aux(conn, width=0)[0]["body"]) > 300


def test_main_aux_prints_dash_for_missing_session(kept, capsys):
    _aux(kept, "web_search", answer=_text("found it"))
    _aux(kept, "checkpoint", session="s9", answer=_text("cp"))
    assert report.main(["aux", "-n", "1"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert len(out) == 1 and "checkpoint" in out[0] and "s9" in out[0]
    assert report.main(["aux", "--type", "web_search"]) == 0
    line = capsys.readouterr().out.strip()
    assert " - " in line and line.endswith("found it")


SHA_A = "ab12" + "0" * 60
SHA_B = "ab34" + "1" * 60
SHA_C = "cd56" + "2" * 60


def _blobs(conn):
    store.log_blob(conn, provider=PROVIDER, kind="system_instruction", sha256=SHA_A, size_bytes=11,
                   body={"parts": [{"text": "be brief"}]})
    store.log_blob(conn, provider=PROVIDER, kind="tools", sha256=SHA_B, size_bytes=22, body=[{"name": "read_file"}])
    store.log_blob(conn, provider=PROVIDER, kind="tools", sha256=SHA_C, size_bytes=33, body=[{"name": "grep"}])


def test_blobs_lists_newest_first_and_filters_by_kind(conn):
    _blobs(conn)
    rows = report.blobs(conn)
    assert [r["sha256"] for r in rows] == [SHA_C, SHA_B, SHA_A]
    assert [r["size_bytes"] for r in rows] == [33, 22, 11]
    assert [r["sha256"] for r in report.blobs(conn, kind="tools")] == [SHA_C, SHA_B]
    assert report.blobs(conn, kind="experiments") == []


def test_blob_by_prefix(conn):
    _blobs(conn)
    found = report.blob(conn, "AB12")
    assert len(found) == 1 and found[0]["body"] == {"parts": [{"text": "be brief"}]}
    assert {r["sha256"] for r in report.blob(conn, "ab")} == {SHA_A, SHA_B}
    assert report.blob(conn, "ffff") == [] and report.blob(conn, "") == []


def test_main_blobs_and_blob(kept, capsys):
    _blobs(kept)
    assert report.main(["blobs", "--kind", "tools"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert len(out) == 2 and SHA_C[:12] in out[0] and SHA_C[:13] not in out[0] and "33 bytes" in out[0]
    assert report.main(["blob", "cd56"]) == 0
    printed = capsys.readouterr().out
    assert json.loads(printed) == [{"name": "grep"}] and "\n  " in printed  # indented
    assert report.main(["blob", "ab"]) == 1
    captured = capsys.readouterr()
    assert captured.out == "" and SHA_A in captured.err and SHA_B in captured.err
    assert report.main(["blob", "9999"]) == 1
    captured = capsys.readouterr()
    assert captured.out == "" and "no stored blob" in captured.err


def _old_schema(path):
    """A store migrated before 2026-11: the three tables without the new columns, no provider_blobs."""
    connection = sqlite3.connect(str(path), factory=_KeepOpen)
    connection.row_factory = sqlite3.Row
    for table in store.TABLES:
        columns = [(name, sql_type) for name, sql_type in store.column_defs(table, "sqlite")
                   if name not in store.NEW_REQUEST_COLUMNS]
        connection.execute("CREATE TABLE {} ({})".format(table, ", ".join(" ".join(col) for col in columns)))
    connection.commit()
    return connection


@pytest.mark.parametrize("argv, hint", [
    (["aux"], "response_message"),
    (["aux", "--type", "checkpoint"], "response_message"),
    (["blobs"], "provider_blobs"),
    (["blob", "ab"], "provider_blobs"),
])
def test_old_schema_prints_one_line_and_exits_1(tmp_path, monkeypatch, capsys, argv, hint):
    connection = _old_schema(tmp_path / "old.sqlite")
    monkeypatch.setattr(report, "_conn", lambda: connection)
    try:
        assert report.main(argv) == 1
        captured = capsys.readouterr()
        assert captured.out == ""
        assert captured.err.count("\n") == 1 and hint in captured.err
        assert "run docs/migrate-provider-columns.py" in captured.err
        # The older commands keep working on that store.
        assert report.main(["quota"]) == 0
    finally:
        sqlite3.Connection.close(connection)


# ── 2026-11 transcript collector tables: transcripts, transcript, usage ──

SID_A = "aaaaaaaa-1111-4000-8000-000000000001"
SID_A2 = "aaaaaaaa-2222-4000-8000-000000000002"  # shares the first 8 characters with SID_A
SID_B = "bbbbbbbb-3333-4000-8000-000000000003"
SID_C = "cccccccc-4444-4000-8000-000000000004"  # summary row only, no steps


def _at(day, hour, minute=0):
    return datetime(2026, 11, day, hour, minute).timestamp()


def _step(index, ts, step_type, **fields):
    step = {"step_index": index, "ts": ts, "source": "MODEL", "step_type": step_type, "status": "DONE",
            "line_sha256": "{:064x}".format(index)}
    step.update(fields)
    return step


def _session(conn, sid, steps, **meta):
    store.write_transcript_steps(conn, provider=PROVIDER, session_id=sid, inserts=steps, updates=[],
                                 ingested_at=_at(29, 12))
    values = dict(meta)
    if steps:
        values.update({"steps": len(steps), "first_step_ts": min(s["ts"] for s in steps),
                       "last_step_ts": max(s["ts"] for s in steps)})
    store.upsert_transcript_session(conn, provider=PROVIDER, session_id=sid, values=values, now=_at(29, 12))


def _transcript_data(conn):
    _session(conn, SID_A, [
        _step(0, _at(28, 23, 30), "USER_INPUT", source="USER_EXPLICIT", content="please list the files " + "w" * 80),
        _step(1, _at(28, 23, 31), "PLANNER_RESPONSE", model="gemini-4-carbon-high", input_tokens=1000,
              cache_read=500, output_tokens=40, thinking="first I look " + "t" * 50,
              tool_calls=[{"name": "list_dir", "args": {"path": "/synthetic/" + "p" * 300}}]),
        _step(2, _at(28, 23, 32), "GENERIC", source="SYSTEM", content="file_a\nfile_b"),
        _step(3, _at(29, 9, 0), "CHECKPOINT", source="SYSTEM", content="summary of the work",
              input_tokens=3000, cache_read=0, output_tokens=200),
        _step(4, _at(29, 9, 1), "PLANNER_RESPONSE", model="gemini-4-flash", input_tokens=800, cache_read=2400,
              output_tokens=60, content="done"),
        _step(5, _at(29, 9, 2), "ERROR_MESSAGE", source="SYSTEM", status="ERROR", error="synthetic failure"),
    ])
    _session(conn, SID_B, [
        _step(0, _at(29, 10, 0), "USER_INPUT", source="USER_EXPLICIT", content="sub task"),
        _step(1, _at(29, 10, 1), "PLANNER_RESPONSE", model="gemini-4-carbon-high", input_tokens=100,
              cache_read=None, output_tokens=5, content="ok"),
    ], parent_session_id=SID_A, nesting_depth=1, title="Sub agent work")
    _session(conn, SID_A2, [
        _step(0, _at(20, 8, 0), "PLANNER_RESPONSE", model="gemini-4-carbon-high", input_tokens=50,
              cache_read=10, output_tokens=1),
    ], title="Old conversation")
    _session(conn, SID_C, [], title="No file yet")


def test_transcripts_lists_conversations_newest_last_step_first(conn):
    _transcript_data(conn)
    rows = report.transcripts(conn)
    assert [r["session_id"] for r in rows] == [SID_B, SID_A, SID_A2, SID_C]  # no steps = last
    b, a = rows[0], rows[1]
    assert b["parent_session_id"] == SID_A and b["title"] == "Sub agent work" and b["peak_context"] == 100
    assert a["model"] == "gemini-4-flash"  # the last model call, not the compaction after it
    assert (a["steps"], a["calls"], a["peak_context"], a["output_tokens"]) == (6, 3, 3200, 300)
    assert a["parent_session_id"] is None
    assert a["title"] == ("please list the files " + "w" * 80)[:60]  # no title: the first USER_INPUT
    assert rows[3]["steps"] == 0 and rows[3]["model"] is None and rows[3]["last"] == ""
    assert [r["session_id"] for r in report.transcripts(conn, 2)] == [SID_B, SID_A]


def test_match_sessions_by_id_or_prefix_of_eight(conn):
    _transcript_data(conn)
    assert report.match_sessions(conn, SID_B) == [SID_B]
    assert report.match_sessions(conn, SID_B[:8]) == [SID_B]
    assert report.match_sessions(conn, SID_C[:9]) == [SID_C]  # a session row without steps counts
    assert report.match_sessions(conn, "aaaaaaaa") == [SID_A, SID_A2]
    assert report.match_sessions(conn, SID_A[:13]) == [SID_A]
    assert report.match_sessions(conn, SID_B[:7]) == []  # too short for a prefix
    assert report.match_sessions(conn, "zzzzzzzz") == [] and report.match_sessions(conn, "  ") == []


def test_match_sessions_accepts_a_short_whole_id(conn):
    _session(conn, "s1", [_step(0, _at(29, 9), "USER_INPUT", content="hi")])
    assert report.match_sessions(conn, "s1") == ["s1"]


def test_transcript_lines_in_step_order(conn):
    _transcript_data(conn)
    lines = report.transcript(conn, SID_A, width=20)
    assert lines[0] == "=== {} · 6 steps".format(SID_A)
    heads = [line for line in lines if line.startswith("#")]
    assert [h.split()[0] for h in heads] == ["#0", "#1", "#2", "#3", "#4", "#5"]
    assert heads[0].endswith("USER_INPUT/DONE")
    assert heads[1].endswith("PLANNER_RESPONSE/DONE  gemini-4-carbon-high in=1000 cache=500 out=40")
    assert heads[3].endswith("CHECKPOINT/DONE  (compaction) in=3000 cache=0 out=200")
    assert heads[5].endswith("ERROR_MESSAGE/ERROR")
    at = lines.index(heads[0])
    assert lines[at + 1] == "    please list the file …"  # --width (20) applies to the body
    tool = next(line for line in lines if "[tool list_dir]" in line)
    assert tool.endswith(" …") and len(tool) < 60  # arguments cut too
    assert "    file_a file_b" in lines  # one line per body
    assert "    [error] synthetic failure" in lines
    assert not any("(thinking)" in line for line in lines)
    with_thinking = report.transcript(conn, SID_A, width=0, thinking=True)
    thinking_at = next(i for i, line in enumerate(with_thinking) if "(thinking) first I look" in line)
    assert with_thinking[thinking_at - 1].startswith("#1 ")
    assert [line for line in with_thinking if "(thinking)" not in line] == report.transcript(conn, SID_A, width=0)
    tool_all = next(line for line in with_thinking if "[tool list_dir]" in line)
    assert len(tool_all) < 260  # width 0 keeps whole bodies but still cuts tool arguments at 200
    assert report.transcript(conn, SID_C) == [] and report.transcript(conn, "missing") == []


def test_transcript_header_names_the_parent_and_title(conn):
    _transcript_data(conn)
    assert report.transcript(conn, SID_B)[0] == "=== {} · 2 steps · sub of {} · Sub agent work".format(SID_B, SID_A)


def test_usage_by_local_day_and_model_with_compaction(conn):
    _transcript_data(conn)
    rows = report.usage(conn, days=7, now=_at(29, 12))
    assert [(r["date"], r["key"]) for r in rows] == [
        ("2026-11-28", "gemini-4-carbon-high"),
        ("2026-11-29", "(compaction)"), ("2026-11-29", "gemini-4-carbon-high"), ("2026-11-29", "gemini-4-flash")]
    by = {(r["date"], r["key"]): r for r in rows}
    assert by[("2026-11-28", "gemini-4-carbon-high")] == {"date": "2026-11-28", "key": "gemini-4-carbon-high",
                                                          "calls": 1, "input_tokens": 1000, "cache_read": 500,
                                                          "output_tokens": 40}
    assert by[("2026-11-29", "(compaction)")]["output_tokens"] == 200
    assert by[("2026-11-29", "gemini-4-carbon-high")]["cache_read"] == 0  # NULL counts as 0
    assert report.usage_total(rows) == {"calls": 4, "input_tokens": 4900, "cache_read": 2900, "output_tokens": 305}
    # days=1 = since local midnight today; the 11-20 row is outside both windows.
    assert {r["date"] for r in report.usage(conn, days=1, now=_at(29, 12))} == {"2026-11-29"}
    assert len(report.usage(conn, days=30, now=_at(29, 12))) == 5


def test_usage_by_session(conn):
    _transcript_data(conn)
    rows = report.usage(conn, days=7, by="session", now=_at(29, 12))
    assert [(r["date"], r["key"], r["calls"]) for r in rows] == [
        ("2026-11-28", SID_A, 1), ("2026-11-29", SID_A, 2), ("2026-11-29", SID_B, 1)]
    with pytest.raises(ValueError):
        report.usage(conn, by="day")


def test_main_transcript_commands(kept, capsys, monkeypatch):
    _transcript_data(kept)
    assert report.main(["transcripts", "-n", "2"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert len(out) == 2 and SID_B in out[0] and "sub of aaaaaaaa  Sub agent work" in out[0]
    assert "steps=6" in out[1] and "calls=3" in out[1] and "peak_ctx=3200" in out[1] and "out=300" in out[1]
    assert report.main(["transcript", SID_B[:8]]) == 0
    out = capsys.readouterr().out
    assert out.startswith("=== " + SID_B) and "    ok" in out
    assert report.main(["transcript", SID_A, "--thinking", "--width", "5"]) == 0
    assert "(thinking) first …" in capsys.readouterr().out
    monkeypatch.setattr(report.time, "time", lambda: _at(29, 12))
    assert report.main(["usage"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert len(out) == 5 and "(compaction)" in out[1]
    assert out[-1].startswith("total") and "calls=4" in out[-1] and out[-1].endswith("out=305")
    assert report.main(["usage", "--days", "1", "--by", "session"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert len(out) == 3 and SID_A in out[0] and SID_B in out[1]


@pytest.mark.parametrize("argv, message", [
    (["transcript", "aaaaaaaa"], "more than one"),
    (["transcript", "aaaa"], "at least 8"),
    (["transcript", "zzzzzzzz"], "no collected conversation"),
    (["transcript", SID_C[:8]], "no collected steps"),
])
def test_main_transcript_cannot_pick_one_conversation(kept, capsys, argv, message):
    _transcript_data(kept)
    assert report.main(argv) == 1
    captured = capsys.readouterr()
    assert captured.out == "" and message in captured.err
    if message == "more than one":
        assert SID_A in captured.err and SID_A2 in captured.err


def test_main_usage_on_empty_tables_prints_a_zero_total(kept, capsys):
    assert report.main(["usage"]) == 0
    assert capsys.readouterr().out.splitlines() == [
        "total" + " " * 7 + " " * 36 + " calls=0     in=0           cache=0           out=0"]
    assert report.main(["transcripts"]) == 0 and capsys.readouterr().out == ""


@pytest.mark.parametrize("argv", [["transcripts"], ["transcript", SID_A], ["usage"], ["usage", "--by", "session"]])
def test_missing_transcript_tables_print_one_line_and_exit_1(tmp_path, monkeypatch, capsys, argv):
    connection = _old_schema(tmp_path / "old.sqlite")
    monkeypatch.setattr(report, "_conn", lambda: connection)
    try:
        assert report.main(argv) == 1
        captured = capsys.readouterr()
        assert captured.out == ""
        assert captured.err.count("\n") == 1 and "provider_transcript_steps" in captured.err
        assert "run docs/migrate-provider-tables.py" in captured.err
        assert report.main(["quota"]) == 0
    finally:
        sqlite3.Connection.close(connection)
