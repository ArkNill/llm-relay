"""Local-only Codex rollout collector (llm_relay.codex.ingest) tests.

Everything runs against isolated temporary SQLite databases (conftest forces
LLM_RELAY_DB to a temp file) and synthetic Codex homes built under tmp_path.
Never touches live PostgreSQL or any real user home directory.
"""

from __future__ import annotations

import ast
import json
import os
import signal
import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import pytest

from llm_relay.antigravity import store
from llm_relay.codex import PROVIDER, ingest
from llm_relay.proxy import db
from llm_relay.proxy.db import get_conn

NUL = chr(0)
REPLACEMENT = chr(0xFFFD)
LONE_SURROGATE = chr(0xD800)

SID_1 = "01a28d64-0000-7000-8000-000000000001"
SID_2 = "01a28d64-0000-7000-8000-000000000002"
SID_SUB = "01a28d64-0000-7000-8000-000000000003"

# Timestamps anchored safely in the past relative to wall clock (above QUOTA_TS_MIN=2020-01-01).
BASE_EPOCH = 1770000000.0  # 2026-02-02T02:40:00Z
_MTIME = [1770000000_000_000_000]


@pytest.fixture(autouse=True)
def _sqlite_only():
    assert not db._USE_PG


@pytest.fixture(autouse=True)
def _fresh_warning_memory():
    ingest._last_warned.clear()
    yield
    ingest._last_warned.clear()


@pytest.fixture
def conn(tmp_path):
    connection = get_conn(tmp_path / "codex-ingest.db")
    store.ensure_schema(connection)
    yield connection
    connection.close()


@pytest.fixture
def home(tmp_path):
    root = tmp_path / "codex-home"
    (root / "sessions" / "2026" / "12" / "19").mkdir(parents=True)
    return root


def _iso(offset_s: float = 0.0) -> str:
    return datetime.fromtimestamp(BASE_EPOCH + offset_s, tz=timezone.utc).isoformat().replace("+00:00", "Z")


def _line(obj) -> bytes:
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def _write_rollout(root: Path, filename: str, lines, *, trailing_newline: bool = True,
                   subdir: str = "2026/12/19", mtime_ns: Optional[int] = None) -> Path:
    target = root / "sessions" / subdir / filename
    target.parent.mkdir(parents=True, exist_ok=True)
    raw_lines = [_line(item) if not isinstance(item, bytes) else item for item in lines]
    body = b"\n".join(raw_lines) + (b"\n" if trailing_newline else b"")
    target.write_bytes(body)
    if mtime_ns is None:
        _MTIME[0] += 10 ** 9
        mtime_ns = _MTIME[0]
    os.utime(str(target), ns=(mtime_ns, mtime_ns))
    return target


def _rows(connection, table: str, order: str = "id"):
    return [dict(r) for r in connection.execute("SELECT * FROM {} ORDER BY {}".format(table, order)).fetchall()]


def _steps(connection, session_id: Optional[str] = None):
    if session_id is None:
        return _rows(connection, "provider_transcript_steps", "session_id, step_index")
    rows = connection.execute(
        "SELECT * FROM provider_transcript_steps WHERE provider = ? AND session_id = ? ORDER BY step_index",
        (PROVIDER, session_id),
    ).fetchall()
    return [dict(r) for r in rows]


def _quota(connection):
    return _rows(connection, "provider_quota", "ts, bucket_id, id")


def _make_0179_rollout(sid: str = SID_1, *, base_offset: float = 0.0):
    """Build a realistic synthetic Codex 0.179.0 rollout covering all major event types."""
    big_instructions = "You are Codex. " + ("instruction-padding " * 600)
    big_state = {
        "model": {"model": "gpt-6.3-astra", "instructions": "deadbeef"},
        "permissions": {"instructions": "cafebabe", "approved_command_prefixes": []},
        "host_skills": {"body": "skill-text " * 400, "includeInstructions": True},
    }
    return [
        {
            "timestamp": _iso(base_offset + 0.0),
            "ordinal": 0,
            "type": "session_meta",
            "payload": {
                "id": sid,
                "session_id": sid,
                "timestamp": _iso(base_offset + 0.0),
                "cwd": "/workspace/demo-project",
                "runtime_workspace_roots": ["/workspace/demo-project"],
                "originator": "codex_exec",
                "cli_version": "0.179.0",
                "source": "exec",
                "thread_source": "user",
                "model_provider": "openai",
                "base_instructions": {
                    "text": big_instructions,
                    "provenance": {"type": "model", "model": "gpt-6.3-astra"},
                },
                "history_mode": "paginated",
            },
        },
        {
            "timestamp": _iso(base_offset + 0.1),
            "ordinal": 1,
            "type": "event_msg",
            "payload": {
                "type": "task_started",
                "turn_id": "turn-1",
                "root_turn_id": "turn-1",
                "started_at": int(BASE_EPOCH + base_offset),
                "model_context_window": 258400,
                "collaboration_mode_kind": "default",
            },
        },
        {
            "timestamp": _iso(base_offset + 0.2),
            "ordinal": 2,
            "type": "response_item",
            "payload": {
                "type": "additional_tools",
                "id": "at_1",
                "role": "developer",
                "tools": [
                    {
                        "type": "namespace",
                        "name": "functions",
                        "description": "Large description " * 200,
                        "tools": [
                            {"type": "custom", "name": "exec", "description": "desc " * 200},
                            {"type": "function", "name": "wait", "parameters": {"type": "object"}},
                        ],
                    },
                    {
                        "type": "namespace",
                        "name": "clock",
                        "tools": [{"type": "function", "name": "sleep"}],
                    },
                    {"type": "function", "name": "standalone_tool"},
                ],
            },
        },
        {
            "timestamp": _iso(base_offset + 0.3),
            "ordinal": 3,
            "type": "world_state",
            "payload": {"full": True, "state": big_state},
        },
        {
            "timestamp": _iso(base_offset + 0.4),
            "ordinal": 4,
            "type": "turn_context",
            "payload": {
                "turn_id": "turn-1",
                "root_turn_id": "turn-1",
                "cwd": "/workspace/demo-project",
                "approval_policy": "never",
                "model": "gpt-6.3-astra",
                "effort": "high",
                "summary": "concise",
                "sandbox_policy": {"type": "read-only"},
            },
        },
        {
            "timestamp": _iso(base_offset + 0.5),
            "ordinal": 5,
            "type": "event_msg",
            "payload": {
                "type": "thread_settings_applied",
                "thread_id": sid,
                "thread_settings": {"model": "gpt-6.3-astra", "reasoning_effort": "high"},
            },
        },
        # Harness-injected user-role context (must NOT become session title/preview)
        {
            "timestamp": _iso(base_offset + 0.6),
            "ordinal": 6,
            "type": "response_item",
            "payload": {
                "type": "message",
                "id": "msg_harness",
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "# AGENTS.md instructions\n\n<INSTRUCTIONS>\nSynthetic"},
                    {"type": "input_text", "text": "<environment_context><cwd>/workspace/demo-project</cwd>"},
                ],
                "internal_chat_message_metadata_passthrough": {
                    "turn_id": "turn-1",
                    "content_item_kinds": ["agents_md.instructions", "environments.environment_context"],
                },
            },
        },
        # Real first user prompt
        {
            "timestamp": _iso(base_offset + 0.7),
            "ordinal": 7,
            "type": "response_item",
            "payload": {
                "type": "message",
                "id": "msg_user_1",
                "role": "user",
                "content": [{"type": "input_text", "text": "Reply with OK1 only"}],
                "internal_chat_message_metadata_passthrough": {
                    "turn_id": "turn-1",
                    "content_item_kinds": ["user.text"],
                },
            },
        },
        {
            "timestamp": _iso(base_offset + 0.8),
            "ordinal": 8,
            "type": "event_msg",
            "payload": {
                "type": "item_completed",
                "thread_id": sid,
                "turn_id": "turn-1",
                "item": {
                    "type": "UserMessage",
                    "id": "item_u1",
                    "content": [{"type": "text", "text": "Reply with OK1 only"}],
                },
            },
        },
        {
            "timestamp": _iso(base_offset + 0.9),
            "ordinal": 9,
            "type": "response_item",
            "payload": {"type": "configuration_update", "reasoning": {"effort": "high"}},
        },
        {
            "timestamp": _iso(base_offset + 1.0),
            "ordinal": 10,
            "type": "response_item",
            "payload": {
                "type": "reasoning",
                "id": "rs_1",
                "summary": [{"type": "summary_text", "text": "Brief thought"}],
                "encrypted_content": "gAAAA" + ("X" * 2000),
            },
        },
        {
            "timestamp": _iso(base_offset + 1.1),
            "ordinal": 11,
            "type": "response_item",
            "payload": {
                "type": "function_call",
                "id": "fc_1",
                "call_id": "call_1",
                "name": "shell_command",
                "arguments": '{"command":"echo hi"}',
                "status": "completed",
            },
        },
        {
            "timestamp": _iso(base_offset + 1.2),
            "ordinal": 12,
            "type": "response_item",
            "payload": {
                "type": "function_call_output",
                "call_id": "call_1",
                "output": "hi\n",
            },
        },
        {
            "timestamp": _iso(base_offset + 1.3),
            "ordinal": 13,
            "type": "response_item",
            "payload": {
                "type": "custom_tool_call",
                "id": "ctc_1",
                "call_id": "call_2",
                "name": "apply_patch",
                "input": "*** Begin Patch\n*** End Patch",
                "status": "completed",
            },
        },
        {
            "timestamp": _iso(base_offset + 1.4),
            "ordinal": 14,
            "type": "response_item",
            "payload": {
                "type": "web_search_call",
                "id": "ws_1",
                "status": "completed",
                "action": {"type": "search", "query": "codex rollout schema"},
            },
        },
        {
            "timestamp": _iso(base_offset + 1.5),
            "ordinal": 15,
            "type": "event_msg",
            "payload": {
                "type": "item_completed",
                "thread_id": sid,
                "turn_id": "turn-1",
                "item": {
                    "type": "AgentMessage",
                    "id": "msg_asst_1",
                    "content": [{"type": "Text", "text": "OK1"}],
                    "phase": "final_answer",
                },
                "content_token_count": 3,
            },
        },
        {
            "timestamp": _iso(base_offset + 1.6),
            "ordinal": 16,
            "type": "response_item",
            "payload": {
                "type": "message",
                "status": "completed",
                "id": "msg_asst_1",
                "role": "assistant",
                "phase": "final_answer",
                "content": [{"type": "output_text", "text": "OK1"}],
            },
        },
        {
            "timestamp": _iso(base_offset + 2.0),
            "ordinal": 17,
            "type": "token_usage_record",
            "payload": {
                "thread_id": sid,
                "turn_id": "turn-1",
                "session_id": sid,
                "root_turn_id": "turn-1",
                "response_id": "resp_1",
                "model": "gpt-6.3-astra",
                "usage": {
                    "input_tokens": 11465,
                    "cached_input_tokens": 9472,
                    "cache_write_input_tokens": 0,
                    "output_tokens": 26,
                    "reasoning_output_tokens": 20,
                    "total_tokens": 11491,
                },
                "thread_token_usage": {
                    "input_tokens": 11465,
                    "cached_input_tokens": 9472,
                    "cache_write_input_tokens": 0,
                    "output_tokens": 26,
                    "reasoning_output_tokens": 20,
                    "total_tokens": 11491,
                },
            },
        },
        {
            "timestamp": _iso(base_offset + 2.0),
            "ordinal": 18,
            "type": "event_msg",
            "payload": {
                "type": "token_count",
                "info": {
                    "total_token_usage": {
                        "input_tokens": 11465,
                        "cached_input_tokens": 9472,
                        "cache_write_input_tokens": 0,
                        "output_tokens": 26,
                        "reasoning_output_tokens": 20,
                        "total_tokens": 11491,
                    },
                    "last_token_usage": {
                        "input_tokens": 11465,
                        "cached_input_tokens": 9472,
                        "cache_write_input_tokens": 0,
                        "output_tokens": 26,
                        "reasoning_output_tokens": 20,
                        "total_tokens": 11491,
                    },
                    "last_usage_includes_reasoning": True,
                    "model_context_window": 258400,
                },
                "rate_limits": {
                    "limit_id": "codex",
                    "limit_name": None,
                    "primary": {
                        "used_percent": 12.5,
                        "window_minutes": 10080,
                        "resets_at": 1798271327,
                    },
                    "secondary": None,
                    "plan_type": "pro",
                },
            },
        },
        {
            "timestamp": _iso(base_offset + 2.1),
            "ordinal": 19,
            "type": "event_msg",
            "payload": {
                "type": "task_complete",
                "turn_id": "turn-1",
                "root_turn_id": "turn-1",
                "last_agent_message": "OK1",
                "duration_ms": 2100,
                "time_to_first_token_ms": 500,
            },
        },
    ]


# ── Parsing & 0.179.0 schema coverage ──


def test_0179_rollout_full_ingest_and_no_double_counting(conn, home):
    lines = _make_0179_rollout(SID_1)
    _write_rollout(home, "rollout-2026-12-19T17-22-05-{}.jsonl".format(SID_1), lines)

    counters = ingest.run_pass(conn, home)
    assert counters["files"] == 1
    assert counters["files_read"] == 1
    assert counters["files_changed"] == 1
    assert counters["steps_inserted"] == len(lines)
    assert counters["steps_updated"] == 0
    assert counters["sessions_written"] == 1
    assert counters["quota_rows"] == 1
    assert (counters["bad_lines"], counters["dup_steps"], counters["unknown_types"],
            counters["unknown_keys"], counters["quota_errors"], counters["errors"]) == (0, 0, 0, 0, 0, 0)

    sessions = _rows(conn, "provider_transcript_sessions")
    assert len(sessions) == 1
    sess = sessions[0]
    assert sess["provider"] == PROVIDER
    assert sess["session_id"] == SID_1
    assert sess["agent_name"] == "0.179.0"
    assert sess["conv_source"] == "exec/0.179.0"
    assert sess["workspace_uris"] == "/workspace/demo-project"
    assert sess["title"] == "Reply with OK1 only"
    assert sess["preview"] == "Reply with OK1 only"
    assert sess["status"] == "completed"
    assert sess["steps"] == len(lines)
    assert sess["last_user_input_time"] is not None

    steps = {row["step_index"]: row for row in _steps(conn, SID_1)}
    assert len(steps) == len(lines)

    # session_meta compacted base_instructions instead of storing 10KB+ raw text
    meta_extra = json.loads(steps[0]["extra"])
    assert meta_extra["base_instructions_chars"] > 10000
    assert "instruction-padding" not in steps[0]["extra"]

    # additional_tools compacted to tool_count / tool_names without schemas
    tools_extra = json.loads(steps[2]["extra"])
    assert tools_extra["tool_count"] == 4
    assert tools_extra["tool_names"] == ["functions.exec", "functions.wait", "clock.sleep", "standalone_tool"]
    assert tools_extra["namespaces"] == ["functions", "clock"]
    assert "Large description" not in steps[2]["extra"]

    # world_state compacted to {"full": ..., "state_bytes": ..., "state_keys": ...}
    ws_extra = json.loads(steps[3]["extra"])
    assert ws_extra["full"] is True
    assert ws_extra["state_bytes"] > 4000
    assert ws_extra["state_keys"] == ["host_skills", "model", "permissions"]
    assert "skill-text" not in steps[3]["extra"]

    # turn_context tracked model + effort + sandbox_policy
    tc_extra = json.loads(steps[4]["extra"])
    assert steps[4]["model"] == "gpt-6.3-astra"
    assert tc_extra["effort"] == "high"
    assert tc_extra["sandbox_policy"] == {"type": "read-only"}

    # response_item subtypes
    assert steps[7]["source"] == "user" and steps[7]["content"] == "Reply with OK1 only"
    assert steps[10]["thinking"] == "Brief thought"
    assert json.loads(steps[10]["extra"])["has_encrypted_content"] is True
    assert "gAAAA" not in steps[10]["extra"]
    assert json.loads(steps[11]["tool_calls"])[0]["name"] == "shell_command"
    assert steps[12]["source"] == "tool" and steps[12]["content"] == "hi\n"
    assert json.loads(steps[13]["tool_calls"])[0]["type"] == "custom_tool_call"
    assert json.loads(steps[13]["tool_calls"])[0]["name"] == "apply_patch"
    assert json.loads(steps[14]["tool_calls"])[0]["type"] == "web_search_call"
    assert steps[16]["source"] == "assistant" and steps[16]["content"] == "OK1"

    # token_usage_record (step 17) + token_count (step 18): exact counts, zero double counting!
    assert (steps[17]["input_tokens"], steps[17]["cache_read"], steps[17]["output_tokens"]) == (11465, 9472, 26)
    assert steps[17]["model"] == "gpt-6.3-astra"
    assert json.loads(steps[17]["extra"])["reasoning_output_tokens"] == 20
    assert (steps[18]["input_tokens"], steps[18]["cache_read"], steps[18]["output_tokens"]) == (None, None, None)
    tc18_extra = json.loads(steps[18]["extra"])
    assert tc18_extra["deduped"] is True
    assert tc18_extra["model_context_window"] == 258400
    assert tc18_extra["reasoning_output_tokens"] == 20

    # Aggregate SQL sum matches exact single-turn usage
    totals = conn.execute(
        "SELECT SUM(input_tokens), SUM(cache_read), SUM(output_tokens) FROM provider_transcript_steps"
        " WHERE provider = ? AND session_id = ?",
        (PROVIDER, SID_1),
    ).fetchone()
    assert tuple(totals) == (11465, 9472, 26)

    # Single-window Pro quota row
    qrows = _quota(conn)
    assert len(qrows) == 1
    assert qrows[0]["provider"] == PROVIDER
    assert qrows[0]["bucket_id"] == "codex:primary"
    assert qrows[0]["quota_window"] == "weekly"
    assert qrows[0]["group_name"] == "pro"
    assert qrows[0]["display_name"] is None
    assert qrows[0]["remaining_fraction"] == pytest.approx(0.875)
    assert qrows[0]["reset_time"] == "2026-12-26T07:48:47Z"


def test_legacy_token_count_reasoning_addition_and_dedup(conn, home):
    """Legacy rollouts without token_usage_record count tokens on token_count and skip duplicate snapshots."""
    lines = [
        {"timestamp": _iso(0), "type": "turn_context", "payload": {"model": "o4-mini", "effort": "medium"}},
        # No last_usage_includes_reasoning, no total_tokens -> output_tokens + reasoning_output_tokens
        {
            "timestamp": _iso(1),
            "type": "event_msg",
            "payload": {
                "type": "token_count",
                "info": {
                    "last_token_usage": {
                        "input_tokens": 500,
                        "cached_input_tokens": 100,
                        "output_tokens": 40,
                        "reasoning_output_tokens": 30,
                    },
                    "total_token_usage": {
                        "input_tokens": 500,
                        "cached_input_tokens": 100,
                        "output_tokens": 40,
                        "reasoning_output_tokens": 30,
                    },
                    "model_context_window": 200000,
                },
            },
        },
        # Duplicate token_count with identical total_token_usage -> must NOT double count
        {
            "timestamp": _iso(2),
            "type": "event_msg",
            "payload": {
                "type": "token_count",
                "info": {
                    "last_token_usage": {
                        "input_tokens": 500,
                        "cached_input_tokens": 100,
                        "output_tokens": 40,
                        "reasoning_output_tokens": 30,
                    },
                    "total_token_usage": {
                        "input_tokens": 500,
                        "cached_input_tokens": 100,
                        "output_tokens": 40,
                        "reasoning_output_tokens": 30,
                    },
                    "model_context_window": 200000,
                },
            },
        },
        # Explicit last_usage_includes_reasoning=False -> output + reasoning
        {
            "timestamp": _iso(3),
            "type": "event_msg",
            "payload": {
                "type": "token_count",
                "info": {
                    "last_token_usage": {
                        "input_tokens": 200,
                        "cached_input_tokens": 50,
                        "output_tokens": 10,
                        "reasoning_output_tokens": 15,
                    },
                    "total_token_usage": {
                        "input_tokens": 700,
                        "cached_input_tokens": 150,
                        "output_tokens": 50,
                        "reasoning_output_tokens": 45,
                    },
                    "last_usage_includes_reasoning": False,
                },
            },
        },
        # Rate-limit-only token_count (info=None)
        {
            "timestamp": _iso(4),
            "type": "event_msg",
            "payload": {"type": "token_count", "info": None, "rate_limits": None},
        },
    ]
    _write_rollout(home, "rollout-no-meta.jsonl", lines)

    counters = ingest.run_pass(conn, home)
    assert counters["steps_inserted"] == 5 and counters["errors"] == 0

    sess = _rows(conn, "provider_transcript_sessions")[0]
    assert sess["session_id"] == "rollout-no-meta"  # fallback to filename stem
    assert sess["agent_name"] == "codex-cli"

    steps = {r["step_index"]: r for r in _steps(conn, "rollout-no-meta")}
    assert (steps[1]["input_tokens"], steps[1]["cache_read"], steps[1]["output_tokens"]) == (500, 100, 70)
    assert steps[1]["model"] == "o4-mini"
    assert json.loads(steps[1]["extra"])["reasoning_output_tokens"] == 30
    assert json.loads(steps[1]["extra"])["model_context_window"] == 200000
    assert (steps[2]["input_tokens"], steps[2]["cache_read"], steps[2]["output_tokens"]) == (None, None, None)
    assert json.loads(steps[2]["extra"])["deduped"] is True
    assert (steps[3]["input_tokens"], steps[3]["cache_read"], steps[3]["output_tokens"]) == (200, 50, 25)
    assert (steps[4]["input_tokens"], steps[4]["cache_read"], steps[4]["output_tokens"]) == (None, None, None)


def test_event_msg_user_agent_reasoning_and_subagent_meta(conn, home):
    lines = [
        {
            "timestamp": _iso(0),
            "type": "session_meta",
            "payload": {
                "id": SID_SUB,
                "cwd": "/workspace/sub",
                "cli_version": "0.179.0",
                "source": {
                    "subagent": {
                        "thread_spawn": {"parent_thread_id": SID_1, "depth": 1},
                    },
                },
            },
        },
        {
            "timestamp": _iso(1),
            "type": "event_msg",
            "payload": {"type": "user_message", "message": "Inspect the module", "images": ["img1"]},
        },
        {
            "timestamp": _iso(2),
            "type": "event_msg",
            "payload": {"type": "agent_reasoning", "text": "Checking imports"},
        },
        {
            "timestamp": _iso(3),
            "type": "event_msg",
            "payload": {"type": "agent_message", "message": "All clean."},
        },
        {
            "timestamp": _iso(4),
            "type": "event_msg",
            "payload": {"type": "turn_aborted", "reason": "interrupted"},
        },
        {
            "timestamp": _iso(5),
            "type": "response_item",
            "payload": {
                "type": "message",
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "Look at this"},
                    {"type": "input_image", "image_url": "data:image/png;base64,AAAA"},
                ],
            },
        },
    ]
    _write_rollout(home, "rollout-2026-12-19T17-22-05-{}.jsonl".format(SID_SUB), lines)
    ingest.run_pass(conn, home)

    sess = _rows(conn, "provider_transcript_sessions")[0]
    assert sess["parent_session_id"] == SID_1
    assert sess["nesting_depth"] == 1
    assert sess["conv_source"] == "subagent/0.179.0"
    assert sess["title"] == "Inspect the module"
    assert sess["status"] == "aborted"

    steps = {r["step_index"]: r for r in _steps(conn, SID_SUB)}
    assert steps[1]["source"] == "user" and steps[1]["content"] == "Inspect the module"
    assert json.loads(steps[1]["media"]) == [{"type": "images", "count": 1}]
    assert steps[2]["source"] == "assistant" and steps[2]["thinking"] == "Checking imports"
    assert steps[3]["source"] == "assistant" and steps[3]["content"] == "All clean."
    assert steps[4]["status"] == "aborted" and steps[4]["error"] == "interrupted"
    media5 = json.loads(steps[5]["media"])
    assert media5[0]["type"] == "input_image" and "data_uri_bytes" in media5[0]
    assert "AAAA" not in steps[5]["media"]


# ── Cursor skipping, partial tail, idempotency ──


def test_cursor_skip_for_standard_and_custom_filenames(conn, home, monkeypatch):
    _write_rollout(home, "rollout-2026-12-19T17-22-05-{}.jsonl".format(SID_1), _make_0179_rollout(SID_1)[:4])
    _write_rollout(home, "rollout-custom-name.jsonl", _make_0179_rollout(SID_2)[:4])

    first = ingest.run_pass(conn, home)
    assert (first["files"], first["files_read"], first["files_changed"], first["sessions_written"]) == (2, 2, 2, 2)

    reads = []
    real_read = ingest._read_bytes

    def spy_read(path):
        reads.append(path)
        return real_read(path)

    monkeypatch.setattr(ingest, "_read_bytes", spy_read)
    second = ingest.run_pass(conn, home)
    assert (second["files"], second["files_read"], second["files_changed"],
            second["steps_inserted"], second["sessions_written"]) == (2, 0, 0, 0, 0)
    assert reads == []

    # --full reads both files, writes nothing because hashes & metadata match
    full_pass = ingest.run_pass(conn, home, full=True)
    assert (full_pass["files"], full_pass["files_read"], full_pass["files_changed"],
            full_pass["steps_inserted"], full_pass["steps_updated"], full_pass["sessions_written"]) == (
        2, 2, 0, 0, 0, 0)
    assert len(reads) == 2


def test_partial_tail_holds_cursor_until_completed_or_settled(conn, home):
    lines = _make_0179_rollout(SID_1)[:3]
    fresh_ns = int(time.time() * 1e9)
    path = _write_rollout(
        home, "rollout-2026-12-19T17-22-05-{}.jsonl".format(SID_1),
        lines, trailing_newline=False, mtime_ns=fresh_ns,
    )

    p1 = ingest.run_pass(conn, home)
    assert (p1["partial_tail"], p1["steps_inserted"], p1["sessions_written"]) == (1, 2, 1)
    sess = _rows(conn, "provider_transcript_sessions")[0]
    assert sess["file_size"] is None and sess["file_mtime_ns"] is None

    # Same file still fresh: re-read because cursor did not advance, nothing inserted
    p2 = ingest.run_pass(conn, home)
    assert (p2["partial_tail"], p2["files_read"], p2["steps_inserted"], p2["sessions_written"]) == (1, 1, 0, 0)

    # Age file past TAIL_GRACE_SECONDS: tail is now accepted and cursor advances
    old_ns = int((time.time() - ingest.TAIL_GRACE_SECONDS - 10.0) * 1e9)
    os.utime(str(path), ns=(old_ns, old_ns))
    p3 = ingest.run_pass(conn, home)
    assert (p3["partial_tail"], p3["steps_inserted"], p3["sessions_written"]) == (0, 1, 1)
    sess = _rows(conn, "provider_transcript_sessions")[0]
    assert sess["file_size"] == path.stat().st_size and sess["file_mtime_ns"] == old_ns

    # Next pass skips completely
    p4 = ingest.run_pass(conn, home)
    assert (p4["files_read"], p4["steps_inserted"]) == (0, 0)


def test_idempotency_updates_changed_line_and_never_deletes_missing_steps(conn, home):
    lines = _make_0179_rollout(SID_1)[:5]
    fname = "rollout-2026-12-19T17-22-05-{}.jsonl".format(SID_1)
    _write_rollout(home, fname, lines)
    assert ingest.run_pass(conn, home)["steps_inserted"] == 5

    # Modify step 4 and drop step 3 from file: step 4 updates, step 3 is kept (never deleted!)
    modified = [lines[0], lines[1], lines[2], dict(lines[4], payload=dict(lines[4]["payload"], effort="low"))]
    _write_rollout(home, fname, modified)
    p2 = ingest.run_pass(conn, home)
    assert (p2["steps_inserted"], p2["steps_updated"], p2["missing_in_file"]) == (0, 1, 1)
    steps = {r["step_index"]: r for r in _steps(conn, SID_1)}
    assert len(steps) == 5  # step 3 kept!
    assert json.loads(steps[4]["extra"])["effort"] == "low"

    # Re-run unchanged -> complete no-op
    p3 = ingest.run_pass(conn, home)
    assert (p3["files_read"], p3["steps_inserted"], p3["steps_updated"], p3["sessions_written"]) == (0, 0, 0, 0)


def test_bad_lines_duplicate_ordinals_and_unknown_types_or_keys(conn, home):
    lines = [
        b"not json at all",
        b"[]",
        _line({"timestamp": _iso(0), "ordinal": 0, "type": "session_meta", "payload": {"id": SID_1}}),
        _line({"timestamp": _iso(1), "ordinal": 1, "type": "brand_new_event", "extra_top": 42, "payload": {"a": 1}}),
        # Duplicate ordinal 1: later line wins
        _line({"timestamp": _iso(2), "ordinal": 1, "type": "turn_context", "payload": {"model": "gpt-6.3-astra"}}),
    ]
    _write_rollout(home, "rollout-2026-12-19T17-22-05-{}.jsonl".format(SID_1), lines)

    counters = ingest.run_pass(conn, home)
    assert counters["bad_lines"] == 2
    assert counters["dup_steps"] == 1
    assert counters["unknown_types"] == 1
    assert counters["unknown_keys"] == 1
    assert counters["steps_inserted"] == 2
    steps = {r["step_index"]: r for r in _steps(conn, SID_1)}
    assert steps[1]["step_type"] == "turn_context"


# ── Quota: Pro single-window, dual-window, clamping, thinning ──


def test_quota_pro_single_window_and_dual_window_and_custom_window(conn, home):
    lines = [
        {"timestamp": _iso(0), "ordinal": 0, "type": "session_meta", "payload": {"id": SID_1}},
        # Dual-window plan: primary 300m -> 5h, secondary 10080m -> weekly
        {
            "timestamp": _iso(10),
            "ordinal": 1,
            "type": "event_msg",
            "payload": {
                "type": "token_count",
                "info": None,
                "rate_limits": {
                    "limit_id": "codex_plus",
                    "limit_name": "Codex Plus",
                    "plan_type": "plus",
                    "primary": {"used_percent": 25.0, "window_minutes": 300, "resets_at": 1770018000},
                    "secondary": {"used_percent": 40.0, "window_minutes": 10080, "resets_at": 1770604800},
                },
            },
        },
        # Single-window Pro + custom window & clamping out-of-bounds used_percent
        {
            "timestamp": _iso(20),
            "ordinal": 2,
            "type": "event_msg",
            "payload": {
                "type": "token_count",
                "info": None,
                "rate_limits": {
                    "limit_id": None,  # defaults to "codex"
                    "limit_name": None,
                    "plan_type": "pro",
                    "primary": {"used_percent": 115.0, "window_minutes": 10080, "resets_at": 1770604800},
                    "secondary": None,
                },
            },
        },
        {
            "timestamp": _iso(30),
            "ordinal": 3,
            "type": "event_msg",
            "payload": {
                "type": "token_count",
                "info": None,
                "rate_limits": {
                    "limit_id": "custom",
                    "limit_name": "Custom",
                    "plan_type": "enterprise",
                    "primary": {"used_percent": -5.0, "window_minutes": 60, "resets_at": 0},
                },
            },
        },
    ]
    _write_rollout(home, "rollout-2026-12-19T17-22-05-{}.jsonl".format(SID_1), lines)
    counters = ingest.run_pass(conn, home)
    assert counters["quota_rows"] == 4 and counters["quota_errors"] == 0

    by_bucket = {r["bucket_id"]: r for r in _quota(conn)}
    assert set(by_bucket) == {"codex_plus:primary", "codex_plus:secondary", "codex:primary", "custom:primary"}

    assert by_bucket["codex_plus:primary"]["quota_window"] == "5h"
    assert by_bucket["codex_plus:primary"]["remaining_fraction"] == pytest.approx(0.75)
    assert by_bucket["codex_plus:primary"]["group_name"] == "plus"
    assert by_bucket["codex_plus:primary"]["display_name"] == "Codex Plus"
    assert by_bucket["codex_plus:primary"]["reset_time"] == "2026-02-02T07:40:00Z"

    assert by_bucket["codex_plus:secondary"]["quota_window"] == "weekly"
    assert by_bucket["codex_plus:secondary"]["remaining_fraction"] == pytest.approx(0.60)

    assert by_bucket["codex:primary"]["quota_window"] == "weekly"
    assert by_bucket["codex:primary"]["remaining_fraction"] == 0.0  # clamped from -0.15
    assert by_bucket["codex:primary"]["group_name"] == "pro"

    assert by_bucket["custom:primary"]["quota_window"] == "60m"
    assert by_bucket["custom:primary"]["remaining_fraction"] == 1.0  # clamped from 1.05
    assert by_bucket["custom:primary"]["reset_time"] is None  # epoch 0 ignored


def test_quota_thinning_rules_within_and_across_passes(conn, home):
    def rl_event(ordinal: int, offset_s: float, used_percent: float):
        return {
            "timestamp": _iso(offset_s),
            "ordinal": ordinal,
            "type": "event_msg",
            "payload": {
                "type": "token_count",
                "info": None,
                "rate_limits": {
                    "limit_id": "codex",
                    "plan_type": "pro",
                    "primary": {"used_percent": used_percent, "window_minutes": 10080, "resets_at": 1770604800},
                    "secondary": None,
                },
            },
        }

    lines = [
        {"timestamp": _iso(0), "ordinal": 0, "type": "session_meta", "payload": {"id": SID_1}},
        rl_event(1, 0.0, 10.0),     # rem=0.90 -> first row: RECORD
        rl_event(2, 60.0, 10.0),    # rem=0.90 -> identical: SKIP
        rl_event(3, 120.0, 10.5),   # rem=0.895 -> delta 0.005 < 0.01, dt=120 < 300: SKIP
        rl_event(4, 300.0, 10.5),   # rem=0.895 -> delta 0.005 >= 1e-6, dt=300 >= 300: RECORD
        rl_event(5, 650.0, 10.5),   # rem=0.895 -> identical even after 350s: SKIP
        rl_event(6, 660.0, 11.5),   # rem=0.885 -> delta 0.01 >= 0.01: RECORD immediately
        rl_event(7, 970.0, 11.50000001),  # delta 1e-10 < QUOTA_SAME_VALUE (1e-6): SKIP
    ]
    _write_rollout(home, "rollout-2026-12-19T17-22-05-{}.jsonl".format(SID_1), lines)

    # Dry-run predicts exact thinned count without writing
    dry = ingest.run_pass(conn, home, dry_run=True)
    assert dry["quota_rows"] == 3
    assert _quota(conn) == []

    real = ingest.run_pass(conn, home)
    assert real["quota_rows"] == 3
    qrows = _quota(conn)
    assert [round(r["remaining_fraction"], 4) for r in qrows] == [0.9, 0.895, 0.885]
    assert [r["ts"] - BASE_EPOCH for r in qrows] == [0.0, 300.0, 660.0]

    # Full re-run writes zero additional quota rows
    again = ingest.run_pass(conn, home, full=True)
    assert again["quota_rows"] == 0


def test_quota_nul_surrogate_and_out_of_range_timestamp(conn, home):
    lines = [
        {"timestamp": _iso(0), "ordinal": 0, "type": "session_meta", "payload": {"id": SID_1}},
        {
            "timestamp": _iso(10),
            "ordinal": 1,
            "type": "event_msg",
            "payload": {
                "type": "token_count",
                "info": None,
                "rate_limits": {
                    "limit_id": "odd" + NUL + LONE_SURROGATE,
                    "plan_type": "pro",
                    "primary": {"used_percent": 20.0, "window_minutes": 10080},
                },
            },
        },
        {
            "timestamp": _iso(400),
            "ordinal": 2,
            "type": "event_msg",
            "payload": {
                "type": "token_count",
                "info": None,
                "rate_limits": {
                    "limit_id": "odd" + NUL + LONE_SURROGATE,
                    "plan_type": "pro",
                    "primary": {"used_percent": 20.0, "window_minutes": 10080},
                },
            },
        },
        # Pre-2020 timestamp -> counted in quota_errors, not written
        {
            "timestamp": "2019-01-01T00:00:00Z",
            "ordinal": 3,
            "type": "event_msg",
            "payload": {
                "type": "token_count",
                "info": None,
                "rate_limits": {
                    "limit_id": "old",
                    "primary": {"used_percent": 5.0, "window_minutes": 300},
                },
            },
        },
    ]
    _write_rollout(home, "rollout-2026-12-19T17-22-05-{}.jsonl".format(SID_1), lines)
    counters = ingest.run_pass(conn, home)
    assert counters["quota_rows"] == 1
    assert counters["quota_errors"] == 1
    qrows = _quota(conn)
    assert len(qrows) == 1
    assert qrows[0]["bucket_id"] == "odd" + REPLACEMENT + REPLACEMENT + ":primary"


# ── Multi-root resolution & safety ──


def test_default_roots_precedence_and_multi_root_env(tmp_path, monkeypatch):
    r1 = tmp_path / "r1"
    r2 = tmp_path / "r2"
    r3 = tmp_path / "r3"

    monkeypatch.setenv("LLM_RELAY_CODEX_HOME", os.pathsep.join([str(r1), str(r2), str(r1), ""]))
    monkeypatch.setenv("CODEX_HOME", str(r3))
    assert ingest.default_roots() == [r1.resolve(), r2.resolve()]

    monkeypatch.delenv("LLM_RELAY_CODEX_HOME")
    assert ingest.default_roots() == [r3.resolve()]

    monkeypatch.delenv("CODEX_HOME")
    assert ingest.default_roots() == [Path("~/.codex").expanduser().resolve()]


def test_multi_root_ingest_collects_both_and_ignores_sqlite_or_auth(conn, tmp_path):
    root_a = tmp_path / "codex-a"
    root_b = tmp_path / "codex-b"
    _write_rollout(root_a, "rollout-2026-12-19T17-22-05-{}.jsonl".format(SID_1), _make_0179_rollout(SID_1)[:3])
    _write_rollout(root_b, "rollout-2026-12-19T17-22-06-{}.jsonl".format(SID_2), _make_0179_rollout(SID_2)[:3])

    # Place decoy SQLite DBs and auth.json in Codex home -- collector must NEVER open them.
    for decoy in ("state_5.sqlite", "logs_2.sqlite", "auth.json"):
        p = root_a / decoy
        p.write_bytes(b"corrupt-not-sqlite-and-secret-token")
        os.chmod(str(p), 0o000)
    try:
        counters = ingest.run_pass(conn, [root_a, root_b, root_a])
    finally:
        for decoy in ("state_5.sqlite", "logs_2.sqlite", "auth.json"):
            os.chmod(str(root_a / decoy), 0o600)

    assert (counters["files"], counters["steps_inserted"], counters["sessions_written"], counters["errors"]) == (
        2, 6, 2, 0)
    sids = sorted(r["session_id"] for r in _rows(conn, "provider_transcript_sessions"))
    assert sids == sorted([SID_1, SID_2])


# ── CLI, dry-run, --watch, errors, logging hygiene ──


@pytest.fixture
def cli_db(tmp_path, monkeypatch):
    path = tmp_path / "cli.db"

    def open_conn():
        connection = get_conn(path)
        store.ensure_schema(connection)
        return connection

    monkeypatch.setattr(ingest, "_open_conn", open_conn)
    return path


def test_cli_one_pass_json_quiet_and_multi_root_flag(cli_db, tmp_path, capsys, monkeypatch):
    root_a = tmp_path / "h1"
    root_b = tmp_path / "h2"
    _write_rollout(root_a, "rollout-2026-12-19T17-22-05-{}.jsonl".format(SID_1), _make_0179_rollout(SID_1))
    _write_rollout(root_b, "rollout-2026-12-19T17-22-06-{}.jsonl".format(SID_2), _make_0179_rollout(SID_2)[:4])

    assert ingest.main(["--root", str(root_a), "--root", str(root_b), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert set(payload) == set(ingest.COUNTERS) | {"elapsed_s", "dry_run"}
    assert (payload["files"], payload["sessions_written"], payload["quota_rows"], payload["dry_run"]) == (
        2, 2, 1, False)

    # Quiet idle pass prints nothing
    assert ingest.main(["--root", str(root_a), "--root", str(root_b), "-q"]) == 0
    assert capsys.readouterr().out == ""

    # Env multi-root fallback
    monkeypatch.setenv("LLM_RELAY_CODEX_HOME", os.pathsep.join([str(root_a), str(root_b)]))
    assert ingest.main([]) == 0
    out = capsys.readouterr().out.strip()
    assert out.startswith("codex-ingest: files=2 read=0 changed=0 ")


def test_cli_dry_run_writes_nothing(cli_db, home, capsys):
    _write_rollout(home, "rollout-2026-12-19T17-22-05-{}.jsonl".format(SID_1), _make_0179_rollout(SID_1))
    assert ingest.main(["--root", str(home), "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("codex-ingest (dry run): files=1 read=1 changed=1 steps +20 ~0 sessions 1 quota +1 ")
    connection = get_conn(cli_db)
    try:
        for table in ("provider_transcript_steps", "provider_transcript_sessions", "provider_quota"):
            assert connection.execute("SELECT count(*) FROM {}".format(table)).fetchone()[0] == 0
    finally:
        connection.close()


@pytest.mark.parametrize(
    "argv",
    [
        ["--watch", "0"],
        ["--watch", "-1"],
        ["--watch", "1"],
        ["--watch", "nan"],
        ["--watch", "inf"],
        ["--watch", "-inf"],
        ["--watch", "1e309"],
        ["--watch"],
        ["--bogus"],
    ],
)
def test_cli_invalid_watch_and_usage_exit_2(argv, capsys):
    with pytest.raises(SystemExit) as excinfo:
        ingest.main(argv)
    assert excinfo.value.code == 2
    capsys.readouterr()


def test_cli_exits_3_when_transcript_tables_missing(tmp_path, home, monkeypatch, capsys):
    path = tmp_path / "old.db"

    def old_store():
        connection = get_conn(path)
        for stmt in store.SQLITE_SCHEMA.split(";"):
            if "provider_transcript" not in stmt and stmt.strip():
                connection.execute(stmt)
        connection.commit()
        return connection

    monkeypatch.setattr(ingest, "_open_conn", old_store)
    monkeypatch.setattr(ingest, "run_pass", lambda *a, **k: pytest.fail("must not run a pass"))
    _write_rollout(home, "rollout-2026-12-19T17-22-05-{}.jsonl".format(SID_1), _make_0179_rollout(SID_1)[:2])
    assert ingest.main(["--root", str(home)]) == 3
    err = capsys.readouterr().err
    assert "provider_transcript_steps, provider_transcript_sessions" in err
    assert "docs/migrate-provider-tables.py" in err


def test_cli_exits_1_on_errors_and_never_logs_bodies_or_exception_messages(cli_db, home, monkeypatch, caplog):
    secret = "TOP_SECRET_PROMPT_BODY_XYZ"
    lines = [
        {"timestamp": _iso(0), "ordinal": 0, "type": "session_meta", "payload": {"id": SID_1}},
        {"timestamp": _iso(1), "ordinal": 1, "type": "response_item",
         "payload": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": secret}]}},
    ]
    _write_rollout(home, "rollout-2026-12-19T17-22-05-{}.jsonl".format(SID_1), lines)

    def boom(*args, **kwargs):
        raise sqlite3.OperationalError("failed on value: " + secret)

    monkeypatch.setattr(store, "write_transcript_steps", boom)
    with caplog.at_level("WARNING", logger="llm-relay.codex-ingest"):
        rc = ingest.main(["--root", str(home)])
    assert rc == 1
    assert "(OperationalError)" in caplog.text
    assert secret not in caplog.text


def test_watch_recovers_from_error_and_stops_on_sigterm(monkeypatch, capsys, caplog):
    monkeypatch.setattr(ingest, "MIN_WATCH_SECONDS", 0.0)
    calls = []

    def one_pass(args, should_stop=None):
        calls.append(should_stop())
        if len(calls) == 1:
            raise RuntimeError("secret payload should never appear")
        os.kill(os.getpid(), signal.SIGTERM)
        return [], dict(ingest.new_counters(), steps_inserted=1)

    events = []

    class FastEvent(threading.Event):
        def wait(self, timeout=None):
            events.append(timeout)
            return super().wait(0)

    monkeypatch.setattr(ingest.threading, "Event", FastEvent)
    monkeypatch.setattr(ingest, "_one_pass", one_pass)
    before = signal.getsignal(signal.SIGTERM)
    with caplog.at_level("WARNING", logger="llm-relay.codex-ingest"):
        assert ingest.main(["--watch", "0.01"]) == 0
    assert calls == [False, False]
    assert events == [0.01, 0.01]
    assert "pass failed (RuntimeError)" in caplog.text
    assert "secret payload" not in caplog.text
    assert "steps +1" in capsys.readouterr().out
    assert signal.getsignal(signal.SIGTERM) == before


def test_module_has_no_top_level_proxy_db_import_or_sqlite3():
    tree = ast.parse(Path(ingest.__file__).read_text(encoding="utf-8"))
    names = [node.module or "" for node in tree.body if isinstance(node, ast.ImportFrom)]
    names += [alias.name for node in tree.body if isinstance(node, ast.Import) for alias in node.names]
    assert names
    assert not [name for name in names if "proxy" in name]
    assert "sqlite3" not in names


def test_session_filter_works_for_standard_and_custom_filenames(conn, home):
    _write_rollout(home, "rollout-2026-12-19T17-22-05-{}.jsonl".format(SID_1), _make_0179_rollout(SID_1)[:3])
    _write_rollout(home, "rollout-custom.jsonl", _make_0179_rollout(SID_2)[:3])

    c1 = ingest.run_pass(conn, home, sessions=[SID_2])
    assert (c1["files"], c1["steps_inserted"], c1["sessions_written"]) == (1, 3, 1)
    assert [r["session_id"] for r in _rows(conn, "provider_transcript_sessions")] == [SID_2]


def test_should_stop_ends_pass_after_current_file_and_skips_quota(conn, home):
    _write_rollout(home, "rollout-2026-12-19T17-22-05-{}.jsonl".format(SID_1), _make_0179_rollout(SID_1))
    _write_rollout(home, "rollout-2026-12-19T17-22-06-{}.jsonl".format(SID_2), _make_0179_rollout(SID_2))
    asked = []

    def should_stop():
        asked.append(1)
        return len(asked) > 1

    counters = ingest.run_pass(conn, home, should_stop=should_stop)
    assert (counters["files"], counters["sessions_written"], counters["quota_rows"]) == (1, 1, 0)


def test_multi_file_quota_is_ordered_chronologically(conn, home):
    # File A sorts before File B alphabetically, but File B happened earlier in time.
    _write_rollout(
        home, "rollout-2026-12-19T10-00-00-{}.jsonl".format(SID_1),
        [
            {"timestamp": _iso(500), "ordinal": 0, "type": "session_meta", "payload": {"id": SID_1}},
            {
                "timestamp": _iso(500),
                "ordinal": 1,
                "type": "event_msg",
                "payload": {
                    "type": "token_count",
                    "info": None,
                    "rate_limits": {
                        "limit_id": "codex",
                        "plan_type": "pro",
                        "primary": {"used_percent": 30.0, "window_minutes": 10080},
                    },
                },
            },
        ],
    )
    _write_rollout(
        home, "rollout-2026-12-19T11-00-00-{}.jsonl".format(SID_2),
        [
            {"timestamp": _iso(100), "ordinal": 0, "type": "session_meta", "payload": {"id": SID_2}},
            {
                "timestamp": _iso(100),
                "ordinal": 1,
                "type": "event_msg",
                "payload": {
                    "type": "token_count",
                    "info": None,
                    "rate_limits": {
                        "limit_id": "codex",
                        "plan_type": "pro",
                        "primary": {"used_percent": 10.0, "window_minutes": 10080},
                    },
                },
            },
        ],
    )
    counters = ingest.run_pass(conn, home)
    assert counters["quota_rows"] == 2
    qrows = _quota(conn)
    assert [round(r["remaining_fraction"], 2) for r in qrows] == [0.9, 0.7]


def test_world_state_surrogate_and_int32_overflow_tokens_stay_safe(conn, home):
    huge = ingest.INT32_MAX + 5
    lines = [
        {"timestamp": _iso(0), "ordinal": 0, "type": "session_meta", "payload": {"id": SID_1}},
        {"timestamp": _iso(1), "ordinal": 1, "type": "world_state",
         "payload": {"full": False, "state": {"bad": "x" + LONE_SURROGATE + NUL}}},
        {
            "timestamp": _iso(2),
            "ordinal": 2,
            "type": "token_usage_record",
            "payload": {
                "model": "gpt-6.3-astra",
                "usage": {"input_tokens": huge, "cached_input_tokens": -1, "output_tokens": 5},
            },
        },
    ]
    _write_rollout(home, "rollout-2026-12-19T17-22-05-{}.jsonl".format(SID_1), lines)
    counters = ingest.run_pass(conn, home)
    assert (counters["steps_inserted"], counters["unknown_keys"], counters["errors"]) == (3, 2, 0)
    steps = {r["step_index"]: r for r in _steps(conn, SID_1)}
    assert json.loads(steps[1]["extra"])["state_bytes"] > 0
    assert (steps[2]["input_tokens"], steps[2]["cache_read"], steps[2]["output_tokens"]) == (None, None, 5)


def test_cursor_stat_taken_before_read_when_file_grows(conn, home, monkeypatch):
    lines = _make_0179_rollout(SID_1)[:3]
    path = _write_rollout(home, "rollout-2026-12-19T17-22-05-{}.jsonl".format(SID_1), lines[:2])
    before_size = path.stat().st_size
    real_read = ingest._read_bytes

    def growing(target):
        with open(target, "ab") as handle:
            handle.write(_line(lines[2]) + b"\n")
        _MTIME[0] += 10 ** 9
        os.utime(target, ns=(_MTIME[0], _MTIME[0]))
        return real_read(target)

    monkeypatch.setattr(ingest, "_read_bytes", growing)
    p1 = ingest.run_pass(conn, home)
    assert p1["steps_inserted"] == 3
    assert _rows(conn, "provider_transcript_sessions")[0]["file_size"] == before_size

    monkeypatch.setattr(ingest, "_read_bytes", real_read)
    p2 = ingest.run_pass(conn, home)
    assert (p2["files_changed"], p2["steps_inserted"], p2["sessions_written"]) == (1, 0, 1)
    assert _rows(conn, "provider_transcript_sessions")[0]["file_size"] == path.stat().st_size


def test_watch_quiet_throttles_unchanged_error_reports(monkeypatch, capsys):
    monkeypatch.setattr(ingest, "MIN_WATCH_SECONDS", 0.0)
    clock = iter([0.0, 30.0, 599.0, 600.0, 610.0])
    monkeypatch.setattr(ingest, "_monotonic", lambda: next(clock))
    same = {"errors": 1, "files_read": 1, "files_changed": 1}
    pending = [same, same, same, same, dict(same, errors=2)]

    def one_pass(args, should_stop=None):
        counters = pending.pop(0)
        if not pending:
            os.kill(os.getpid(), signal.SIGTERM)
        return [], dict(ingest.new_counters(), files=5, **counters)

    class FastEvent(threading.Event):
        def wait(self, timeout=None):
            return super().wait(0)

    monkeypatch.setattr(ingest.threading, "Event", FastEvent)
    monkeypatch.setattr(ingest, "_one_pass", one_pass)
    assert ingest.main(["--watch", "0.01", "-q"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert [line.split(" errors=")[1].split()[0] for line in lines] == ["1", "1", "2"]
