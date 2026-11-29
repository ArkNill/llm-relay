"""Collect the records agy writes about its own conversations into the provider_* tables.

Reads, never writes, under the agy home (``--root``, else ``LLM_RELAY_AGY_HOME``,
else ``~/.gemini/antigravity-cli``):

- ``brain/<session_id>/.system_generated/logs/transcript_full.jsonl`` -- one JSON
  object per step, one ``provider_transcript_steps`` row each. ``transcript.jsonl``
  next to it has the bodies cut short and ``chunks/`` holds byte pieces of the
  full file, so neither is read.
- ``conversation_summaries.db`` -- agy's SQLite list of conversations (title,
  parent conversation, ...), one ``provider_transcript_sessions`` row per
  conversation. SQLite never opens agy's file: the database and its ``-wal`` are
  copied into a temporary directory and the copy is read (``read_summaries``).
- the quota snapshot agy's status line script writes (``LLM_RELAY_AGY_QUOTA_SNAPSHOT``,
  else ``~/.llm-relay/antigravity/quota-snapshot.json``) -- ``provider_quota`` rows
  with ``group_name`` and ``display_name`` NULL, which tells them apart from the
  rows the relay writes.

No network access and no agy process: this replaces relaying agy's traffic. A
pass skips a transcript whose (size, mtime_ns) matches the cursor stored for it,
inserts the steps it has not seen, updates a step whose line changed (sha256 of
the raw line) and leaves every other row alone; nothing is ever deleted. A last
line without a newline is one agy is still writing: it is left for a later pass
and the cursor stays where it was. Each file is parsed completely before any SQL
runs for it, so no transaction is open during file I/O.

Usage::

    python -m llm_relay.antigravity.ingest                 # one pass, one summary line
    python -m llm_relay.antigravity.ingest --watch 30 -q   # resident: a pass every 30 s, quiet when idle
    python -m llm_relay.antigravity.ingest --full --dry-run --json

The database is ``LLM_RELAY_DB`` (``llm_relay.proxy.db.get_conn``); SQLite gets
the tables from ``store.ensure_schema``, PostgreSQL from
``docs/migrate-provider-tables.py`` -- until then the collector exits 3 without
writing. Exit 1 = the pass counted ``errors`` (a file is retried next pass).

Counters of a pass (``run_pass``'s result; ``--json`` prints them with ``dry_run``;
with ``--dry-run`` the write counters are what would have been written):

- ``files`` transcripts found · ``files_read`` read this pass · ``files_changed``
  whose (size, mtime_ns) differed from the stored cursor (``--full`` reads the
  others too, so ``files_read`` can be larger).
- ``steps_inserted`` / ``steps_updated`` step rows · ``sessions_written`` distinct
  conversation rows written (cursor or metadata) · ``quota_rows`` quota rows.
- ``bad_lines`` complete lines that are not a JSON object with an integer
  ``step_index`` · ``dup_steps`` step numbers seen twice in one file (the later
  line is kept) · ``missing_in_file`` stored steps the file no longer has (kept)
  · ``partial_tail`` files ending in a line still being written.
- ``unknown_types`` steps whose ``type`` is not one of ``KNOWN_TYPES`` ·
  ``unknown_keys`` keys outside ``KNOWN_KEYS`` or with a value of an unexpected
  type (both stored in the row, ``extra`` for the keys): a change of agy's format.
- ``summaries_error`` conversation_summaries.db could not be read ·
  ``summaries_skipped`` 1 when ``--watch`` found it unchanged and did not copy it ·
  ``quota_errors`` the quota snapshot was unusable · ``errors`` failed database
  work: a transcript whose rows did not all go in keeps its cursor and is
  retried, a failed metadata or quota write is retried next pass.
- ``elapsed_s`` wall time of the pass.

Logs carry session ids, step numbers, counts and exception type names only --
never a body, a thinking summary or a tool argument (exception messages from a
database can quote the values, so they are not logged either).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import re
import shutil
import signal
import sqlite3
import sys
import tempfile
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Set, Tuple

from llm_relay.antigravity import PROVIDER, store

logger = logging.getLogger("llm-relay.agy-ingest")

DEFAULT_HOME = "~/.gemini/antigravity-cli"
DEFAULT_QUOTA_SNAPSHOT = "~/.llm-relay/antigravity/quota-snapshot.json"
TRANSCRIPT_PARTS = (".system_generated", "logs", "transcript_full.jsonl")
SUMMARIES_DB = "conversation_summaries.db"
# Larger than any plausible conversation list (2026-11: about 2 MB for 75 conversations): not copied.
SUMMARIES_MAX_BYTES = 256 * 1024 * 1024

# Step types seen in agy 1.5.17; anything else is stored but counted in unknown_types.
KNOWN_TYPES = frozenset({"USER_INPUT", "PLANNER_RESPONSE", "GENERIC", "SYSTEM_MESSAGE", "CHECKPOINT", "ERROR_MESSAGE"})
# file key -> column. A value of another type than expected goes to ``extra`` and counts in unknown_keys.
_TEXT_KEYS = {"source": "source", "type": "step_type", "status": "status", "model": "model",
              "content": "content", "thinking": "thinking", "error": "error"}
_INT_KEYS = {"input_tokens": "input_tokens", "cache_read_tokens": "cache_read", "output_tokens": "output_tokens"}
_JSON_KEYS = {"tool_calls": "tool_calls", "media": "media"}
KNOWN_KEYS = frozenset({"step_index", "created_at"} | set(_TEXT_KEYS) | set(_INT_KEYS) | set(_JSON_KEYS))

# Values PostgreSQL would refuse never reach an INSERT: one row that always fails would keep its file
# from ever being finished. INTEGER is 32 bits; Python's datetime (TIMESTAMPTZ on the way in) ends in 9999.
INT32_MAX = 2 ** 31 - 1
_TS_MAX = datetime(9999, 12, 31, 23, 59, 59, tzinfo=timezone.utc).timestamp()
# A last line without a newline in a file left alone this long is not being written any more.
TAIL_GRACE_SECONDS = 120.0
# The same failure of the same conversation is logged once, then at most once per this many seconds.
WARNING_REPEAT_SECONDS = 3600.0

# Quota thinning: a change smaller than this is only recorded once the newest row is this old.
QUOTA_MIN_CHANGE = 0.01
QUOTA_REFRESH_SECONDS = 300.0
_FLOAT_SLACK = 1e-9  # 0.25 - 0.24 must count as a change of 0.01
# Closer than this = the same fraction: PostgreSQL keeps remaining_fraction as REAL (float4), so
# 0.24075094 comes back as 0.2407509386...; exact equality would rewrite an unchanged bucket every
# QUOTA_REFRESH_SECONDS. float4 is good to about 6e-8 here, the smallest real change is far larger.
QUOTA_SAME_VALUE = 1e-6
# A snapshot ts outside [QUOTA_TS_MIN, now + QUOTA_TS_AHEAD_SECONDS] is not believed: one row stamped in
# milliseconds (or far ahead) would leave every later, correct snapshot "older than the newest row".
QUOTA_TS_MIN = 1577836800.0  # 2020-01-01T00:00:00Z
QUOTA_TS_AHEAD_SECONDS = 300.0
_QUOTA_WINDOWS = frozenset({"5h", "weekly"})

# Counter names in report order. The first group is written rows, the second signals worth a look.
WRITE_COUNTERS = ("steps_inserted", "steps_updated", "sessions_written", "quota_rows")
WARNING_COUNTERS = ("bad_lines", "dup_steps", "missing_in_file", "unknown_types", "unknown_keys",
                    "summaries_error", "quota_errors", "errors")
COUNTERS = ("files", "files_read", "files_changed") + WRITE_COUNTERS + (
    "bad_lines", "dup_steps", "missing_in_file", "partial_tail", "unknown_types", "unknown_keys",
    "summaries_error", "summaries_skipped", "quota_errors", "errors")

# "2026-11-29T05:54:09Z", with optional fraction (any number of digits) and numeric offset.
_CREATED_AT = re.compile(r"(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})(\.\d+)?(Z|z|[+-]\d{2}:?\d{2})?")


# ── Parsing (stdlib only, never raises) ──


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _is_int32(value: Any) -> bool:
    """A non-negative int a PostgreSQL INTEGER column takes."""
    return _is_int(value) and 0 <= value <= INT32_MAX


def parse_created_at(value: Any) -> Optional[float]:
    """Epoch seconds of an RFC 3339 time such as ``2026-11-29T05:54:09Z`` (no offset = UTC); None if unreadable.

    A time before 1970-01-01 or after 9999-12-31 (in UTC) counts as unreadable.
    """
    if not isinstance(value, str):
        return None
    match = _CREATED_AT.fullmatch(value.strip())
    if not match:
        return None
    try:
        parsed = datetime.strptime(match.group(1), "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc)
        epoch = parsed.timestamp()
    except (ValueError, OverflowError, OSError):
        return None
    if match.group(2):
        epoch += float("0" + match.group(2))
    offset = match.group(3)
    if offset and offset not in ("Z", "z"):
        digits = offset[1:].replace(":", "")
        delta = timedelta(hours=int(digits[:2]), minutes=int(digits[2:]))
        epoch -= delta.total_seconds() if offset[0] == "+" else -delta.total_seconds()
    if not 0.0 <= epoch <= _TS_MAX:
        return None
    return epoch


def _parse_line(raw: bytes, now: float, counts: Dict[str, int]) -> Optional[Dict[str, Any]]:
    """One complete line as a step dict (store.write_transcript_steps keys), or None for a bad line."""
    try:
        obj = json.loads(raw.decode("utf-8", errors="replace"))
    except Exception:  # ValueError, or RecursionError for absurd nesting
        return None
    if not isinstance(obj, dict) or not _is_int32(obj.get("step_index")):
        return None
    extra: Dict[str, Any] = {}
    step: Dict[str, Any] = {"step_index": obj["step_index"], "line_sha256": hashlib.sha256(raw).hexdigest()}
    for key, column in _TEXT_KEYS.items():
        value = obj.get(key)
        if value is None or isinstance(value, str):
            step[column] = value
        else:
            step[column] = None
            extra[key] = value
            counts["unknown_keys"] += 1
    for key, column in _INT_KEYS.items():
        value = obj.get(key)
        if value is None or _is_int32(value):
            step[column] = value  # a missing key stays NULL, not 0
        else:
            step[column] = None
            extra[key] = value
            counts["unknown_keys"] += 1
    for key, column in _JSON_KEYS.items():
        step[column] = obj.get(key)
    for key, value in obj.items():
        if key not in KNOWN_KEYS:
            extra[key] = value
            counts["unknown_keys"] += 1
    epoch = parse_created_at(obj.get("created_at"))
    if epoch is None:
        epoch = now
        if "created_at" in obj:
            extra["created_at_raw"] = obj["created_at"]
    step["ts"] = epoch
    if step["step_type"] not in KNOWN_TYPES:
        counts["unknown_types"] += 1
    step["extra"] = extra or None
    return step


def parse_transcript(data: bytes, now: Optional[float] = None, accept_tail: bool = False) -> Dict[str, Any]:
    """Parse the bytes of one transcript_full.jsonl. Never raises.

    Returns ``{"steps": {step_index: step}, "bad_lines", "dup_steps",
    "unknown_types", "unknown_keys": int, "partial_tail": bool}``. Blank lines
    are ignored; bytes after the last newline are a line still being written
    (``partial_tail``) and are not parsed -- unless ``accept_tail``, for a file
    nobody writes any more: then they are parsed like any other line. A line
    that is not a JSON object with a ``step_index`` from 0 to ``INT32_MAX`` is a
    bad line. When a step number
    repeats, the later line wins. ``now`` (default: the current time) is the ts
    of a step whose ``created_at`` cannot be read; the original value is kept in
    ``extra["created_at_raw"]``.
    """
    stamp = time.time() if now is None else now
    result: Dict[str, Any] = {"steps": {}, "bad_lines": 0, "dup_steps": 0, "unknown_types": 0, "unknown_keys": 0,
                              "partial_tail": False}
    lines = data.split(b"\n")
    tail = lines.pop()  # empty when the file ends with a newline
    if tail.strip():
        if accept_tail:
            lines.append(tail)
        else:
            result["partial_tail"] = True
    for raw in lines:
        if not raw.strip():
            continue
        try:
            step = _parse_line(raw, stamp, result)
        except Exception:
            step = None
        if step is None:
            result["bad_lines"] += 1
            continue
        if step["step_index"] in result["steps"]:
            result["dup_steps"] += 1
        result["steps"][step["step_index"]] = step
    return result


def _text(value: Any) -> Optional[str]:
    if value is None or isinstance(value, str):
        return value
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def summary_meta(row: Dict[str, Any]) -> Dict[str, Any]:
    """The ``TRANSCRIPT_SESSION_META_FIELDS`` of one conversation_summaries row (missing columns = None)."""
    return {
        "parent_session_id": _text(row.get("parent_conversation_id")) or None,  # "" = no parent
        "nesting_depth": row.get("nesting_depth") if _is_int(row.get("nesting_depth")) else None,
        "summary_step_count": row.get("step_count") if _is_int(row.get("step_count")) else None,
        "agent_name": _text(row.get("agent_name")),
        "title": _text(row.get("title")),
        "preview": _text(row.get("preview")),
        "workspace_uris": _text(row.get("workspace_uris")),
        "status": _text(row.get("status")),
        "conv_source": _text(row.get("source")),
        "last_modified_time": _text(row.get("last_modified_time")),
        "last_user_input_time": _text(row.get("last_user_input_time")),
    }


def meta_sha256(meta: Dict[str, Any]) -> str:
    """sha256 of the canonical JSON of the metadata (ASCII escapes, so any string hashes)."""
    return hashlib.sha256(json.dumps(meta, sort_keys=True, separators=(",", ":")).encode("ascii")).hexdigest()


def _file_key(path: str) -> Optional[Tuple[int, int]]:
    try:
        stat = os.stat(path)
    except OSError:
        return None
    return stat.st_size, stat.st_mtime_ns


def summaries_signature(path: Path) -> Tuple[Optional[Tuple[int, int]], Optional[Tuple[int, int]]]:
    """(size, mtime_ns) of conversation_summaries.db and of its ``-wal`` (None = no such file)."""
    return _file_key(str(path)), _file_key(str(path) + "-wal")


def _copy_file(source: str, target: str) -> None:
    # A plain read: SQLite never opens agy's file, so it neither locks it nor creates -wal / -shm beside it.
    with open(source, "rb") as reader, open(target, "wb") as writer:
        shutil.copyfileobj(reader, writer, 1024 * 1024)


def read_summaries(path: Path) -> Tuple[Optional[List[Dict[str, Any]]], Optional[str]]:
    """``(rows, None)`` from agy's conversation_summaries table, or ``(None, reason)``. Never raises.

    agy keeps the database in WAL mode and writes it while it runs. Opening it,
    even ``mode=ro``, would take a shared lock on agy's file and, while agy is
    not running, leave a fresh ``-wal`` / ``-shm`` in agy's folder. So the
    database and its ``-wal`` (when there is one; ``-shm`` is only an index
    SQLite rebuilds) are copied with plain reads into a private temporary
    directory, the copy gets one ``SELECT *``, and the directory is removed. A
    copy torn by a concurrent write fails to open or to read and gives
    ``(None, reason)``: the next pass tries again. A file over
    ``SUMMARIES_MAX_BYTES`` is not copied (``"too large"``).
    """
    source = str(path)
    if not os.path.isfile(source):
        return None, "missing"
    wal = source + "-wal"
    for name in (source, wal):
        size = _file_key(name)
        if size is not None and size[0] > SUMMARIES_MAX_BYTES:
            return None, "too large"
    try:
        workdir = tempfile.mkdtemp(prefix="llm-relay-agy-summaries-")
    except Exception as exc:  # no usable temporary directory (full, unwritable, TMPDIR gone)
        return None, type(exc).__name__
    try:
        copy = os.path.join(workdir, SUMMARIES_DB)
        try:
            _copy_file(source, copy)
            if os.path.isfile(wal):
                _copy_file(wal, copy + "-wal")
        except FileNotFoundError:
            if not os.path.isfile(copy):
                return None, "missing"
            # The -wal went away between the check and the copy: agy checkpointed it into the database.
            return None, "changed while copied"
        except Exception as exc:
            return None, type(exc).__name__
        try:
            connection = sqlite3.connect(copy, timeout=1.0)
        except Exception as exc:
            return None, type(exc).__name__
        try:
            connection.text_factory = lambda raw: raw.decode("utf-8", errors="replace")
            cursor = connection.execute("SELECT * FROM conversation_summaries")
            names = [column[0] for column in cursor.description]
            fetched = cursor.fetchall()
        except Exception as exc:
            return None, type(exc).__name__
        finally:
            connection.close()
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
    if "conversation_id" not in names:
        return None, "no conversation_id column"
    return [dict(zip(names, row)) for row in fetched], None


def read_quota_snapshot(path: Path, now: Optional[float] = None) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """``(snapshot, None)``, ``(None, None)`` when there is no file, or ``(None, reason)``. Never raises.

    Only ``schema`` (must be 1), ``ts`` (epoch seconds, from ``QUOTA_TS_MIN`` to
    ``now`` + ``QUOTA_TS_AHEAD_SECONDS``; ``now`` defaults to the current time)
    and ``quota`` (an object) are looked at.
    """
    try:
        with open(str(path), "rb") as handle:
            raw = handle.read()
    except FileNotFoundError:
        return None, None
    except Exception as exc:
        return None, type(exc).__name__
    try:
        snapshot = json.loads(raw.decode("utf-8", errors="replace"))
    except Exception:
        return None, "not JSON"
    if not isinstance(snapshot, dict):
        return None, "not a JSON object"
    if not _is_int(snapshot.get("schema")) or snapshot["schema"] != 1:
        return None, "schema is not 1"
    if not _is_number(snapshot.get("ts")):
        return None, "ts is not a number"
    if not QUOTA_TS_MIN <= snapshot["ts"] <= (time.time() if now is None else now) + QUOTA_TS_AHEAD_SECONDS:
        return None, "ts out of range"
    if not isinstance(snapshot.get("quota"), dict):
        return None, "quota is not an object"
    return snapshot, None


def quota_buckets(snapshot: Dict[str, Any]) -> List[Dict[str, Any]]:
    """``store.log_quota`` buckets of a snapshot; a bucket without a numeric remaining_fraction is left out."""
    buckets = []
    for key, value in snapshot["quota"].items():
        if not isinstance(key, str) or not key or not isinstance(value, dict):
            continue
        fraction = value.get("remaining_fraction")
        if not _is_number(fraction):
            continue
        reset = value.get("reset_time")
        # The status line reports an unused bucket with the epoch as its reset time.
        reset = reset if isinstance(reset, str) and not reset.startswith("1970-") else None
        window = key.rsplit("-", 1)[1] if "-" in key else None
        buckets.append({
            "bucket_id": key,
            "quota_window": window if window in _QUOTA_WINDOWS else None,
            "remaining_fraction": float(fraction),
            "reset_time": reset,
            "group_name": None,  # NULL = from the status line; the relay fills both
            "display_name": None,
        })
    return buckets


def quota_due(bucket: Dict[str, Any], latest: Optional[Dict[str, Any]], snapshot_ts: float) -> bool:
    """Whether a snapshot bucket is worth a row, given the newest stored row of that bucket (or None).

    No row yet: yes. The newest row is as new as the snapshot or newer: no (a
    snapshot read again, or a relay row written later). The same fraction (within
    ``QUOTA_SAME_VALUE``, for a value that went through PostgreSQL's float4): no.
    A change of at least ``QUOTA_MIN_CHANGE``: yes. A smaller change: only when
    the newest row is ``QUOTA_REFRESH_SECONDS`` older than the snapshot.
    """
    if latest is None:
        return True
    latest_ts = store.ts_epoch(latest.get("ts"))
    if latest_ts is not None and latest_ts >= snapshot_ts:
        return False
    previous = latest.get("remaining_fraction")
    current = bucket["remaining_fraction"]
    if previous is not None and abs(current - previous) < QUOTA_SAME_VALUE:
        return False
    if previous is None or abs(current - previous) >= QUOTA_MIN_CHANGE - _FLOAT_SLACK:
        return True
    return latest_ts is None or snapshot_ts - latest_ts >= QUOTA_REFRESH_SECONDS


# ── One pass ──


def default_root() -> Path:
    return Path(os.environ.get("LLM_RELAY_AGY_HOME") or DEFAULT_HOME).expanduser()


def default_quota_path() -> Path:
    return Path(os.environ.get("LLM_RELAY_AGY_QUOTA_SNAPSHOT") or DEFAULT_QUOTA_SNAPSHOT).expanduser()


def _read_bytes(path: str) -> bytes:
    with open(path, "rb") as handle:
        return handle.read()


def _rollback(conn: Any) -> None:
    # The PostgreSQL wrapper runs in autocommit and has no rollback(); sqlite3 has.
    rollback = getattr(conn, "rollback", None)
    if rollback is not None:
        try:
            rollback()
        except Exception:
            pass


def transcript_files(root: Path, sessions: Optional[Set[str]] = None) -> List[Tuple[str, str]]:
    """``(session_id, path)`` of every ``brain/<session_id>/`` that has a transcript_full.jsonl, by session id."""
    brain = os.path.join(str(root), "brain")
    try:
        names = sorted(entry.name for entry in os.scandir(brain) if entry.is_dir())
    except OSError:
        logger.warning("the agy home has no readable brain directory (check --root / LLM_RELAY_AGY_HOME)")
        return []
    found = []
    for name in names:
        if sessions is not None and name not in sessions:
            continue
        path = os.path.join(brain, name, *TRANSCRIPT_PARTS)
        if os.path.isfile(path):
            found.append((name, path))
    return found


# (kind, session id, exception type) -> monotonic time of the last WARNING; one process, all passes.
_last_warned: Dict[Tuple[str, str, str], float] = {}
_monotonic = time.monotonic


def _warn_limited(key: Tuple[str, str, str], message: str, *args: Any) -> None:
    """WARNING the first time, then at most once per ``WARNING_REPEAT_SECONDS`` for the same key.

    A row the database keeps refusing is retried every pass; without this a
    resident collector would log the same line every 30 s.
    """
    now = _monotonic()
    last = _last_warned.get(key)
    if last is not None and now - last < WARNING_REPEAT_SECONDS:
        return
    _last_warned[key] = now
    logger.warning(message, *args)


def _same(stored: Any, new: Any, is_ts: bool) -> bool:
    if is_ts:
        stored = store.ts_epoch(stored)
    return stored == new


def _session_changed(stored: Optional[Dict[str, Any]], values: Dict[str, Any]) -> bool:
    if stored is None:
        return True
    return not all(_same(stored.get(key), value, key in ("first_step_ts", "last_step_ts"))
                   for key, value in values.items())


def _ingest_file(conn: Any, session_id: str, path: str, known: Dict[str, Dict[str, Any]], counters: Dict[str, Any],
                 written: Set[str], *, full: bool, dry_run: bool) -> None:
    """Bring one conversation's steps and cursor up to its transcript. Counts every outcome; never raises."""
    try:
        stat = os.stat(path)  # before reading: a file that grows meanwhile is picked up again next pass
    except OSError as exc:
        counters["errors"] += 1
        logger.warning("session %s: cannot stat the transcript (%s)", session_id, type(exc).__name__)
        return
    file_key = (stat.st_size, stat.st_mtime_ns)
    stored = known.get(session_id)
    unchanged = stored is not None and (stored.get("file_size"), stored.get("file_mtime_ns")) == file_key
    if unchanged and not full:
        return
    if not unchanged:
        counters["files_changed"] += 1
    try:
        data = _read_bytes(path)
    except OSError as exc:
        counters["errors"] += 1
        logger.warning("session %s: cannot read the transcript (%s)", session_id, type(exc).__name__)
        return
    counters["files_read"] += 1
    # A last line without a newline in a file that has not changed for TAIL_GRACE_SECONDS (and did not
    # change while it was read) will not be finished: parse it, and let the cursor move on.
    settled = len(data) == stat.st_size and time.time() - stat.st_mtime_ns / 1e9 > TAIL_GRACE_SECONDS
    parsed = parse_transcript(data, accept_tail=settled)
    del data
    for name in ("bad_lines", "dup_steps", "unknown_types", "unknown_keys"):
        counters[name] += parsed[name]
    if parsed["partial_tail"]:
        counters["partial_tail"] += 1
    steps: Dict[int, Dict[str, Any]] = parsed["steps"]

    # The file is parsed; from here on only SQL.
    try:
        existing = store.get_transcript_step_hashes(conn, PROVIDER, session_id)
    except Exception as exc:
        _rollback(conn)
        counters["errors"] += 1
        logger.warning("session %s: reading the stored steps failed (%s)", session_id, type(exc).__name__)
        return
    inserts = [step for index, step in steps.items() if index not in existing]
    updates = [step for index, step in steps.items()
               if index in existing and existing[index][0] != step["line_sha256"]]
    missing = sum(1 for index in existing if index not in steps)
    if missing:
        counters["missing_in_file"] += missing
        logger.warning("session %s: %d stored steps are not in the transcript (kept)", session_id, missing)

    failed: Set[int] = set()
    if dry_run:
        counters["steps_inserted"] += len(inserts)
        counters["steps_updated"] += len(updates)
    elif inserts or updates:
        try:
            inserted, updated, failures = store.write_transcript_steps(
                conn, provider=PROVIDER, session_id=session_id, inserts=inserts, updates=updates,
                ingested_at=time.time())
        except Exception as exc:  # the commit itself
            _rollback(conn)
            counters["errors"] += 1
            _warn_limited(("commit", session_id, type(exc).__name__), "session %s: writing the steps failed (%s)",
                          session_id, type(exc).__name__)
            return
        counters["steps_inserted"] += inserted
        counters["steps_updated"] += updated
        if failures:
            # The cursor stays (below): the next pass reads the file again and retries what is still missing or
            # different. The conversation row still gets the statistics of the rows that did go in.
            counters["errors"] += 1
            failed = {index for index, _ in failures}
            _warn_limited(("steps", session_id, failures[0][1]),
                          "session %s: %d of %d step writes failed (first: step %s, %s)", session_id,
                          len(failures), len(inserts) + len(updates), failures[0][0], failures[0][1])

    # Step statistics over every stored row of the conversation: unchanged rows keep their stored ts, and so
    # does a row whose UPDATE failed; an INSERT that failed is not counted.
    step_ts = {index: store.ts_epoch(entry[1]) for index, entry in existing.items()}
    for step in inserts + updates:
        if step["step_index"] not in failed:
            step_ts[step["step_index"]] = step["ts"]
    known_ts = [value for value in step_ts.values() if value is not None]
    values: Dict[str, Any] = {
        "steps": len(step_ts),
        "first_step_ts": min(known_ts) if known_ts else None,
        "last_step_ts": max(known_ts) if known_ts else None,
    }
    if not parsed["partial_tail"] and not failed:
        values["file_size"], values["file_mtime_ns"] = file_key
    if not _session_changed(stored, values):
        return
    if not dry_run:
        try:
            store.upsert_transcript_session(conn, provider=PROVIDER, session_id=session_id, values=values,
                                            now=time.time())
        except Exception as exc:
            _rollback(conn)
            counters["errors"] += 1
            _warn_limited(("session", session_id, type(exc).__name__),
                          "session %s: writing the conversation row failed (%s)", session_id, type(exc).__name__)
            return
    written.add(session_id)
    known[session_id] = dict(stored or {}, **values)


def _ingest_summaries(conn: Any, root: Path, sessions: Optional[Set[str]], known: Dict[str, Dict[str, Any]],
                      counters: Dict[str, Any], written: Set[str], *, dry_run: bool, full: bool,
                      state: Optional[Dict[str, Any]]) -> None:
    path = root / SUMMARIES_DB
    signature = summaries_signature(path)  # before copying, like the transcript stat
    if (state is not None and not full and signature[0] is not None
            and state.get("summaries_signature") == signature):
        counters["summaries_skipped"] = 1  # neither the database nor its -wal changed since the last pass
        return
    rows, reason = read_summaries(path)
    if rows is None:
        counters["summaries_error"] += 1
        logger.warning("%s not read (%s); steps are collected without it", SUMMARIES_DB, reason)
        return
    failed = False
    for row in rows:
        session_id = row.get("conversation_id")
        if not isinstance(session_id, str) or not session_id:
            continue
        if sessions is not None and session_id not in sessions:
            continue
        meta = summary_meta(row)
        digest = meta_sha256(meta)
        stored = known.get(session_id)
        if stored is not None and stored.get("meta_sha256") == digest:
            continue
        if not dry_run:
            try:
                store.upsert_transcript_session(conn, provider=PROVIDER, session_id=session_id,
                                                values=dict(meta, meta_sha256=digest), now=time.time())
            except Exception as exc:
                _rollback(conn)
                counters["errors"] += 1
                failed = True
                logger.warning("session %s: writing the conversation metadata failed (%s)", session_id,
                               type(exc).__name__)
                continue
        written.add(session_id)
        known[session_id] = dict(stored or {}, meta_sha256=digest)
    if state is not None and not dry_run and not failed:
        state["summaries_signature"] = signature


def _ingest_quota(conn: Any, path: Path, counters: Dict[str, Any], *, dry_run: bool) -> None:
    if not os.path.exists(str(path)):
        return  # no status line script running: nothing to say
    try:
        present = store.tables_present(conn, ("provider_quota",)).get("provider_quota")
    except Exception as exc:
        _rollback(conn)
        counters["errors"] += 1
        logger.warning("checking for the provider_quota table failed (%s)", type(exc).__name__)
        return
    if not present:
        logger.debug("no provider_quota table: quota snapshot not recorded")
        return
    snapshot, reason = read_quota_snapshot(path)
    if snapshot is None:
        if reason is not None:
            counters["quota_errors"] += 1
            logger.warning("quota snapshot not used (%s)", reason)
        return
    snapshot_ts = float(snapshot["ts"])
    try:
        latest = {row["bucket_id"]: row for row in store.get_latest_quota(conn, PROVIDER)}
    except Exception as exc:
        _rollback(conn)
        counters["errors"] += 1
        logger.warning("reading the newest quota rows failed (%s)", type(exc).__name__)
        return
    # Looked up by the id as it is stored: a key with NUL or a lone surrogate must match its own row.
    buckets = [store.strip_nul(bucket) for bucket in quota_buckets(snapshot)]
    due = [bucket for bucket in buckets if quota_due(bucket, latest.get(bucket["bucket_id"]), snapshot_ts)]
    if not due:
        return
    if dry_run:
        counters["quota_rows"] += len(due)
        return
    try:
        counters["quota_rows"] += store.log_quota(conn, provider=PROVIDER, buckets=due, ts=snapshot_ts)
    except Exception as exc:
        _rollback(conn)
        counters["errors"] += 1
        logger.warning("writing %d quota rows failed (%s)", len(due), type(exc).__name__)


def new_counters() -> Dict[str, Any]:
    counters: Dict[str, Any] = {name: 0 for name in COUNTERS}
    counters["elapsed_s"] = 0.0
    return counters


def run_pass(
    conn: Any,
    root: Any,
    *,
    full: bool = False,
    sessions: Optional[Iterable[str]] = None,
    dry_run: bool = False,
    summaries: bool = True,
    quota: bool = True,
    quota_path: Optional[Any] = None,
    should_stop: Optional[Callable[[], bool]] = None,
    state: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """One collection pass over the agy home ``root``; returns the counters (``COUNTERS`` + ``elapsed_s``).

    Does not check that the transcript tables exist (``main`` does): a caller
    may point it at session-scoped TEMP tables of the same names. The quota
    step does check for ``provider_quota`` (``tables_present``, current schema).
    ``sessions`` limits the pass to those conversation ids; ``full`` reads
    every transcript even when its cursor matches; ``dry_run`` runs the SELECTs
    only and counts what would be written. ``quota_path`` defaults to
    ``LLM_RELAY_AGY_QUOTA_SNAPSHOT`` or ``~/.llm-relay/antigravity/quota-snapshot.json``.
    ``should_stop`` is asked before each file: when it returns True the pass ends
    there (the file in progress is finished; metadata and quota are skipped).
    ``files_changed`` counts transcripts whose cursor did not match,
    ``files_read`` those read (with ``full``, also unchanged ones), ``sessions_written``
    distinct conversation rows written. ``state`` is a dict the caller keeps
    between passes (``--watch``): with it, conversation_summaries.db is not
    copied again while its and its ``-wal``'s (size, mtime_ns) stay the same
    (``summaries_skipped`` = 1); without it, every pass reads it.
    """
    started = time.monotonic()
    counters = new_counters()
    root_path = Path(root).expanduser()
    wanted = set(sessions) if sessions else None
    known = store.get_transcript_sessions(conn, PROVIDER)
    written: Set[str] = set()
    stopped = False
    for session_id, path in transcript_files(root_path, wanted):
        if should_stop is not None and should_stop():
            stopped = True
            break
        counters["files"] += 1
        _ingest_file(conn, session_id, path, known, counters, written, full=full, dry_run=dry_run)
    if not stopped and summaries:
        _ingest_summaries(conn, root_path, wanted, known, counters, written, dry_run=dry_run, full=full,
                          state=state)
    if not stopped and quota:
        _ingest_quota(conn, Path(quota_path).expanduser() if quota_path else default_quota_path(), counters,
                      dry_run=dry_run)
    counters["sessions_written"] = len(written)
    counters["elapsed_s"] = round(time.monotonic() - started, 3)
    return counters


# ── CLI ──

MIN_WATCH_SECONDS = 5.0
# --watch -q: a pass whose non-zero counters equal those of the last printed pass is printed again only
# after this long (a failure that repeats every pass must not fill the journal); any change prints at once.
REPEAT_REPORT_SECONDS = 600.0
EXIT_ERRORS = 1
EXIT_USAGE = 2
EXIT_NO_TABLES = 3
_MIGRATE_HINT = 'create them with: python docs/migrate-provider-tables.py --pg "$LLM_RELAY_DB" --apply'


def _open_conn() -> Any:
    from llm_relay.proxy.db import get_conn  # lazy: importing it loads the repo env files

    conn = get_conn()
    if store._is_sqlite(conn):
        try:
            store.ensure_schema(conn)
        except Exception:
            conn.close()  # a resident --watch must not leak a connection per failed pass
            raise
    return conn


def missing_tables(conn: Any) -> List[str]:
    """``TRANSCRIPT_TABLES`` that do not exist (current schema on PostgreSQL)."""
    return [table for table, present in store.tables_present(conn, store.TRANSCRIPT_TABLES).items() if not present]


def format_summary(counters: Dict[str, Any], dry_run: bool = False) -> str:
    """The one-line report of a pass: every counter, writes first."""
    return (
        "agy-ingest{dry}: files={files} read={files_read} changed={files_changed} "
        "steps +{steps_inserted} ~{steps_updated} sessions {sessions_written} quota +{quota_rows} "
        "bad={bad_lines} dup={dup_steps} missing={missing_in_file} partial={partial_tail} "
        "unknown_types={unknown_types} unknown_keys={unknown_keys} summaries_error={summaries_error} "
        "summaries_skipped={summaries_skipped} "
        "quota_errors={quota_errors} errors={errors} {elapsed_s:.2f}s"
    ).format(dry=" (dry run)" if dry_run else "", **counters)


def is_quiet(counters: Dict[str, Any]) -> bool:
    """Nothing written, nothing to warn about (an incomplete last line is normal for a running conversation)."""
    return not any(counters[name] for name in WRITE_COUNTERS + WARNING_COUNTERS)


def _one_pass(args: Any, should_stop: Optional[Callable[[], bool]] = None,
              state: Optional[Dict[str, Any]] = None) -> Tuple[List[str], Dict[str, Any]]:
    """Open a connection, check the tables, run one pass, close. ``(missing tables, counters)``."""
    conn = _open_conn()
    try:
        missing = missing_tables(conn)
        if missing:
            return missing, new_counters()
        # Resolved after the connection: importing llm_relay.proxy.db loads the repo env files first.
        root = Path(args.root).expanduser() if args.root else default_root()
        counters = run_pass(conn, root, full=args.full, sessions=args.sessions, dry_run=args.dry_run,
                            summaries=not args.no_summaries, quota=not args.no_quota, should_stop=should_stop,
                            state=state)
        return [], counters
    finally:
        conn.close()


def _report(counters: Dict[str, Any], args: Any, last: Optional[Dict[str, Any]] = None) -> None:
    """Print a pass. ``last`` (kept by ``--watch``) remembers the last printed pass for ``-q``."""
    if args.quiet and is_quiet(counters):
        return
    if args.quiet and last is not None:
        signature = {name: value for name, value in counters.items() if name != "elapsed_s" and value}
        now = _monotonic()
        if signature == last.get("signature") and now - last["at"] < REPEAT_REPORT_SECONDS:
            return
        last["signature"], last["at"] = signature, now
    if args.json:
        print(json.dumps(dict(counters, dry_run=bool(args.dry_run)), sort_keys=False), flush=True)
    else:
        print(format_summary(counters, args.dry_run), flush=True)


def _report_missing(missing: List[str]) -> None:
    print("agy-ingest: missing table(s) {}; nothing was written. {}".format(", ".join(missing), _MIGRATE_HINT),
          file=sys.stderr)


def _watch(args: Any) -> int:
    stop = threading.Event()
    state: Dict[str, Any] = {}  # kept across passes: lets an unchanged conversation list be skipped
    last_report: Dict[str, Any] = {}

    def _request_stop(signum: int, frame: Any) -> None:
        stop.set()

    previous = {}
    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            previous[sig] = signal.signal(sig, _request_stop)
        except ValueError:  # not the main thread: no handlers, the loop still runs
            pass
    try:
        while not stop.is_set():
            try:
                missing, counters = _one_pass(args, should_stop=stop.is_set, state=state)
            except Exception as exc:
                logger.warning("pass failed (%s); next pass in %s s", type(exc).__name__, args.watch)
            else:
                if missing:
                    _report_missing(missing)
                    return EXIT_NO_TABLES
                _report(counters, args, last_report)
            stop.wait(args.watch)
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m llm_relay.antigravity.ingest",
        description="Collect agy's own transcripts, conversation list and quota snapshot into the provider_* "
                    "tables (reads the agy home, writes only the database).")
    parser.add_argument("--watch", type=float, metavar="SECONDS",
                        help="repeat every SECONDS (at least {:g}); SIGTERM / SIGINT finish the current file "
                             "and exit 0".format(MIN_WATCH_SECONDS))
    parser.add_argument("--root", help="agy home (default: $LLM_RELAY_AGY_HOME or {})".format(DEFAULT_HOME))
    parser.add_argument("--session", dest="sessions", action="append", metavar="ID",
                        help="only this conversation id (repeatable)")
    parser.add_argument("--full", action="store_true", help="read every transcript, even unchanged ones")
    parser.add_argument("--dry-run", action="store_true", help="only SELECT; count what would be written")
    parser.add_argument("--no-quota", action="store_true", help="skip the quota snapshot")
    parser.add_argument("--no-summaries", action="store_true", help="skip conversation_summaries.db")
    parser.add_argument("--json", action="store_true", help="print the counters as one JSON line")
    parser.add_argument("-q", "--quiet", action="store_true",
                        help="print nothing for a pass that wrote nothing and has nothing to warn about; with "
                             "--watch, repeat a pass like the last printed one only every 10 minutes")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    """Exit 0 = done, 1 = the (last) pass had errors, 2 = usage, 3 = a transcript table is missing."""
    parser = _parser()
    args = parser.parse_args(argv)  # exits 2 on a usage error
    if args.watch is not None and not (math.isfinite(args.watch) and args.watch >= MIN_WATCH_SECONDS):
        parser.error("--watch takes at least {:g} seconds".format(MIN_WATCH_SECONDS))
    if not logging.getLogger().handlers:
        logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if args.watch is not None:
        return _watch(args)
    try:
        missing, counters = _one_pass(args)
    except Exception as exc:
        logger.error("pass failed (%s)", type(exc).__name__)
        return EXIT_ERRORS
    if missing:
        _report_missing(missing)
        return EXIT_NO_TABLES
    _report(counters, args)
    return EXIT_ERRORS if counters["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
