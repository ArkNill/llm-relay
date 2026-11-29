"""Collect the records agy writes about its own conversations into the provider_* tables.

Reads, never writes, under the agy home (``--root``, else ``LLM_RELAY_AGY_HOME``,
else ``~/.gemini/antigravity-cli``):

- ``brain/<session_id>/.system_generated/logs/transcript_full.jsonl`` -- one JSON
  object per step, one ``provider_transcript_steps`` row each. ``transcript.jsonl``
  next to it has the bodies cut short and ``chunks/`` holds byte pieces of the
  full file, so neither is read.
- ``conversation_summaries.db`` -- agy's SQLite list of conversations (title,
  parent conversation, ...), opened ``mode=ro`` for one SELECT and closed at once
  so that agy's WAL checkpoints are not held up; one ``provider_transcript_sessions``
  row per conversation.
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

Logs carry session ids, step numbers, counts and exception type names only --
never a body, a thinking summary or a tool argument (exception messages from a
database can quote the values, so they are not logged either).
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import sqlite3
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

# Step types seen in agy 1.5.17; anything else is stored but counted in unknown_types.
KNOWN_TYPES = frozenset({"USER_INPUT", "PLANNER_RESPONSE", "GENERIC", "SYSTEM_MESSAGE", "CHECKPOINT", "ERROR_MESSAGE"})
# file key -> column. A value of another type than expected goes to ``extra`` and counts in unknown_keys.
_TEXT_KEYS = {"source": "source", "type": "step_type", "status": "status", "model": "model",
              "content": "content", "thinking": "thinking", "error": "error"}
_INT_KEYS = {"input_tokens": "input_tokens", "cache_read_tokens": "cache_read", "output_tokens": "output_tokens"}
_JSON_KEYS = {"tool_calls": "tool_calls", "media": "media"}
KNOWN_KEYS = frozenset({"step_index", "created_at"} | set(_TEXT_KEYS) | set(_INT_KEYS) | set(_JSON_KEYS))

# Quota thinning: a change smaller than this is only recorded once the newest row is this old.
QUOTA_MIN_CHANGE = 0.01
QUOTA_REFRESH_SECONDS = 300.0
_FLOAT_SLACK = 1e-9  # 0.25 - 0.24 must count as a change of 0.01
_QUOTA_WINDOWS = frozenset({"5h", "weekly"})

# Counter names in report order. The first group is written rows, the second signals worth a look.
WRITE_COUNTERS = ("steps_inserted", "steps_updated", "sessions_written", "quota_rows")
WARNING_COUNTERS = ("bad_lines", "dup_steps", "missing_in_file", "unknown_types", "unknown_keys",
                    "summaries_error", "quota_errors", "errors")
COUNTERS = ("files", "files_read", "files_changed") + WRITE_COUNTERS + (
    "bad_lines", "dup_steps", "missing_in_file", "partial_tail", "unknown_types", "unknown_keys",
    "summaries_error", "quota_errors", "errors")

# "2026-11-29T05:54:09Z", with optional fraction (any number of digits) and numeric offset.
_CREATED_AT = re.compile(r"(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})(\.\d+)?(Z|z|[+-]\d{2}:?\d{2})?")


# ── Parsing (stdlib only, never raises) ──


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def parse_created_at(value: Any) -> Optional[float]:
    """Epoch seconds of an RFC 3339 time such as ``2026-11-29T05:54:09Z`` (no offset = UTC); None if unreadable."""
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
    return epoch


def _parse_line(raw: bytes, now: float, counts: Dict[str, int]) -> Optional[Dict[str, Any]]:
    """One complete line as a step dict (store.write_transcript_steps keys), or None for a bad line."""
    try:
        obj = json.loads(raw.decode("utf-8", errors="replace"))
    except Exception:  # ValueError, or RecursionError for absurd nesting
        return None
    if not isinstance(obj, dict) or not _is_int(obj.get("step_index")):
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
        if value is None or _is_int(value):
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


def parse_transcript(data: bytes, now: Optional[float] = None) -> Dict[str, Any]:
    """Parse the bytes of one transcript_full.jsonl. Never raises.

    Returns ``{"steps": {step_index: step}, "bad_lines", "dup_steps",
    "unknown_types", "unknown_keys": int, "partial_tail": bool}``. Blank lines
    are ignored; bytes after the last newline are a line still being written
    (``partial_tail``) and are not parsed; a complete line that is not a JSON
    object with an integer ``step_index`` is a bad line. When a step number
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


def read_summaries(path: Path) -> Tuple[Optional[List[Dict[str, Any]]], Optional[str]]:
    """``(rows, None)`` from agy's conversation_summaries table, or ``(None, reason)``. Read-only, never raises.

    One ``SELECT *`` on a ``mode=ro`` connection with a 1 s busy timeout, closed
    right after: a long read transaction would stop agy from checkpointing its WAL.
    """
    if not os.path.isfile(str(path)):
        return None, "missing"
    try:
        source = sqlite3.connect(Path(os.path.abspath(str(path))).as_uri() + "?mode=ro", uri=True, timeout=1.0)
    except Exception as exc:
        return None, type(exc).__name__
    try:
        source.text_factory = lambda raw: raw.decode("utf-8", errors="replace")
        cursor = source.execute("SELECT * FROM conversation_summaries")
        names = [column[0] for column in cursor.description]
        fetched = cursor.fetchall()
    except Exception as exc:
        return None, type(exc).__name__
    finally:
        source.close()
    if "conversation_id" not in names:
        return None, "no conversation_id column"
    return [dict(zip(names, row)) for row in fetched], None


def read_quota_snapshot(path: Path) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """``(snapshot, None)``, ``(None, None)`` when there is no file, or ``(None, reason)``. Never raises.

    Only ``schema`` (must be 1), ``ts`` (epoch seconds) and ``quota`` (an object)
    are looked at.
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
    snapshot read again, or a relay row written later). The same fraction: no.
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
    if previous == current:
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
    parsed = parse_transcript(data)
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
            logger.warning("session %s: writing the steps failed (%s)", session_id, type(exc).__name__)
            return
        counters["steps_inserted"] += inserted
        counters["steps_updated"] += updated
        if failures:
            # The cursor stays: the next pass reads the file again and retries what is still missing or different.
            counters["errors"] += 1
            logger.warning("session %s: %d of %d step writes failed (first: step %s, %s)", session_id,
                           len(failures), len(inserts) + len(updates), failures[0][0], failures[0][1])
            return

    # Step statistics over every stored row of the conversation: unchanged rows keep their stored ts.
    step_ts = {index: store.ts_epoch(entry[1]) for index, entry in existing.items()}
    for step in inserts + updates:
        step_ts[step["step_index"]] = step["ts"]
    known_ts = [value for value in step_ts.values() if value is not None]
    values: Dict[str, Any] = {
        "steps": len(step_ts),
        "first_step_ts": min(known_ts) if known_ts else None,
        "last_step_ts": max(known_ts) if known_ts else None,
    }
    if not parsed["partial_tail"]:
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
            logger.warning("session %s: writing the conversation row failed (%s)", session_id, type(exc).__name__)
            return
    written.add(session_id)
    known[session_id] = dict(stored or {}, **values)


def _ingest_summaries(conn: Any, root: Path, sessions: Optional[Set[str]], known: Dict[str, Dict[str, Any]],
                      counters: Dict[str, Any], written: Set[str], *, dry_run: bool) -> None:
    rows, reason = read_summaries(root / SUMMARIES_DB)
    if rows is None:
        counters["summaries_error"] += 1
        logger.warning("%s not read (%s); steps are collected without it", SUMMARIES_DB, reason)
        return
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
                logger.warning("session %s: writing the conversation metadata failed (%s)", session_id,
                               type(exc).__name__)
                continue
        written.add(session_id)
        known[session_id] = dict(stored or {}, meta_sha256=digest)


def _ingest_quota(conn: Any, path: Path, counters: Dict[str, Any], *, dry_run: bool) -> None:
    if not os.path.exists(str(path)):
        return  # no status line script running: nothing to say
    if not store.tables_present(conn, ("provider_quota",)).get("provider_quota"):
        logger.debug("no provider_quota table: quota snapshot not recorded")
        return
    snapshot, reason = read_quota_snapshot(path)
    if snapshot is None:
        if reason is not None:
            counters["quota_errors"] += 1
            logger.warning("quota snapshot not used (%s)", reason)
        return
    snapshot_ts = float(snapshot["ts"])
    latest = {row["bucket_id"]: row for row in store.get_latest_quota(conn, PROVIDER)}
    due = [store.strip_nul(bucket) for bucket in quota_buckets(snapshot)
           if quota_due(bucket, latest.get(bucket["bucket_id"]), snapshot_ts)]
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
    distinct conversation rows written.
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
        _ingest_summaries(conn, root_path, wanted, known, counters, written, dry_run=dry_run)
    if not stopped and quota:
        _ingest_quota(conn, Path(quota_path).expanduser() if quota_path else default_quota_path(), counters,
                      dry_run=dry_run)
    counters["sessions_written"] = len(written)
    counters["elapsed_s"] = round(time.monotonic() - started, 3)
    return counters
