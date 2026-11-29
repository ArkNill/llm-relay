"""Read-only reports over the provider_* tables -- ``python -m llm_relay.antigravity.report``.

    quota                         latest remaining fraction per quota bucket
    recent [-n N]                 the last N recorded conversations (delegations and interactive sessions)
    show SESSION_ID [--thinking]  the stored turns of one conversation (optionally with the thinking blocks)
    aux [-n N] [--type T]         generate calls stored without a turn row (checkpoint, web_search, ...)
    blobs [--kind K]              stored system prompts, tool lists and model / experiment snapshots
    blob SHA_PREFIX               the body of one stored blob as indented JSON
    transcripts [-n N]            the last N conversations collected from agy's own transcript files
    transcript SESSION [--width N] [--thinking]
                                  the collected steps of one conversation (SESSION: id or a prefix of 8+)
    usage [--days N] [--by K]     model calls and tokens per local day and model (or session)

Nothing here writes. The data comes from the Antigravity relay (see ``app.py``),
except ``transcripts``, ``transcript`` and ``usage``: they read only the
``TRANSCRIPT_TABLES`` the collector fills (``llm_relay.antigravity.ingest``).
``aux``, ``blobs`` and ``blob`` read columns and a table added in 2026-11; on a
store migrated before them they print one line pointing at
``docs/migrate-provider-columns.py`` and exit 1. The transcript commands do the
same, pointing at ``docs/migrate-provider-tables.py``, when a transcript table
is missing.

SQL here never holds a literal ``?`` or ``%``: the PostgreSQL wrapper of
``llm_relay.proxy.db`` turns every ``?`` into ``%s``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timedelta
from typing import Any, Dict, Iterable, List, Optional, Tuple

from llm_relay.antigravity import PROVIDER, store


def _conn() -> Any:
    from llm_relay.proxy.db import get_conn  # lazy: importing it loads the repo env files

    return get_conn()


def _when(ts: Any) -> str:
    """Local wall-clock text for a stored ts (datetime on PostgreSQL, epoch float on SQLite)."""
    if ts is None:
        return ""
    if hasattr(ts, "astimezone"):
        return ts.astimezone().strftime("%m-%d %H:%M:%S")
    try:
        return datetime.fromtimestamp(float(ts)).strftime("%m-%d %H:%M:%S")
    except (TypeError, ValueError, OSError):
        return str(ts)


def _json(value: Any) -> Any:
    if isinstance(value, (str, bytes)):
        try:
            return json.loads(value)
        except ValueError:
            return None
    return value


def quota(conn: Any) -> List[Dict[str, Any]]:
    rows = store.get_latest_quota(conn, PROVIDER)
    return [
        {
            "bucket_id": r["bucket_id"],
            "window": r.get("quota_window"),
            "remaining_pct": None if r.get("remaining_fraction") is None else round(r["remaining_fraction"] * 100, 1),
            "reset_time": r.get("reset_time"),
            "recorded": _when(r.get("ts")),
        }
        for r in rows
    ]


def recent(conn: Any, limit: int = 10) -> List[Dict[str, Any]]:
    """The last ``limit`` conversations, newest first, with their size and cost."""
    cur = conn.execute(
        "SELECT id, ts, session_id, turn_number, model, last_user_prompt, request_row_id FROM provider_turns "
        "WHERE provider = ? ORDER BY id DESC LIMIT ?",
        (PROVIDER, max(limit, 1) * 40),
    )
    sessions: Dict[str, Dict[str, Any]] = {}
    order: List[str] = []
    for raw in cur.fetchall():
        row = dict(raw)
        sid = row["session_id"]
        if sid not in sessions:
            if len(order) >= limit:
                continue
            order.append(sid)
            sessions[sid] = {"session_id": sid, "last": _when(row["ts"]), "model": row["model"], "turns": 0,
                             "prompt": row["last_user_prompt"], "request_ids": [], "first_turn": row["turn_number"]}
        entry = sessions[sid]
        entry["turns"] += 1
        if row["turn_number"] <= entry["first_turn"]:
            entry["first_turn"] = row["turn_number"]
            entry["prompt"] = row["last_user_prompt"]
        if row["request_row_id"] is not None:
            entry["request_ids"].append(row["request_row_id"])
    out = []
    for sid in order:
        entry = sessions[sid]
        ids = entry.pop("request_ids")
        entry.pop("first_turn")
        peak = output = thinking = 0
        latency = 0.0
        if ids:
            marks = ", ".join(["?"] * len(ids))
            for raw in conn.execute(
                "SELECT prompt_tokens, output_tokens, thinking_tokens, latency_ms FROM provider_requests "
                "WHERE id IN ({})".format(marks), tuple(ids),
            ).fetchall():
                r = dict(raw)
                peak = max(peak, r["prompt_tokens"] or 0)
                output += r["output_tokens"] or 0
                thinking += r["thinking_tokens"] or 0
                latency += r["latency_ms"] or 0.0
        entry.update({"peak_context": peak, "output_tokens": output, "thinking_tokens": thinking,
                      "model_seconds": round(latency / 1000.0, 1)})
        out.append(entry)
    return out


def _block_text(block: Dict[str, Any], width: int) -> str:
    kind = block.get("type")
    if kind == "text":
        text = block.get("text") or ""
    elif kind == "thinking":
        text = "(thinking) " + (block.get("thinking") or "")
    elif kind == "tool_use":
        text = "[tool_use {}] {}".format(block.get("name"), json.dumps(block.get("input"), ensure_ascii=False))
    elif kind == "tool_result":
        text = "[tool_result {}] {}".format(block.get("name"), json.dumps(block.get("content"), ensure_ascii=False))
    else:
        text = "[{}]".format(kind)
    text = text.strip()
    return text if width <= 0 or len(text) <= width else text[:width] + " …"


def show(conn: Any, session_id: str, width: int = 600, thinking: bool = False) -> List[str]:
    """Readable lines for one conversation: each turn's new messages, then the model's answer.

    ``thinking`` adds the turn's thinking blocks as ``(thinking) ...`` lines just
    before its answer lines.
    """
    cur = conn.execute(
        "SELECT turn_number, ts, storage_mode, model, request_messages, response_message, thinking_blocks"
        " FROM provider_turns WHERE provider = ? AND session_id = ? ORDER BY turn_number, id",
        (PROVIDER, session_id),
    )
    lines: List[str] = []
    for raw in cur.fetchall():
        row = dict(raw)
        lines.append("=== turn {} · {} · {} · {}".format(row["turn_number"], _when(row["ts"]), row["model"],
                                                      row["storage_mode"]))
        for message in _json(row["request_messages"]) or []:
            for block in message.get("content") or []:
                lines.append("{:>9}: {}".format(message.get("role"), _block_text(block, width)))
        if thinking:
            for block in _json(row["thinking_blocks"]) or []:
                lines.append("{:>9}: {}".format("answer", _block_text(block, width)))
        for block in _json(row["response_message"]) or []:
            lines.append("{:>9}: {}".format("answer", _block_text(block, width)))
    return lines


class SchemaMissing(RuntimeError):
    """The store predates the columns or table a report needs; the message names them."""


_MIGRATE_HINT = "run docs/migrate-provider-columns.py"
_AUX_COLUMNS = ("response_message", "thinking_blocks")


def _require_request_columns(conn: Any, columns: Iterable[str]) -> None:
    present = store.request_columns_present(conn)
    missing = [column for column in columns if column not in present]
    if missing:
        raise SchemaMissing("provider_requests has no {} column yet: {}".format(", ".join(missing), _MIGRATE_HINT))


def _require_blobs(conn: Any) -> None:
    if not store.tables_present(conn, store.OPTIONAL_TABLES).get("provider_blobs"):
        raise SchemaMissing("there is no provider_blobs table yet: {}".format(_MIGRATE_HINT))


def _blocks_text(blocks: Iterable[Any], width: int) -> str:
    """Blocks on one line, cut at ``width`` characters (0 = all)."""
    text = " ".join(_block_text(block, 0) for block in blocks if isinstance(block, dict))
    text = " ".join(text.split())
    return text if width <= 0 or len(text) <= width else text[:width] + " …"


def aux(conn: Any, limit: int = 10, request_type: Optional[str] = None, width: int = 200) -> List[Dict[str, Any]]:
    """The newest ``limit`` request rows that carry a body of their own, newest first.

    These are generate calls without a turn row (``checkpoint``, ``web_search``,
    an interrupted agent call, ...). ``web_search`` and ``agent_monitoring``
    rows have no session id: match them to a conversation by time. ``body`` is
    the answer blocks, then the thinking blocks, on one line.
    """
    _require_request_columns(conn, _AUX_COLUMNS)
    sql = ("SELECT ts, request_type, session_id, model, output_tokens, thinking_tokens, stream_end,"
           " response_message, thinking_blocks FROM provider_requests WHERE provider = ?"
           " AND (response_message IS NOT NULL OR thinking_blocks IS NOT NULL)")
    params: List[Any] = [PROVIDER]
    if request_type:
        sql += " AND request_type = ?"
        params.append(request_type)
    sql += " ORDER BY id DESC LIMIT ?"
    params.append(max(limit, 1))
    out = []
    for raw in conn.execute(sql, tuple(params)).fetchall():
        row = dict(raw)
        blocks = list(_json(row["response_message"]) or []) + list(_json(row["thinking_blocks"]) or [])
        out.append({
            "when": _when(row["ts"]),
            "request_type": row["request_type"],
            "session_id": row["session_id"],
            "model": row["model"],
            "output_tokens": row["output_tokens"],
            "thinking_tokens": row["thinking_tokens"],
            "stream_end": row["stream_end"],
            "body": _blocks_text(blocks, width),
        })
    return out


def blobs(conn: Any, kind: Optional[str] = None) -> List[Dict[str, Any]]:
    """Stored blobs newest first (the body itself is not read)."""
    _require_blobs(conn)
    sql = "SELECT ts, kind, sha256, size_bytes FROM provider_blobs WHERE provider = ?"
    params: List[Any] = [PROVIDER]
    if kind:
        sql += " AND kind = ?"
        params.append(kind)
    sql += " ORDER BY ts DESC, id DESC"
    return [
        {"when": _when(row["ts"]), "kind": row["kind"], "sha256": row["sha256"], "size_bytes": row["size_bytes"]}
        for row in (dict(raw) for raw in conn.execute(sql, tuple(params)).fetchall())
    ]


def blob(conn: Any, sha_prefix: str, limit: int = 5) -> List[Dict[str, Any]]:
    """Blobs whose sha256 starts with ``sha_prefix`` (at most ``limit``, oldest first), body parsed."""
    _require_blobs(conn)
    prefix = sha_prefix.strip().lower()
    if not prefix:
        return []
    # substr with parameters instead of LIKE 'x%': no literal % in the SQL (see the module docstring).
    rows = conn.execute(
        "SELECT ts, kind, sha256, size_bytes, body FROM provider_blobs"
        " WHERE provider = ? AND substr(sha256, 1, ?) = ? ORDER BY id LIMIT ?",
        (PROVIDER, len(prefix), prefix, max(limit, 1)),
    ).fetchall()
    out = []
    for raw in rows:
        row = dict(raw)
        out.append({"when": _when(row["ts"]), "kind": row["kind"], "sha256": row["sha256"],
                    "size_bytes": row["size_bytes"], "body": _json(row["body"])})
    return out


# ── Transcript collector tables (provider_transcript_steps / provider_transcript_sessions) ──
# Every statement below runs unchanged on SQLite and PostgreSQL: "?" parameters only, no date
# functions (ts is an epoch float on SQLite and a datetime on PostgreSQL, so days are cut and
# grouped in Python through store.ts_epoch), and no NULLS FIRST/LAST (the two order NULL apart).

_TRANSCRIPT_HINT = "run docs/migrate-provider-tables.py"
SESSION_PREFIX_MIN = 8  # shorter text must be a whole session id
_TOOL_ARGS_WIDTH = 200  # characters of a tool call's JSON arguments kept by ``transcript``
_TITLE_WIDTH = 60
COMPACTION = "(compaction)"  # the model label of CHECKPOINT rows, whose model column is NULL
NO_MODEL = "(none)"  # any other token-carrying row without a model


def _require_transcripts(conn: Any) -> None:
    present = store.tables_present(conn, store.TRANSCRIPT_TABLES)
    missing = [table for table in store.TRANSCRIPT_TABLES if not present.get(table)]
    if missing:
        raise SchemaMissing("there is no {} table yet: {}".format(", ".join(missing), _TRANSCRIPT_HINT))


def _flat(text: Any, width: int) -> str:
    """``text`` on one line, cut at ``width`` characters (0 = all)."""
    text = " ".join(str(text or "").split())
    return text if width <= 0 or len(text) <= width else text[:width] + " …"


def match_sessions(conn: Any, text: str) -> List[str]:
    """Collected session ids that ``text`` names: the id itself, or every id it is a prefix of.

    A prefix shorter than ``SESSION_PREFIX_MIN`` characters only matches the
    whole id. Ids come from both transcript tables (a conversation can have a
    session row without steps, and steps written before their session row).
    """
    _require_transcripts(conn)
    text = text.strip()
    if not text:
        return []
    found = set()
    for table in store.TRANSCRIPT_TABLES:
        # substr with parameters instead of LIKE 'x%': no literal % in the SQL (see the module docstring).
        rows = conn.execute(
            "SELECT DISTINCT session_id FROM {} WHERE provider = ? AND substr(session_id, 1, ?) = ?".format(table),
            (PROVIDER, len(text), text),
        ).fetchall()
        found.update(dict(row)["session_id"] for row in rows)
    if text in found:
        return [text]
    if len(text) < SESSION_PREFIX_MIN:
        return []
    return sorted(found)


def transcripts(conn: Any, limit: int = 10) -> List[Dict[str, Any]]:
    """The ``limit`` collected conversations with the newest last step first (those without steps last).

    ``calls`` counts the steps with ``input_tokens`` (model calls and
    compactions), ``peak_context`` is the largest ``input_tokens + cache_read``
    of one step and ``output_tokens`` the sum (answer + thinking). ``title``
    falls back to the first ``USER_INPUT`` of the conversation.
    """
    _require_transcripts(conn)
    sessions = [dict(raw) for raw in conn.execute(
        "SELECT session_id, parent_session_id, title, last_step_ts FROM provider_transcript_sessions"
        " WHERE provider = ? ORDER BY CASE WHEN last_step_ts IS NULL THEN 1 ELSE 0 END, last_step_ts DESC, id DESC"
        " LIMIT ?",
        (PROVIDER, max(limit, 1)),
    ).fetchall()]
    if not sessions:
        return []
    ids = [row["session_id"] for row in sessions]
    stats: Dict[str, Dict[str, Any]] = {}
    for raw in conn.execute(
        "SELECT session_id, COUNT(*) AS steps,"
        " SUM(CASE WHEN input_tokens IS NOT NULL THEN 1 ELSE 0 END) AS calls,"
        " MAX(CASE WHEN input_tokens IS NOT NULL THEN input_tokens + COALESCE(cache_read, 0) END) AS peak,"
        " SUM(output_tokens) AS output FROM provider_transcript_steps"
        " WHERE provider = ? AND session_id IN ({}) GROUP BY session_id".format(", ".join(["?"] * len(ids))),
        tuple([PROVIDER] + ids),
    ).fetchall():
        row = dict(raw)
        stats[row["session_id"]] = row
    out = []
    for session in sessions:
        sid = session["session_id"]
        stat = stats.get(sid) or {}
        last_model = conn.execute(
            "SELECT model FROM provider_transcript_steps WHERE provider = ? AND session_id = ?"
            " AND model IS NOT NULL ORDER BY step_index DESC LIMIT 1",
            (PROVIDER, sid),
        ).fetchone()
        title = session["title"]
        if not title:
            first = conn.execute(
                "SELECT content FROM provider_transcript_steps WHERE provider = ? AND session_id = ?"
                " AND step_type = ? ORDER BY step_index LIMIT 1",
                (PROVIDER, sid, "USER_INPUT"),
            ).fetchone()
            title = dict(first)["content"] if first else None
        out.append({
            "session_id": sid,
            "last": _when(session["last_step_ts"]),
            "model": dict(last_model)["model"] if last_model else None,
            "steps": int(stat.get("steps") or 0),
            "calls": int(stat.get("calls") or 0),
            "peak_context": int(stat.get("peak") or 0),
            "output_tokens": int(stat.get("output") or 0),
            "parent_session_id": session["parent_session_id"] or None,
            "title": _flat(title, 0)[:_TITLE_WIDTH],
        })
    return out


def _tool_call_text(call: Any, width: int) -> str:
    if not isinstance(call, dict):
        return "[tool ?]"
    args = json.dumps(call.get("args"), ensure_ascii=False)
    keep = _TOOL_ARGS_WIDTH if width <= 0 else min(width, _TOOL_ARGS_WIDTH)
    return "[tool {}] {}".format(call.get("name"), _flat(args, keep))


def transcript(conn: Any, session_id: str, width: int = 600, thinking: bool = False) -> List[str]:
    """Readable lines for one collected conversation (``session_id`` exact), in step order.

    Each step is a header ``#N when TYPE/STATUS`` (plus ``model in= cache= out=``
    when the step carries tokens), then one line each for its thinking (only
    with ``thinking``), body, tool calls, error and media. Body, thinking and
    error are cut at ``width`` characters (0 = all) and put on one line; tool
    arguments keep at most 200 characters.
    """
    _require_transcripts(conn)
    rows = conn.execute(
        "SELECT step_index, ts, step_type, status, model, input_tokens, cache_read, output_tokens,"
        " content, thinking, error, tool_calls, media FROM provider_transcript_steps"
        " WHERE provider = ? AND session_id = ? ORDER BY step_index, id",
        (PROVIDER, session_id),
    ).fetchall()
    if not rows:
        return []
    lines: List[str] = []
    meta = conn.execute(
        "SELECT parent_session_id, title FROM provider_transcript_sessions WHERE provider = ? AND session_id = ?",
        (PROVIDER, session_id),
    ).fetchone()
    header = "=== {} · {} steps".format(session_id, len(rows))
    if meta:
        meta = dict(meta)
        if meta["parent_session_id"]:
            header += " · sub of {}".format(meta["parent_session_id"])
        if meta["title"]:
            header += " · " + _flat(meta["title"], 0)
    lines.append(header)
    for raw in rows:
        row = dict(raw)
        head = "#{} {} {}/{}".format(row["step_index"], _when(row["ts"]), row["step_type"] or "?", row["status"] or "?")
        if row["input_tokens"] is not None or row["output_tokens"] is not None:
            label = row["model"] or (COMPACTION if row["step_type"] == "CHECKPOINT" else NO_MODEL)
            head += "  {} in={} cache={} out={}".format(label, row["input_tokens"], row["cache_read"],
                                                         row["output_tokens"])
        lines.append(head)
        if thinking and row["thinking"]:
            lines.append("    (thinking) " + _flat(row["thinking"], width))
        if row["content"]:
            lines.append("    " + _flat(row["content"], width))
        for call in _json(row["tool_calls"]) or []:
            lines.append("    " + _tool_call_text(call, width))
        if row["error"]:
            lines.append("    [error] " + _flat(row["error"], width))
        for item in _json(row["media"]) or []:
            lines.append("    [media {}]".format(item.get("mime_type") if isinstance(item, dict) else "?"))
    return lines


def _day_start(now: float, days: int) -> float:
    """Epoch of local midnight ``days - 1`` days before the day of ``now`` (days=1 = since today 00:00)."""
    day = datetime.fromtimestamp(now).date() - timedelta(days=max(days, 1) - 1)
    return datetime(day.year, day.month, day.day).timestamp()


def usage(conn: Any, days: int = 7, by: str = "model", now: Optional[float] = None) -> List[Dict[str, Any]]:
    """Calls and token sums per (local date, model) since local midnight ``days - 1`` days ago, date then key order.

    A call is a step with any of the three token columns. ``by="session"`` keys
    the rows by session_id instead of model. CHECKPOINT rows (model NULL) are
    keyed ``(compaction)``; other token rows without a model ``(none)``.
    ``output_tokens`` is answer + thinking (the transcript does not split them).
    """
    if by not in ("model", "session"):
        raise ValueError("by must be 'model' or 'session'")
    _require_transcripts(conn)
    since = _day_start(time.time() if now is None else now, days)
    rows = conn.execute(
        "SELECT ts, session_id, step_type, model, input_tokens, cache_read, output_tokens"
        " FROM provider_transcript_steps WHERE provider = ? AND ts >= ?"
        " AND (input_tokens IS NOT NULL OR cache_read IS NOT NULL OR output_tokens IS NOT NULL)",
        (PROVIDER, store.ts_value(conn, since)),
    ).fetchall()
    groups: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for raw in rows:
        row = dict(raw)
        epoch = store.ts_epoch(row["ts"])
        date = datetime.fromtimestamp(epoch).strftime("%Y-%m-%d") if epoch is not None else "?"
        if by == "session":
            key = row["session_id"]
        else:
            key = row["model"] or (COMPACTION if row["step_type"] == "CHECKPOINT" else NO_MODEL)
        entry = groups.setdefault((date, key), {"date": date, "key": key, "calls": 0, "input_tokens": 0,
                                                "cache_read": 0, "output_tokens": 0})
        entry["calls"] += 1
        for column in ("input_tokens", "cache_read", "output_tokens"):
            entry[column] += int(row[column] or 0)
    return [groups[key] for key in sorted(groups)]


def usage_total(rows: Iterable[Dict[str, Any]]) -> Dict[str, int]:
    total = {"calls": 0, "input_tokens": 0, "cache_read": 0, "output_tokens": 0}
    for row in rows:
        for column in total:
            total[column] += row[column]
    return total


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m llm_relay.antigravity.report",
                                     description="Read-only reports on recorded Antigravity traffic.")
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("quota", help="latest remaining quota per bucket")
    p_recent = sub.add_parser("recent", help="last recorded conversations")
    p_recent.add_argument("-n", type=int, default=10)
    p_show = sub.add_parser("show", help="stored turns of one conversation")
    p_show.add_argument("session_id")
    p_show.add_argument("--width", type=int, default=600, help="characters kept per block (0 = all)")
    p_show.add_argument("--thinking", action="store_true", help="also print each turn's thinking blocks")
    p_aux = sub.add_parser("aux", help="generate calls stored without a turn row")
    p_aux.add_argument("-n", type=int, default=10)
    p_aux.add_argument("--type", dest="request_type", help="only this request_type (e.g. checkpoint)")
    p_aux.add_argument("--width", type=int, default=200, help="characters of body kept (0 = all)")
    p_blobs = sub.add_parser("blobs", help="stored system prompts, tool lists and snapshots")
    p_blobs.add_argument("--kind", help="only this kind (e.g. system_instruction)")
    p_blob = sub.add_parser("blob", help="the body of one stored blob")
    p_blob.add_argument("sha_prefix")
    p_transcripts = sub.add_parser("transcripts", help="last conversations collected from agy's transcript files")
    p_transcripts.add_argument("-n", type=int, default=10)
    p_transcript = sub.add_parser("transcript", help="collected steps of one conversation")
    p_transcript.add_argument("session", help="session id, or a prefix of {}+ characters".format(SESSION_PREFIX_MIN))
    p_transcript.add_argument("--width", type=int, default=600, help="characters kept per body (0 = all)")
    p_transcript.add_argument("--thinking", action="store_true", help="also print each step's thinking")
    p_usage = sub.add_parser("usage", help="model calls and tokens per local day from the collected transcripts")
    p_usage.add_argument("--days", type=int, default=7, help="today and the N-1 days before it")
    p_usage.add_argument("--by", choices=("model", "session"), default="model", help="second grouping key")
    args = parser.parse_args(argv)
    if not args.command:
        parser.print_help(sys.stderr)
        return 2
    conn = _conn()
    try:
        return _run(conn, args)
    except SchemaMissing as exc:
        print(str(exc), file=sys.stderr)
        return 1
    finally:
        conn.close()


def _run(conn: Any, args: argparse.Namespace) -> int:
    if args.command == "quota":
        for row in quota(conn):
            print("{:<26} {:<7} remaining {:>5}%  resets {}  (recorded {})".format(
                row["bucket_id"], row["window"] or "", row["remaining_pct"], row["reset_time"], row["recorded"]))
    elif args.command == "recent":
        for row in recent(conn, args.n):
            print("{}  {}  {:<22} turns={:<2} peak_ctx={:<7} out={:<5} think={:<6} {:>6}s  {}".format(
                row["last"], row["session_id"], row["model"] or "", row["turns"], row["peak_context"],
                row["output_tokens"], row["thinking_tokens"], row["model_seconds"],
                (row["prompt"] or "").replace("\n", " ")[:70]))
    elif args.command == "aux":
        for row in aux(conn, args.n, args.request_type, args.width):
            print("{}  {:<16} {}  {:<22} out={:<5} think={:<6} {:<10} {}".format(
                row["when"], row["request_type"] or "", row["session_id"] or "-", row["model"] or "",
                row["output_tokens"] or 0, row["thinking_tokens"] or 0, row["stream_end"] or "", row["body"]))
    elif args.command == "blobs":
        for row in blobs(conn, args.kind):
            print("{}  {:<18} {}  {:>9} bytes".format(row["when"], row["kind"], row["sha256"][:12], row["size_bytes"]))
    elif args.command == "blob":
        found = blob(conn, args.sha_prefix)
        if len(found) != 1:
            if not found:
                print("no stored blob with sha256 starting {!r}".format(args.sha_prefix), file=sys.stderr)
            else:
                print("sha256 prefix {!r} matches more than one blob; give more characters:".format(args.sha_prefix),
                      file=sys.stderr)
                for row in found:
                    print("  {}  {}".format(row["kind"], row["sha256"]), file=sys.stderr)
            return 1
        print(json.dumps(found[0]["body"], ensure_ascii=False, indent=2))
    elif args.command in ("transcripts", "transcript", "usage"):
        return _run_transcript_command(conn, args)
    else:
        lines = show(conn, args.session_id, args.width, thinking=args.thinking)
        if not lines:
            print("no stored turns for session {}".format(args.session_id), file=sys.stderr)
            return 1
        print("\n".join(lines))
    return 0


def _print_usage_row(label: str, key: str, row: Dict[str, Any]) -> None:
    print("{:<10}  {:<36} calls={:<5} in={:<11} cache={:<11} out={}".format(
        label, key, row["calls"], row["input_tokens"], row["cache_read"], row["output_tokens"]))


def _run_transcript_command(conn: Any, args: argparse.Namespace) -> int:
    if args.command == "transcripts":
        for row in transcripts(conn, args.n):
            sub = "sub of {}  ".format(row["parent_session_id"][:8]) if row["parent_session_id"] else ""
            print("{:<14}  {}  {:<22} steps={:<4} calls={:<3} peak_ctx={:<7} out={:<6} {}{}".format(
                row["last"] or "-", row["session_id"], row["model"] or "", row["steps"], row["calls"],
                row["peak_context"], row["output_tokens"], sub, row["title"]))
    elif args.command == "transcript":
        found = match_sessions(conn, args.session)
        if len(found) != 1:
            if found:
                print("session prefix {!r} matches more than one conversation; give more characters:".format(
                    args.session), file=sys.stderr)
                for sid in found:
                    print("  {}".format(sid), file=sys.stderr)
            elif len(args.session.strip()) < SESSION_PREFIX_MIN:
                print("no collected conversation {!r}; a prefix needs at least {} characters".format(
                    args.session, SESSION_PREFIX_MIN), file=sys.stderr)
            else:
                print("no collected conversation matches {!r}".format(args.session), file=sys.stderr)
            return 1
        lines = transcript(conn, found[0], args.width, thinking=args.thinking)
        if not lines:
            print("no collected steps for session {}".format(found[0]), file=sys.stderr)
            return 1
        print("\n".join(lines))
    else:
        rows = usage(conn, args.days, by=args.by)
        for row in rows:
            _print_usage_row(row["date"], row["key"], row)
        _print_usage_row("total", "", usage_total(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
