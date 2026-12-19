"""Collect OpenAI Codex CLI rollout JSONL transcripts and rate-limit snapshots into ``provider_*`` tables.

Reads, never writes, under the Codex home(s) (repeatable ``--root``, else
``LLM_RELAY_CODEX_HOME`` supporting ``os.pathsep``-separated multiple roots,
else ``CODEX_HOME``, else ``~/.codex``):

- ``sessions/**/rollout-*.jsonl`` -- one JSON object per line, one
  ``provider_transcript_steps`` row each, plus session metadata in
  ``provider_transcript_sessions`` and rate-limit snapshots (from
  ``event_msg`` ``token_count``) in ``provider_quota``.

No network access, no Codex process, and SQLite databases inside the Codex home
(such as ``state_*.sqlite`` or ``logs_*.sqlite``) are never opened. A pass skips
a rollout whose ``(size, mtime_ns)`` matches the stored cursor, inserts unseen
steps, updates steps whose raw line changed (sha256 of the raw line), and leaves
every other row alone; nothing is ever deleted. A trailing line without a newline
is treated as still being written and left for a later pass (leaving the cursor
unchanged) until the file settles for ``TAIL_GRACE_SECONDS``. Each file is parsed
completely before any SQL runs for it, so no transaction is open during file I/O.

Usage::

    python -m llm_relay.codex.ingest                       # one pass, one summary line
    python -m llm_relay.codex.ingest --watch 30 -q         # resident: a pass every 30 s, quiet when idle
    python -m llm_relay.codex.ingest --root /a --root /b --full --dry-run --json

The database is ``LLM_RELAY_DB`` (``llm_relay.proxy.db.get_conn``); SQLite gets
the tables from ``store.ensure_schema``, PostgreSQL from
``docs/migrate-provider-tables.py`` -- until then the collector exits 3 without
writing. Exit 1 = the pass counted ``errors`` (the file is retried next pass).

Logs carry session ids, step numbers, counts and exception type names only --
never a prompt, message body, thinking text or tool argument (exception messages
from a database can quote values, so they are not logged either).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import re
import signal
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

from llm_relay.antigravity import store
from llm_relay.codex import PROVIDER

logger = logging.getLogger("llm-relay.codex-ingest")

DEFAULT_HOME = "~/.codex"

# Step types recognized from Codex rollouts (including 0.179.0); anything else is stored
# and counted in unknown_types.
KNOWN_TYPES = frozenset({
    "session_meta",
    "turn_context",
    "token_usage_record",
    "world_state",
    "compacted",
    "response_item:message",
    "response_item:reasoning",
    "response_item:function_call",
    "response_item:function_call_output",
    "response_item:custom_tool_call",
    "response_item:custom_tool_call_output",
    "response_item:web_search_call",
    "response_item:local_shell_call",
    "response_item:additional_tools",
    "response_item:configuration_update",
    "event_msg:token_count",
    "event_msg:task_started",
    "event_msg:task_complete",
    "event_msg:item_completed",
    "event_msg:user_message",
    "event_msg:agent_message",
    "event_msg:agent_reasoning",
    "event_msg:thread_settings_applied",
    "event_msg:turn_aborted",
    "event_msg:context_compacted",
    "event_msg:error",
})

KNOWN_ENVELOPE_KEYS = frozenset({"timestamp", "ordinal", "type", "payload", "metadata"})

# PostgreSQL INTEGER is signed 32-bit; Python's datetime ends in year 9999.
INT32_MAX = 2 ** 31 - 1
_TS_MAX = datetime(9999, 12, 31, 23, 59, 59, tzinfo=timezone.utc).timestamp()

# A last line without a newline in a file left alone this long is no longer being written.
TAIL_GRACE_SECONDS = 120.0
# The same failure of the same session is logged once, then at most once per this many seconds.
WARNING_REPEAT_SECONDS = 3600.0

# Quota thinning: a change smaller than this is only recorded once the newest row is this old.
QUOTA_MIN_CHANGE = 0.01
QUOTA_REFRESH_SECONDS = 300.0
_FLOAT_SLACK = 1e-9  # 0.25 - 0.24 must count as a change of 0.01
# Closer than this = the same fraction (PostgreSQL REAL is float4, accurate to ~6e-8).
QUOTA_SAME_VALUE = 1e-6
QUOTA_TS_MIN = 1577836800.0  # 2020-01-01T00:00:00Z
QUOTA_TS_AHEAD_SECONDS = 300.0

_TITLE_MAX_CHARS = 120
_PREVIEW_MAX_CHARS = 240
# Cap peeked first line so a malformed multi-megabyte line without a newline cannot exhaust RAM.
_PEEK_MAX_BYTES = 256 * 1024

# Counter names in report order. The first group is written rows, the second signals worth a look.
WRITE_COUNTERS = ("steps_inserted", "steps_updated", "sessions_written", "quota_rows")
WARNING_COUNTERS = ("bad_lines", "dup_steps", "missing_in_file", "unknown_types", "unknown_keys",
                    "quota_errors", "errors")
COUNTERS = ("files", "files_read", "files_changed") + WRITE_COUNTERS + (
    "bad_lines", "dup_steps", "missing_in_file", "partial_tail", "unknown_types", "unknown_keys",
    "quota_errors", "errors")

# "2026-12-19T08:22:06.872Z", with optional fraction and numeric offset.
_TIMESTAMP_RE = re.compile(r"(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})(\.\d+)?(Z|z|[+-]\d{2}:?\d{2})?")
# Standard Codex rollout stem: rollout-YYYY-MM-DDTHH-MM-SS-<session_id>
_ROLLOUT_STEM_RE = re.compile(r"^rollout-\d{4}-\d{2}-\d{2}T\d{2}-\d{2}-\d{2}-(.+)$")

# Harness-injected user-role context prefixes that must not become session title/preview.
_HARNESS_USER_PREFIXES = (
    "# AGENTS.md instructions",
    "<INSTRUCTIONS>",
    "<environment_context>",
    "<user_instructions>",
    "<permissions instructions>",
    "<skills_instructions>",
    "<turn_aborted>",
)


# ── Helpers (stdlib only, never raises) ──


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _is_int32(value: Any) -> bool:
    """A non-negative int that fits in a PostgreSQL INTEGER column."""
    return _is_int(value) and 0 <= value <= INT32_MAX


def _opt_str(value: Any) -> Optional[str]:
    return value if isinstance(value, str) else None


def _nonempty_str(value: Any) -> Optional[str]:
    return value if isinstance(value, str) and value else None


def parse_timestamp(value: Any) -> Optional[float]:
    """Epoch seconds of an RFC 3339 timestamp (no offset = UTC); None if unreadable."""
    if not isinstance(value, str):
        return None
    match = _TIMESTAMP_RE.fullmatch(value.strip())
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


def _format_iso_utc(epoch: float) -> Optional[str]:
    if not _is_number(epoch) or not 0.0 <= float(epoch) <= _TS_MAX:
        return None
    try:
        dt = datetime.fromtimestamp(float(epoch), tz=timezone.utc)
    except (ValueError, OverflowError, OSError):
        return None
    return dt.isoformat().replace("+00:00", "Z")


def _json_byte_len(value: Any) -> int:
    if value is None:
        return 0
    if isinstance(value, str):
        return len(value.encode("utf-8", errors="replace"))
    try:
        return len(json.dumps(value, separators=(",", ":"), ensure_ascii=False).encode("utf-8", errors="replace"))
    except Exception:
        return len(str(value).encode("utf-8", errors="replace"))


def _make_title(text: str) -> Optional[str]:
    for line in text.splitlines():
        collapsed = " ".join(line.split())
        if collapsed:
            return collapsed[:_TITLE_MAX_CHARS]
    return None


def _make_preview(text: str) -> Optional[str]:
    stripped = text.strip()
    if not stripped:
        return None
    return stripped[:_PREVIEW_MAX_CHARS]


def _is_harness_user_message(payload: Dict[str, Any], text: Optional[str]) -> bool:
    """True when a ``role == 'user'`` message is harness-injected context rather than a user prompt."""
    passthrough = payload.get("internal_chat_message_metadata_passthrough")
    if isinstance(passthrough, dict):
        kinds = passthrough.get("content_item_kinds")
        if isinstance(kinds, list) and kinds:
            str_kinds = [k for k in kinds if isinstance(k, str)]
            if str_kinds:
                if any(k == "user" or k.startswith("user.") for k in str_kinds):
                    return False
                return True
    if text:
        stripped = text.lstrip()
        if any(stripped.startswith(prefix) for prefix in _HARNESS_USER_PREFIXES):
            return True
    return False


def _extract_content_parts(content: Any) -> Tuple[Optional[str], Optional[List[Dict[str, Any]]]]:
    """Extract joined text and lightweight media descriptors from message/item content."""
    if isinstance(content, str):
        return (content if content else None), None
    if not isinstance(content, list):
        return None, None
    texts: List[str] = []
    media: List[Dict[str, Any]] = []
    for block in content:
        if isinstance(block, str):
            if block:
                texts.append(block)
            continue
        if not isinstance(block, dict):
            continue
        btype = _opt_str(block.get("type")) or ""
        btype_lower = btype.lower()
        if btype_lower in ("input_image", "image_url", "image"):
            item: Dict[str, Any] = {"type": btype or "image"}
            url = block.get("image_url") or block.get("url")
            if isinstance(url, dict):
                url = url.get("url")
            if isinstance(url, str):
                if url.startswith("data:"):
                    item["data_uri_bytes"] = len(url)
                else:
                    item["url"] = url
            media.append(item)
            continue
        text = block.get("text")
        if isinstance(text, str) and text:
            texts.append(text)
    return ("\n".join(texts) if texts else None), (media or None)


def _extract_reasoning_text(payload: Dict[str, Any]) -> Optional[str]:
    parts: List[str] = []
    for field in ("summary", "content"):
        text, _ = _extract_content_parts(payload.get(field))
        if text and text not in parts:
            parts.append(text)
    return "\n".join(parts) if parts else None


def _summarize_additional_tools(tools: Any) -> Dict[str, Any]:
    """Summarize Codex 0.179.0 ``additional_tools`` payloads without storing full schemas."""
    if not isinstance(tools, list):
        return {"tool_count": 0, "tool_names": []}
    names: List[str] = []
    namespaces: List[str] = []
    for entry in tools:
        if not isinstance(entry, dict):
            continue
        etype = entry.get("type")
        ename = _nonempty_str(entry.get("name"))
        nested = entry.get("tools")
        if etype == "namespace" and isinstance(nested, list):
            if ename:
                namespaces.append(ename)
            for child in nested:
                if not isinstance(child, dict):
                    continue
                cname = _nonempty_str(child.get("name"))
                if cname:
                    names.append("{}.{}".format(ename, cname) if ename else cname)
        elif ename:
            names.append(ename)
    summary: Dict[str, Any] = {"tool_count": len(names), "tool_names": names}
    if namespaces:
        summary["namespaces"] = namespaces
    return summary


def _extract_usage_sig(usage: Any) -> Optional[Tuple[int, int, int, int, int]]:
    if not isinstance(usage, dict):
        return None
    raw = [
        usage.get(k) if _is_int(usage.get(k)) else None
        for k in ("input_tokens", "cached_input_tokens", "output_tokens",
                  "reasoning_output_tokens", "total_tokens")
    ]
    if all(v is None for v in raw):
        return None
    return tuple(0 if v is None else v for v in raw)  # type: ignore[return-value]


def _extract_token_columns(
    usage: Dict[str, Any],
    *,
    includes_reasoning: Optional[bool],
    extra: Dict[str, Any],
    counts: Dict[str, int],
) -> Tuple[Optional[int], Optional[int], Optional[int]]:
    """Map Codex usage dict to ``(input_tokens, cache_read, output_tokens)`` safely within int32."""
    raw_in = usage.get("input_tokens")
    raw_cache = usage.get("cached_input_tokens")
    raw_out = usage.get("output_tokens")
    raw_reasoning = usage.get("reasoning_output_tokens")
    raw_total = usage.get("total_tokens")
    raw_cache_write = usage.get("cache_write_input_tokens")

    inp: Optional[int] = None
    if raw_in is not None:
        if _is_int32(raw_in):
            inp = raw_in
        else:
            extra["input_tokens_raw"] = raw_in
            counts["unknown_keys"] += 1

    cache_read: Optional[int] = None
    if raw_cache is not None:
        if _is_int32(raw_cache):
            cache_read = raw_cache
        else:
            extra["cached_input_tokens_raw"] = raw_cache
            counts["unknown_keys"] += 1

    reasoning: Optional[int] = None
    if raw_reasoning is not None:
        if _is_int32(raw_reasoning):
            reasoning = raw_reasoning
            extra["reasoning_output_tokens"] = reasoning
        else:
            extra["reasoning_output_tokens_raw"] = raw_reasoning
            counts["unknown_keys"] += 1

    if raw_cache_write is not None and _is_int32(raw_cache_write):
        extra["cache_write_input_tokens"] = raw_cache_write
    if raw_total is not None and _is_int32(raw_total):
        extra["total_tokens"] = raw_total
    if isinstance(includes_reasoning, bool):
        extra["last_usage_includes_reasoning"] = includes_reasoning

    out: Optional[int] = None
    if raw_out is not None:
        if _is_int32(raw_out):
            if reasoning is None or reasoning == 0:
                out = raw_out
            elif includes_reasoning is True:
                out = raw_out
            elif includes_reasoning is False:
                combined = raw_out + reasoning
                if _is_int32(combined):
                    out = combined
                else:
                    extra["output_tokens_raw"] = combined
                    counts["unknown_keys"] += 1
            else:
                # Infer from total_tokens when last_usage_includes_reasoning is absent.
                if inp is not None and _is_int32(raw_total) and inp + raw_out == raw_total:
                    out = raw_out
                else:
                    combined = raw_out + reasoning
                    if _is_int32(combined):
                        out = combined
                    else:
                        extra["output_tokens_raw"] = combined
                        counts["unknown_keys"] += 1
        else:
            extra["output_tokens_raw"] = raw_out
            counts["unknown_keys"] += 1
    elif reasoning is not None:
        out = reasoning

    return inp, cache_read, out


def _quota_window_label(window_minutes: Any) -> Optional[str]:
    if not _is_int(window_minutes) or window_minutes <= 0:
        return None
    if window_minutes == 300:
        return "5h"
    if window_minutes == 10080:
        return "weekly"
    return "{}m".format(window_minutes)


def _format_reset_time(resets_at: Any) -> Optional[str]:
    if _is_number(resets_at):
        epoch = float(resets_at)
        if epoch <= 0.0 or epoch > _TS_MAX:
            return None
        return _format_iso_utc(epoch)
    if isinstance(resets_at, str) and resets_at and not resets_at.startswith("1970-"):
        if parse_timestamp(resets_at) is not None:
            return resets_at
    return None


def rate_limits_to_buckets(rate_limits: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Convert Codex ``token_count`` ``rate_limits`` into ``store.log_quota`` bucket dicts.

    Supports both single-window Pro (``primary`` 10080m/weekly, ``secondary=None``)
    and dual-window plans (``primary`` 300m/5h, ``secondary`` 10080m/weekly).
    """
    limit_id = _nonempty_str(rate_limits.get("limit_id")) or "codex"
    plan_type = _nonempty_str(rate_limits.get("plan_type"))
    limit_name = _nonempty_str(rate_limits.get("limit_name"))
    buckets: List[Dict[str, Any]] = []
    for slot in ("primary", "secondary"):
        window = rate_limits.get(slot)
        if not isinstance(window, dict):
            continue
        used = window.get("used_percent")
        if not _is_number(used):
            continue
        remaining = max(0.0, min(1.0, 1.0 - float(used) / 100.0))
        buckets.append({
            "bucket_id": "{}:{}".format(limit_id, slot),
            "quota_window": _quota_window_label(window.get("window_minutes")),
            "remaining_fraction": remaining,
            "reset_time": _format_reset_time(window.get("resets_at")),
            "group_name": plan_type,
            "display_name": limit_name,
        })
    return buckets


def quota_due(bucket: Dict[str, Any], latest: Optional[Dict[str, Any]], snapshot_ts: float) -> bool:
    """Whether a rate-limit bucket is worth a row, given the newest stored row of that bucket (or None)."""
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


def meta_sha256(meta: Dict[str, Any]) -> str:
    """sha256 of the canonical JSON of session metadata."""
    return hashlib.sha256(json.dumps(meta, sort_keys=True, separators=(",", ":")).encode("ascii")).hexdigest()


def _parse_session_source(source: Any) -> Tuple[Optional[str], Optional[str], Optional[int]]:
    """Return ``(source_label, parent_session_id, nesting_depth)`` from ``session_meta.payload.source``."""
    if isinstance(source, str) and source:
        return source, None, None
    if isinstance(source, dict):
        subagent = source.get("subagent")
        if isinstance(subagent, dict):
            spawn = subagent.get("thread_spawn")
            if isinstance(spawn, dict):
                parent = _nonempty_str(spawn.get("parent_thread_id"))
                depth = spawn.get("depth") if _is_int32(spawn.get("depth")) else None
                return "subagent", parent, depth
            return "subagent", None, None
        keys = [k for k in source if isinstance(k, str)]
        return (keys[0] if keys else None), None, None
    return None, None, None


# ── Rollout Parsing (stdlib only, never raises) ──


def _empty_step(step_index: int, ts: float, line_sha256: str) -> Dict[str, Any]:
    return {
        "step_index": step_index,
        "ts": ts,
        "source": None,
        "step_type": None,
        "status": None,
        "model": None,
        "input_tokens": None,
        "cache_read": None,
        "output_tokens": None,
        "content": None,
        "thinking": None,
        "error": None,
        "tool_calls": None,
        "media": None,
        "extra": None,
        "line_sha256": line_sha256,
    }


def _parse_line(
    raw: bytes,
    fallback_index: int,
    now: float,
    state: Dict[str, Any],
    result: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    """Parse one complete rollout JSONL line into a step dict, updating ``state`` and ``result``."""
    try:
        obj = json.loads(raw.decode("utf-8", errors="replace"))
    except Exception:
        return None
    if not isinstance(obj, dict):
        return None
    top_type = _nonempty_str(obj.get("type"))
    if top_type is None:
        return None

    extra: Dict[str, Any] = {}
    raw_ordinal = obj.get("ordinal")
    if raw_ordinal is not None:
        if _is_int32(raw_ordinal):
            step_index = raw_ordinal
        else:
            if not _is_int32(fallback_index):
                return None
            step_index = fallback_index
            extra["ordinal_raw"] = raw_ordinal
            result["unknown_keys"] += 1
    else:
        if not _is_int32(fallback_index):
            return None
        step_index = fallback_index

    for key, value in obj.items():
        if key not in KNOWN_ENVELOPE_KEYS:
            extra[key] = value
            result["unknown_keys"] += 1

    epoch = parse_timestamp(obj.get("timestamp"))
    ts_valid = epoch is not None
    if epoch is None:
        epoch = now
        if "timestamp" in obj:
            extra["timestamp_raw"] = obj["timestamp"]

    step = _empty_step(step_index, epoch, hashlib.sha256(raw).hexdigest())
    payload = obj.get("payload")
    payload_dict = payload if isinstance(payload, dict) else {}

    if top_type == "session_meta":
        step["step_type"] = "session_meta"
        step["source"] = "system"
        sid = _nonempty_str(payload_dict.get("id")) or _nonempty_str(payload_dict.get("session_id"))
        if sid and not state["session_id"]:
            state["session_id"] = sid
        cwd = _nonempty_str(payload_dict.get("cwd"))
        if not cwd:
            roots = payload_dict.get("runtime_workspace_roots")
            if isinstance(roots, list):
                for entry in roots:
                    if _nonempty_str(entry):
                        cwd = entry
                        break
        if cwd:
            state["workspace_uris"] = cwd
        cli_version = _nonempty_str(payload_dict.get("cli_version"))
        if cli_version:
            state["cli_version"] = cli_version
            state["agent_name"] = cli_version
        source_label, parent_id, depth = _parse_session_source(payload_dict.get("source"))
        if source_label:
            state["source_label"] = source_label
        forked = _nonempty_str(payload_dict.get("forked_from_id"))
        if forked:
            state["parent_session_id"] = forked
        elif parent_id:
            state["parent_session_id"] = parent_id
        if depth is not None:
            state["nesting_depth"] = depth

        base_inst = payload_dict.get("base_instructions")
        if isinstance(base_inst, dict):
            prov = base_inst.get("provenance")
            if isinstance(prov, dict):
                prov_model = _nonempty_str(prov.get("model"))
                if prov_model and not state["active_model"]:
                    state["active_model"] = prov_model
            inst_text = base_inst.get("text")
            if isinstance(inst_text, str):
                extra["base_instructions_chars"] = len(inst_text)
        elif isinstance(base_inst, str):
            extra["base_instructions_chars"] = len(base_inst)

        for field in ("cwd", "originator", "cli_version", "thread_source", "model_provider", "history_mode"):
            val = payload_dict.get(field)
            if val is not None:
                extra[field] = val
        if source_label is not None:
            extra["source"] = source_label
        step["model"] = state["active_model"]

    elif top_type == "turn_context":
        step["step_type"] = "turn_context"
        step["source"] = "system"
        model = _nonempty_str(payload_dict.get("model"))
        if model:
            state["active_model"] = model
        cwd = _nonempty_str(payload_dict.get("cwd"))
        if cwd and not state["workspace_uris"]:
            state["workspace_uris"] = cwd
        step["model"] = state["active_model"]
        state["pending_usage_record"] = None
        state["pending_token_count"] = None
        for field in ("turn_id", "root_turn_id", "cwd", "approval_policy", "summary", "sandbox_policy"):
            val = payload_dict.get(field)
            if val is not None:
                extra[field] = val
        effort = payload_dict.get("effort")
        if effort is None:
            effort = payload_dict.get("reasoning_effort")
        if effort is not None:
            extra["effort"] = effort

    elif top_type == "world_state":
        step["step_type"] = "world_state"
        step["source"] = "system"
        ws_state = payload_dict.get("state")
        if isinstance(ws_state, dict):
            ws_model = ws_state.get("model")
            if isinstance(ws_model, dict) and _nonempty_str(ws_model.get("model")) and not state["active_model"]:
                state["active_model"] = ws_model["model"]
            extra["state_keys"] = sorted(str(k) for k in ws_state.keys())
        step["model"] = state["active_model"]
        if "full" in payload_dict:
            extra["full"] = payload_dict.get("full")
        extra["state_bytes"] = _json_byte_len(ws_state)

    elif top_type == "token_usage_record":
        step["step_type"] = "token_usage_record"
        step["source"] = "system"
        model = _nonempty_str(payload_dict.get("model"))
        if model:
            state["active_model"] = model
        step["model"] = state["active_model"]
        for field in ("turn_id", "root_turn_id", "response_id"):
            val = payload_dict.get(field)
            if val is not None:
                extra[field] = val
        usage = payload_dict.get("usage")
        thread_usage = payload_dict.get("thread_token_usage")
        if isinstance(usage, dict):
            usage_sig = _extract_usage_sig(usage)
            total_sig = _extract_usage_sig(thread_usage)
            deduped = (
                (usage_sig is not None and usage_sig == state["pending_token_count"])
                or (total_sig is not None and total_sig == state["last_counted_total"])
            )
            if deduped:
                extra["deduped"] = True
                if usage_sig == state["pending_token_count"]:
                    state["pending_token_count"] = None
                if _is_int32(usage.get("reasoning_output_tokens")):
                    extra["reasoning_output_tokens"] = usage["reasoning_output_tokens"]
            else:
                inp, cache_read, out = _extract_token_columns(
                    usage, includes_reasoning=None, extra=extra, counts=result)
                step["input_tokens"] = inp
                step["cache_read"] = cache_read
                step["output_tokens"] = out
                state["pending_usage_record"] = usage_sig
                if total_sig is not None:
                    state["last_counted_total"] = total_sig

    elif top_type == "compacted":
        step["step_type"] = "compacted"
        step["source"] = "system"
        step["model"] = state["active_model"]
        step["content"] = _opt_str(payload_dict.get("message"))
        repl = payload_dict.get("replacement_history")
        if isinstance(repl, list):
            extra["replacement_history_count"] = len(repl)

    elif top_type == "response_item":
        sub = _nonempty_str(payload_dict.get("type")) or "unknown"
        step["step_type"] = "response_item:{}".format(sub)
        step["model"] = state["active_model"]
        if sub == "message":
            role = _nonempty_str(payload_dict.get("role"))
            step["source"] = role
            step["status"] = _opt_str(payload_dict.get("status"))
            text, media = _extract_content_parts(payload_dict.get("content"))
            step["content"] = text
            step["media"] = media
            if role == "user" and text and not _is_harness_user_message(payload_dict, text):
                if state["title"] is None:
                    state["title"] = _make_title(text)
                if state["preview"] is None:
                    state["preview"] = _make_preview(text)
                if ts_valid:
                    state["last_user_input_ts"] = epoch
            for field in ("id", "phase"):
                val = payload_dict.get(field)
                if val is not None:
                    extra[field] = val
            passthrough = payload_dict.get("internal_chat_message_metadata_passthrough")
            if isinstance(passthrough, dict):
                if _nonempty_str(passthrough.get("turn_id")):
                    extra["turn_id"] = passthrough["turn_id"]
                kinds = passthrough.get("content_item_kinds")
                if isinstance(kinds, list) and kinds:
                    extra["content_item_kinds"] = kinds

        elif sub == "reasoning":
            step["source"] = "assistant"
            step["thinking"] = _extract_reasoning_text(payload_dict)
            if _nonempty_str(payload_dict.get("id")):
                extra["id"] = payload_dict["id"]
            enc = payload_dict.get("encrypted_content")
            if isinstance(enc, str) and enc:
                extra["has_encrypted_content"] = True
                extra["encrypted_content_bytes"] = len(enc)

        elif sub == "function_call":
            step["source"] = "assistant"
            step["status"] = _opt_str(payload_dict.get("status"))
            call: Dict[str, Any] = {"type": "function_call"}
            for field in ("name", "call_id", "arguments"):
                val = payload_dict.get(field)
                if val is not None:
                    call[field] = val
            step["tool_calls"] = [call]
            if _nonempty_str(payload_dict.get("id")):
                extra["id"] = payload_dict["id"]

        elif sub == "custom_tool_call":
            step["source"] = "assistant"
            step["status"] = _opt_str(payload_dict.get("status"))
            call = {"type": "custom_tool_call"}
            for field in ("name", "call_id", "input"):
                val = payload_dict.get(field)
                if val is not None:
                    call[field] = val
            step["tool_calls"] = [call]
            if _nonempty_str(payload_dict.get("id")):
                extra["id"] = payload_dict["id"]

        elif sub == "web_search_call":
            step["source"] = "assistant"
            step["status"] = _opt_str(payload_dict.get("status"))
            call = {"type": "web_search_call"}
            for field in ("id", "status", "action"):
                val = payload_dict.get(field)
                if val is not None:
                    call[field] = val
            step["tool_calls"] = [call]

        elif sub == "local_shell_call":
            step["source"] = "assistant"
            step["status"] = _opt_str(payload_dict.get("status"))
            call = {"type": "local_shell_call"}
            for field in ("call_id", "status", "action"):
                val = payload_dict.get(field)
                if val is not None:
                    call[field] = val
            step["tool_calls"] = [call]

        elif sub in ("function_call_output", "custom_tool_call_output"):
            step["source"] = "tool"
            output = payload_dict.get("output")
            if isinstance(output, str):
                step["content"] = output
            elif isinstance(output, list):
                text, media = _extract_content_parts(output)
                step["content"] = text
                step["media"] = media
            elif output is not None:
                step["content"] = json.dumps(output, ensure_ascii=False)
            if _nonempty_str(payload_dict.get("call_id")):
                extra["call_id"] = payload_dict["call_id"]

        elif sub == "additional_tools":
            step["source"] = _nonempty_str(payload_dict.get("role")) or "developer"
            if _nonempty_str(payload_dict.get("id")):
                extra["id"] = payload_dict["id"]
            extra.update(_summarize_additional_tools(payload_dict.get("tools")))

        elif sub == "configuration_update":
            step["source"] = "system"
            for key, val in payload_dict.items():
                if key != "type" and val is not None:
                    extra[key] = val

        else:
            step["source"] = _nonempty_str(payload_dict.get("role")) or "system"
            for key, val in payload_dict.items():
                if key != "type" and val is not None:
                    extra[key] = val

    elif top_type == "event_msg":
        sub = _nonempty_str(payload_dict.get("type")) or "unknown"
        step["step_type"] = "event_msg:{}".format(sub)
        step["model"] = state["active_model"]
        if sub == "token_count":
            step["source"] = "system"
            info = payload_dict.get("info")
            if isinstance(info, dict):
                ctx_win = info.get("model_context_window")
                if _is_int32(ctx_win):
                    extra["model_context_window"] = ctx_win
                last_usage = info.get("last_token_usage")
                total_usage = info.get("total_token_usage")
                inc_reasoning = info.get("last_usage_includes_reasoning")
                if not isinstance(inc_reasoning, bool):
                    inc_reasoning = None
                if isinstance(last_usage, dict):
                    usage_sig = _extract_usage_sig(last_usage)
                    total_sig = _extract_usage_sig(total_usage)
                    deduped = (
                        (usage_sig is not None and usage_sig == state["pending_usage_record"])
                        or (total_sig is not None and total_sig == state["last_counted_total"])
                    )
                    if deduped:
                        extra["deduped"] = True
                        if usage_sig == state["pending_usage_record"]:
                            state["pending_usage_record"] = None
                        if _is_int32(last_usage.get("reasoning_output_tokens")):
                            extra["reasoning_output_tokens"] = last_usage["reasoning_output_tokens"]
                        if inc_reasoning is not None:
                            extra["last_usage_includes_reasoning"] = inc_reasoning
                    else:
                        inp, cache_read, out = _extract_token_columns(
                            last_usage, includes_reasoning=inc_reasoning, extra=extra, counts=result)
                        step["input_tokens"] = inp
                        step["cache_read"] = cache_read
                        step["output_tokens"] = out
                        state["pending_token_count"] = usage_sig
                        if total_sig is not None:
                            state["last_counted_total"] = total_sig
            rate_limits = payload_dict.get("rate_limits")
            if rate_limits is not None:
                if not isinstance(rate_limits, dict):
                    result["quota_errors"] += 1
                else:
                    if _nonempty_str(rate_limits.get("plan_type")):
                        extra["plan_type"] = rate_limits["plan_type"]
                    if _nonempty_str(rate_limits.get("limit_id")):
                        extra["limit_id"] = rate_limits["limit_id"]
                    buckets = rate_limits_to_buckets(rate_limits)
                    if buckets:
                        if QUOTA_TS_MIN <= epoch <= now + QUOTA_TS_AHEAD_SECONDS:
                            result["quota_events"].append((epoch, buckets))
                        else:
                            result["quota_errors"] += 1

        elif sub == "task_started":
            step["source"] = "system"
            step["status"] = "started"
            state["status"] = "active"
            state["pending_usage_record"] = None
            state["pending_token_count"] = None
            for field in ("turn_id", "root_turn_id", "started_at", "model_context_window",
                          "collaboration_mode_kind"):
                val = payload_dict.get(field)
                if val is not None:
                    extra[field] = val

        elif sub == "task_complete":
            step["source"] = "system"
            step["status"] = "completed"
            state["status"] = "completed"
            step["content"] = _opt_str(payload_dict.get("last_agent_message"))
            for field in ("turn_id", "root_turn_id", "started_at", "completed_at",
                          "duration_ms", "time_to_first_token_ms"):
                val = payload_dict.get(field)
                if val is not None:
                    extra[field] = val

        elif sub == "item_completed":
            step["status"] = "completed"
            item = payload_dict.get("item")
            item_dict = item if isinstance(item, dict) else {}
            item_type = _nonempty_str(item_dict.get("type"))
            if item_type == "UserMessage":
                step["source"] = "user"
                text, media = _extract_content_parts(item_dict.get("content"))
                step["content"] = text
                step["media"] = media
                if text and not _is_harness_user_message(item_dict, text):
                    if state["title"] is None:
                        state["title"] = _make_title(text)
                    if state["preview"] is None:
                        state["preview"] = _make_preview(text)
                    if ts_valid:
                        state["last_user_input_ts"] = epoch
            elif item_type in ("Reasoning", "AgentReasoning"):
                step["source"] = "assistant"
                step["thinking"] = _extract_reasoning_text(item_dict)
            elif item_type == "AgentMessage":
                step["source"] = "assistant"
                text, media = _extract_content_parts(item_dict.get("content"))
                step["content"] = text
                step["media"] = media
            else:
                step["source"] = "system"
                text, media = _extract_content_parts(item_dict.get("content"))
                step["content"] = text
                step["media"] = media
            if item_type:
                extra["item_type"] = item_type
            if _nonempty_str(item_dict.get("id")):
                extra["item_id"] = item_dict["id"]
            if _nonempty_str(item_dict.get("phase")):
                extra["phase"] = item_dict["phase"]
            for field in ("turn_id", "content_token_count", "started_at_ms", "completed_at_ms"):
                val = payload_dict.get(field)
                if val is not None:
                    extra[field] = val

        elif sub == "user_message":
            step["source"] = "user"
            text = _opt_str(payload_dict.get("message"))
            if text is None:
                text, _ = _extract_content_parts(payload_dict.get("content"))
            step["content"] = text
            if text and not _is_harness_user_message(payload_dict, text):
                if state["title"] is None:
                    state["title"] = _make_title(text)
                if state["preview"] is None:
                    state["preview"] = _make_preview(text)
                if ts_valid:
                    state["last_user_input_ts"] = epoch
            media_items: List[Dict[str, Any]] = []
            for key in ("images", "local_images"):
                imgs = payload_dict.get(key)
                if isinstance(imgs, list) and imgs:
                    media_items.append({"type": key, "count": len(imgs)})
            if media_items:
                step["media"] = media_items

        elif sub == "agent_message":
            step["source"] = "assistant"
            text = _opt_str(payload_dict.get("message"))
            if text is None:
                text, _ = _extract_content_parts(payload_dict.get("content"))
            step["content"] = text

        elif sub == "agent_reasoning":
            step["source"] = "assistant"
            step["thinking"] = _opt_str(payload_dict.get("text")) or _opt_str(payload_dict.get("message"))

        elif sub == "thread_settings_applied":
            step["source"] = "system"
            ts_settings = payload_dict.get("thread_settings")
            if isinstance(ts_settings, dict):
                ts_model = _nonempty_str(ts_settings.get("model"))
                if ts_model:
                    state["active_model"] = ts_model
                    step["model"] = ts_model
                for field in ("model", "reasoning_effort", "approval_policy", "cwd"):
                    val = ts_settings.get(field)
                    if val is not None:
                        extra[field] = val

        elif sub == "turn_aborted":
            step["source"] = "system"
            step["status"] = "aborted"
            state["status"] = "aborted"
            step["error"] = _opt_str(payload_dict.get("reason"))

        elif sub == "error":
            step["source"] = "system"
            step["status"] = "error"
            state["status"] = "error"
            step["error"] = _opt_str(payload_dict.get("message")) or _opt_str(payload_dict.get("error"))

        elif sub == "context_compacted":
            step["source"] = "system"
            for key, val in payload_dict.items():
                if key != "type" and val is not None:
                    extra[key] = val

        else:
            step["source"] = "system"
            for key, val in payload_dict.items():
                if key != "type" and val is not None:
                    extra[key] = val

    else:
        step["step_type"] = top_type
        step["source"] = "system"
        step["model"] = state["active_model"]
        if payload is not None:
            extra["payload"] = payload

    if step["step_type"] not in KNOWN_TYPES:
        result["unknown_types"] += 1
    step["extra"] = extra or None
    return step


def parse_rollout(
    data: bytes,
    *,
    fallback_session_id: str,
    now: Optional[float] = None,
    accept_tail: bool = False,
) -> Dict[str, Any]:
    """Parse the bytes of one Codex ``rollout-*.jsonl`` file. Never raises.

    Returns ``{"session_id": str, "steps": {step_index: step}, "meta": dict,
    "quota_events": [(ts, [bucket, ...]), ...], "bad_lines": int,
    "dup_steps": int, "unknown_types": int, "unknown_keys": int,
    "quota_errors": int, "partial_tail": bool}``.
    """
    stamp = time.time() if now is None else now
    result: Dict[str, Any] = {
        "session_id": fallback_session_id,
        "steps": {},
        "meta": {},
        "quota_events": [],
        "bad_lines": 0,
        "dup_steps": 0,
        "unknown_types": 0,
        "unknown_keys": 0,
        "quota_errors": 0,
        "partial_tail": False,
    }
    state: Dict[str, Any] = {
        "session_id": None,
        "active_model": None,
        "workspace_uris": None,
        "cli_version": None,
        "agent_name": None,
        "source_label": None,
        "parent_session_id": None,
        "nesting_depth": None,
        "title": None,
        "preview": None,
        "status": None,
        "last_user_input_ts": None,
        "pending_usage_record": None,
        "pending_token_count": None,
        "last_counted_total": None,
    }

    lines = data.split(b"\n")
    tail = lines.pop()  # empty when the file ends with a newline
    if tail.strip():
        if accept_tail:
            lines.append(tail)
        else:
            result["partial_tail"] = True

    next_index = 0
    for raw in lines:
        if not raw.strip():
            continue
        fallback_idx = next_index
        next_index += 1
        try:
            step = _parse_line(raw, fallback_idx, stamp, state, result)
        except Exception:
            step = None
        if step is None:
            result["bad_lines"] += 1
            continue
        idx = step["step_index"]
        if idx in result["steps"]:
            result["dup_steps"] += 1
        result["steps"][idx] = step

    session_id = state["session_id"] or fallback_session_id
    result["session_id"] = store.strip_nul(session_id)

    source_label = state["source_label"]
    cli_version = state["cli_version"]
    if source_label and cli_version:
        conv_source: Optional[str] = "{}/{}".format(source_label, cli_version)
    else:
        conv_source = source_label or cli_version

    result["meta"] = {
        "parent_session_id": state["parent_session_id"],
        "nesting_depth": state["nesting_depth"],
        "summary_step_count": None,
        "agent_name": state["agent_name"] or "codex-cli",
        "title": state["title"],
        "preview": state["preview"],
        "workspace_uris": state["workspace_uris"],
        "status": state["status"],
        "conv_source": conv_source,
        "last_modified_time": None,
        "last_user_input_time": (
            _format_iso_utc(state["last_user_input_ts"])
            if state["last_user_input_ts"] is not None else None
        ),
    }
    return result


# ── Root discovery & File I/O ──


def _dedupe_paths(paths: Sequence[Path]) -> List[Path]:
    seen: Set[str] = set()
    unique: List[Path] = []
    for path in paths:
        norm = os.path.abspath(str(path.expanduser()))
        if norm not in seen:
            seen.add(norm)
            unique.append(Path(norm))
    return unique


def default_roots() -> List[Path]:
    """Resolve default Codex home root(s): ``LLM_RELAY_CODEX_HOME`` > ``CODEX_HOME`` > ``~/.codex``."""
    multi = os.environ.get("LLM_RELAY_CODEX_HOME")
    if multi:
        parts = [part.strip() for part in multi.split(os.pathsep) if part.strip()]
        if parts:
            return _dedupe_paths([Path(part) for part in parts])
    single = os.environ.get("CODEX_HOME")
    if single and single.strip():
        return _dedupe_paths([Path(single.strip())])
    return _dedupe_paths([Path(DEFAULT_HOME)])


def _normalize_roots(roots: Union[str, os.PathLike, Iterable[Any]]) -> List[Path]:
    if isinstance(roots, (str, os.PathLike)):
        return _dedupe_paths([Path(roots)])
    return _dedupe_paths([Path(root) for root in roots])


def _candidate_ids_from_path(path: str) -> Tuple[str, str]:
    """Return ``(preferred_id, stem)`` derived from a rollout filename without reading the file."""
    stem = Path(path).stem
    match = _ROLLOUT_STEM_RE.match(stem)
    if match:
        return match.group(1), stem
    return stem, stem


def _peek_session_id(path: str) -> Optional[str]:
    """Read only the first line of a rollout file to discover ``session_meta.payload.id``."""
    try:
        with open(path, "rb") as handle:
            first = handle.readline(_PEEK_MAX_BYTES)
    except OSError:
        return None
    if not first.strip():
        return None
    try:
        obj = json.loads(first.decode("utf-8", errors="replace"))
    except Exception:
        return None
    if not isinstance(obj, dict) or obj.get("type") != "session_meta":
        return None
    payload = obj.get("payload")
    if not isinstance(payload, dict):
        return None
    sid = _nonempty_str(payload.get("id")) or _nonempty_str(payload.get("session_id"))
    return store.strip_nul(sid) if sid else None


def rollout_files(roots: Sequence[Path]) -> List[str]:
    """Sorted list of readable ``<root>/sessions/**/rollout-*.jsonl`` file paths across ``roots``."""
    found: List[str] = []
    seen_real: Set[str] = set()
    for root in roots:
        sessions_dir = os.path.join(str(root), "sessions")
        if not os.path.isdir(sessions_dir):
            logger.warning("codex home has no readable sessions directory "
                           "(check --root / LLM_RELAY_CODEX_HOME / CODEX_HOME)")
            continue
        for dirpath, dirnames, filenames in os.walk(sessions_dir, followlinks=False):
            dirnames.sort()
            for name in sorted(filenames):
                if not (name.startswith("rollout-") and name.endswith(".jsonl")):
                    continue
                full_path = os.path.join(dirpath, name)
                if not os.path.isfile(full_path):
                    continue
                real = os.path.realpath(full_path)
                if real in seen_real:
                    continue
                seen_real.add(real)
                found.append(full_path)
    return found


def _read_bytes(path: str) -> bytes:
    with open(path, "rb") as handle:
        return handle.read()


def _rollback(conn: Any) -> None:
    rollback = getattr(conn, "rollback", None)
    if rollback is not None:
        try:
            rollback()
        except Exception:
            pass


# (kind, session id, exception type) -> monotonic time of the last WARNING; one process, all passes.
_last_warned: Dict[Tuple[str, str, str], float] = {}
_monotonic = time.monotonic


def _warn_limited(key: Tuple[str, str, str], message: str, *args: Any) -> None:
    """WARNING the first time, then at most once per ``WARNING_REPEAT_SECONDS`` for the same key."""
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


# ── One pass ──


def _ingest_file(
    conn: Any,
    path: str,
    known: Dict[str, Dict[str, Any]],
    known_file_keys: Set[Tuple[int, int]],
    counters: Dict[str, Any],
    written: Set[str],
    quota_events: List[Tuple[float, List[Dict[str, Any]]]],
    *,
    wanted: Optional[Set[str]],
    full: bool,
    dry_run: bool,
) -> None:
    """Bring one rollout's steps and session metadata up to date. Counts every outcome; never raises."""
    preferred_id, stem = _candidate_ids_from_path(path)
    # Fast-path session filter check when --session is active.
    if wanted is not None and preferred_id not in wanted and stem not in wanted:
        peeked = _peek_session_id(path)
        if peeked not in wanted:
            return
    counters["files"] += 1

    try:
        stat = os.stat(path)  # before reading: a file that grows meanwhile is picked up again next pass
    except OSError as exc:
        counters["errors"] += 1
        logger.warning("session %s: cannot stat the rollout (%s)", preferred_id, type(exc).__name__)
        return

    file_key = (stat.st_size, stat.st_mtime_ns)

    # Fast-path cursor check without reading the entire file.
    if not full:
        stored_fast = known.get(preferred_id)
        if stored_fast is None and preferred_id != stem:
            stored_fast = known.get(stem)
        if stored_fast is not None and (stored_fast.get("file_size"), stored_fast.get("file_mtime_ns")) == file_key:
            return
        if file_key in known_file_keys:
            peeked = _peek_session_id(path)
            if peeked is not None:
                stored_peek = known.get(peeked)
                if (stored_peek is not None
                        and (stored_peek.get("file_size"), stored_peek.get("file_mtime_ns")) == file_key):
                    return

    try:
        data = _read_bytes(path)
    except OSError as exc:
        counters["errors"] += 1
        logger.warning("session %s: cannot read the rollout (%s)", preferred_id, type(exc).__name__)
        return

    settled = len(data) == stat.st_size and time.time() - stat.st_mtime_ns / 1e9 > TAIL_GRACE_SECONDS
    parsed = parse_rollout(data, fallback_session_id=stem, accept_tail=settled)
    del data

    session_id: str = parsed["session_id"]
    if wanted is not None and session_id not in wanted:
        return

    stored = known.get(session_id)
    unchanged = stored is not None and (stored.get("file_size"), stored.get("file_mtime_ns")) == file_key
    if not unchanged:
        counters["files_changed"] += 1
    counters["files_read"] += 1

    for name in ("bad_lines", "dup_steps", "unknown_types", "unknown_keys", "quota_errors"):
        counters[name] += parsed[name]
    if parsed["partial_tail"]:
        counters["partial_tail"] += 1
    if parsed["quota_events"]:
        quota_events.extend(parsed["quota_events"])

    steps: Dict[int, Dict[str, Any]] = parsed["steps"]

    # The file is completely parsed; from here on only SQL.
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
        logger.warning("session %s: %d stored steps are not in the rollout (kept)", session_id, missing)

    failed: Set[int] = set()
    if dry_run:
        counters["steps_inserted"] += len(inserts)
        counters["steps_updated"] += len(updates)
    elif inserts or updates:
        try:
            inserted, updated, failures = store.write_transcript_steps(
                conn, provider=PROVIDER, session_id=session_id, inserts=inserts, updates=updates,
                ingested_at=time.time())
        except Exception as exc:
            _rollback(conn)
            counters["errors"] += 1
            _warn_limited(("commit", session_id, type(exc).__name__), "session %s: writing the steps failed (%s)",
                          session_id, type(exc).__name__)
            return
        counters["steps_inserted"] += inserted
        counters["steps_updated"] += updated
        if failures:
            counters["errors"] += 1
            failed = {index for index, _ in failures}
            _warn_limited(("steps", session_id, failures[0][1]),
                          "session %s: %d of %d step writes failed (first: step %s, %s)", session_id,
                          len(failures), len(inserts) + len(updates), failures[0][0], failures[0][1])

    step_ts = {index: store.ts_epoch(entry[1]) for index, entry in existing.items()}
    for step in inserts + updates:
        if step["step_index"] not in failed:
            step_ts[step["step_index"]] = step["ts"]
    known_ts = [value for value in step_ts.values() if value is not None]
    last_ts = max(known_ts) if known_ts else None

    file_values: Dict[str, Any] = {
        "steps": len(step_ts),
        "first_step_ts": min(known_ts) if known_ts else None,
        "last_step_ts": last_ts,
    }
    if not parsed["partial_tail"] and not failed:
        file_values["file_size"], file_values["file_mtime_ns"] = file_key

    meta = dict(parsed["meta"])
    if last_ts is not None:
        meta["last_modified_time"] = _format_iso_utc(last_ts)
    digest = meta_sha256(meta)

    meta_changed = stored is None or stored.get("meta_sha256") != digest
    file_changed = _session_changed(stored, file_values)
    if not meta_changed and not file_changed:
        return

    values = dict(file_values)
    if meta_changed:
        values.update(meta)
        values["meta_sha256"] = digest

    if not dry_run:
        try:
            store.upsert_transcript_session(conn, provider=PROVIDER, session_id=session_id, values=values,
                                            now=time.time())
        except Exception as exc:
            _rollback(conn)
            counters["errors"] += 1
            _warn_limited(("session", session_id, type(exc).__name__),
                          "session %s: writing the session row failed (%s)", session_id, type(exc).__name__)
            return
    written.add(session_id)
    updated_known = dict(stored or {}, **file_values)
    if meta_changed:
        updated_known["meta_sha256"] = digest
    known[session_id] = updated_known
    if "file_size" in file_values and "file_mtime_ns" in file_values:
        known_file_keys.add(file_key)


def _ingest_quota_events(
    conn: Any,
    quota_events: List[Tuple[float, List[Dict[str, Any]]]],
    counters: Dict[str, Any],
    *,
    dry_run: bool,
) -> None:
    if not quota_events:
        return
    try:
        present = store.tables_present(conn, ("provider_quota",)).get("provider_quota")
    except Exception as exc:
        _rollback(conn)
        counters["errors"] += 1
        logger.warning("checking for the provider_quota table failed (%s)", type(exc).__name__)
        return
    if not present:
        logger.debug("no provider_quota table: rate-limit snapshots not recorded")
        return
    try:
        latest: Dict[str, Dict[str, Any]] = {
            row["bucket_id"]: row for row in store.get_latest_quota(conn, PROVIDER)
        }
    except Exception as exc:
        _rollback(conn)
        counters["errors"] += 1
        logger.warning("reading the newest quota rows failed (%s)", type(exc).__name__)
        return

    for event_ts, raw_buckets in sorted(quota_events, key=lambda item: item[0]):
        buckets = [store.strip_nul(bucket) for bucket in raw_buckets]
        due = [bucket for bucket in buckets if quota_due(bucket, latest.get(bucket["bucket_id"]), event_ts)]
        if not due:
            continue
        if dry_run:
            counters["quota_rows"] += len(due)
        else:
            try:
                counters["quota_rows"] += store.log_quota(conn, provider=PROVIDER, buckets=due, ts=event_ts)
            except Exception as exc:
                _rollback(conn)
                counters["errors"] += 1
                logger.warning("writing %d quota rows failed (%s)", len(due), type(exc).__name__)
                return
        for bucket in due:
            latest[bucket["bucket_id"]] = {
                "bucket_id": bucket["bucket_id"],
                "ts": event_ts,
                "remaining_fraction": bucket["remaining_fraction"],
            }


def new_counters() -> Dict[str, Any]:
    counters: Dict[str, Any] = {name: 0 for name in COUNTERS}
    counters["elapsed_s"] = 0.0
    return counters


def run_pass(
    conn: Any,
    roots: Any,
    *,
    full: bool = False,
    sessions: Optional[Iterable[str]] = None,
    dry_run: bool = False,
    quota: bool = True,
    should_stop: Optional[Callable[[], bool]] = None,
) -> Dict[str, Any]:
    """One collection pass over Codex home ``roots`` (one path or iterable of paths).

    Returns the counters dict (``COUNTERS`` + ``elapsed_s``).
    """
    started = time.monotonic()
    counters = new_counters()
    root_paths = _normalize_roots(roots)
    wanted = set(sessions) if sessions else None
    known = store.get_transcript_sessions(conn, PROVIDER)
    known_file_keys: Set[Tuple[int, int]] = {
        (row["file_size"], row["file_mtime_ns"])
        for row in known.values()
        if row.get("file_size") is not None and row.get("file_mtime_ns") is not None
    }
    written: Set[str] = set()
    quota_events: List[Tuple[float, List[Dict[str, Any]]]] = []
    stopped = False
    for path in rollout_files(root_paths):
        if should_stop is not None and should_stop():
            stopped = True
            break
        _ingest_file(
            conn, path, known, known_file_keys, counters, written, quota_events,
            wanted=wanted, full=full, dry_run=dry_run,
        )
    if not stopped and quota:
        _ingest_quota_events(conn, quota_events, counters, dry_run=dry_run)
    counters["sessions_written"] = len(written)
    counters["elapsed_s"] = round(time.monotonic() - started, 3)
    return counters


# ── CLI ──

MIN_WATCH_SECONDS = 5.0
# --watch -q: repeat an unchanged failing pass only every 10 minutes; any change prints at once.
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
            conn.close()
            raise
    return conn


def missing_tables(conn: Any) -> List[str]:
    """``TRANSCRIPT_TABLES`` that do not exist (current schema on PostgreSQL)."""
    return [table for table, present in store.tables_present(conn, store.TRANSCRIPT_TABLES).items() if not present]


def format_summary(counters: Dict[str, Any], dry_run: bool = False) -> str:
    """The one-line report of a pass: every counter, writes first."""
    return (
        "codex-ingest{dry}: files={files} read={files_read} changed={files_changed} "
        "steps +{steps_inserted} ~{steps_updated} sessions {sessions_written} quota +{quota_rows} "
        "bad={bad_lines} dup={dup_steps} missing={missing_in_file} partial={partial_tail} "
        "unknown_types={unknown_types} unknown_keys={unknown_keys} "
        "quota_errors={quota_errors} errors={errors} {elapsed_s:.2f}s"
    ).format(dry=" (dry run)" if dry_run else "", **counters)


def is_quiet(counters: Dict[str, Any]) -> bool:
    """Nothing written, nothing to warn about (an incomplete last line is normal for a running session)."""
    return not any(counters[name] for name in WRITE_COUNTERS + WARNING_COUNTERS)


def _one_pass(args: Any, should_stop: Optional[Callable[[], bool]] = None) -> Tuple[List[str], Dict[str, Any]]:
    """Open a connection, check the tables, run one pass, close. ``(missing tables, counters)``."""
    conn = _open_conn()
    try:
        missing = missing_tables(conn)
        if missing:
            return missing, new_counters()
        # Resolved after the connection: importing llm_relay.proxy.db loads the repo env files first.
        roots = _normalize_roots(args.roots) if args.roots else default_roots()
        counters = run_pass(
            conn, roots, full=args.full, sessions=args.sessions, dry_run=args.dry_run,
            quota=not args.no_quota, should_stop=should_stop,
        )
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
    print("codex-ingest: missing table(s) {}; nothing was written. {}".format(", ".join(missing), _MIGRATE_HINT),
          file=sys.stderr)


def _watch(args: Any) -> int:
    stop = threading.Event()
    last_report: Dict[str, Any] = {}

    def _request_stop(signum: int, frame: Any) -> None:
        stop.set()

    previous = {}
    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            previous[sig] = signal.signal(sig, _request_stop)
        except ValueError:
            pass
    try:
        while not stop.is_set():
            try:
                missing, counters = _one_pass(args, should_stop=stop.is_set)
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
        prog="python -m llm_relay.codex.ingest",
        description="Collect OpenAI Codex CLI rollout JSONL transcripts and rate-limit snapshots into the "
                    "provider_* tables (reads the Codex home, writes only the database).")
    parser.add_argument("--watch", type=float, metavar="SECONDS",
                        help="repeat every SECONDS (at least {:g}); SIGTERM / SIGINT finish the current file "
                             "and exit 0".format(MIN_WATCH_SECONDS))
    parser.add_argument("--root", dest="roots", action="append", metavar="PATH",
                        help="Codex home directory (repeatable; default: $LLM_RELAY_CODEX_HOME, "
                             "$CODEX_HOME, or {})".format(DEFAULT_HOME))
    parser.add_argument("--session", dest="sessions", action="append", metavar="ID",
                        help="only this session id (repeatable)")
    parser.add_argument("--full", action="store_true", help="read every rollout, even unchanged ones")
    parser.add_argument("--dry-run", action="store_true", help="only SELECT; count what would be written")
    parser.add_argument("--no-quota", action="store_true", help="skip writing provider_quota rows")
    parser.add_argument("--json", action="store_true", help="print the counters as one JSON line")
    parser.add_argument("-q", "--quiet", action="store_true",
                        help="print nothing for a pass that wrote nothing and has nothing to warn about; with "
                             "--watch, repeat a pass like the last printed one only every 10 minutes")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    """Exit 0 = done, 1 = the (last) pass had errors, 2 = usage, 3 = a transcript table is missing."""
    parser = _parser()
    args = parser.parse_args(argv)
    if args.watch is not None and not (math.isfinite(args.watch) and args.watch > 0
                                       and args.watch >= MIN_WATCH_SECONDS):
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
