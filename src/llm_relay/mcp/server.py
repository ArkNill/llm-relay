"""FastMCP server exposing CLI orchestration tools over stdio transport."""

from __future__ import annotations

import json
import logging
import os
import time

try:
    from mcp.server.fastmcp import FastMCP  # mcp 1.x
except ModuleNotFoundError:  # mcp 2.x renamed FastMCP to MCPServer; the API we use is unchanged
    from mcp.server.mcpserver import MCPServer as FastMCP

from llm_relay.i18n import t

logger = logging.getLogger("llm-relay-mcp")

mcp = FastMCP(
    "llm-relay",
    instructions=(
        "CLI orchestration tools for delegating tasks to Claude Code, "
        "OpenAI Codex, Gemini CLI, and Antigravity CLI (agy). Provides smart routing, "
        "usage tracking, and multi-CLI session diagnostics."
    ),
)


def _json(obj: object) -> str:
    return json.dumps(obj, ensure_ascii=False, default=str)


# Short names accepted by the tools below, mapped to registry cli_ids.
# "gemini" stays the legacy Gemini CLI; Antigravity CLI is "agy" / "antigravity".
_CLI_ALIASES = {
    "claude": "claude-code",
    "codex": "openai-codex",
    "gemini": "gemini-cli",
    "agy": "antigravity-cli",
    "antigravity": "antigravity-cli",
}


# ── Tool 1: cli_delegate ──


@mcp.tool()
def cli_delegate(
    cli: str,
    prompt: str,
    model: str = "",
    working_dir: str = "",
    max_budget_usd: float = 0,
    timeout: int = 120,
) -> str:
    """Delegate a task to a specific CLI tool (claude, codex, gemini, or agy).

    The CLI is invoked in headless mode via subprocess using its official binary.
    Requires the CLI to be installed and authenticated.

    Args:
        cli: Which CLI to use ("claude", "codex", "gemini", or "agy" / "antigravity")
        prompt: The task prompt to send to the CLI
        model: Optional model override (e.g. "sonnet", "gpt-5.4", "gemini-2.5-pro", "gemini-4-neon-medium")
        working_dir: Optional working directory for the CLI
        max_budget_usd: Optional budget limit in USD (claude only, 0 = no limit)
        timeout: Execution timeout in seconds (default 120)
    """
    from llm_relay.orch.discovery import discover_all
    from llm_relay.orch.executor import execute_cli, prompt_hash, prompt_preview

    # Map short names to cli_id
    cli_id = _CLI_ALIASES.get(cli, cli)

    all_clis = discover_all()
    target = None
    for s in all_clis:
        if s.cli_id == cli_id or s.binary_name == cli:
            target = s
            break

    if target is None or not target.is_usable():
        return _json({"success": False, "error": "CLI '{}' is not available or not authenticated".format(cli)})

    result = execute_cli(
        target,
        prompt,
        model=model or None,
        working_dir=working_dir or None,
        max_budget_usd=max_budget_usd if max_budget_usd > 0 else None,
        timeout=timeout,
    )

    # Log to DB
    try:
        from llm_relay.orch.db import get_orch_conn, log_delegation
        conn = get_orch_conn()
        log_delegation(
            conn,
            cli_id=result.cli_id,
            auth_method=result.auth_method.value,
            prompt_hash=prompt_hash(prompt),
            prompt_preview=prompt_preview(prompt),
            model=model or None,
            working_dir=working_dir or None,
            success=result.success,
            exit_code=result.exit_code,
            duration_ms=result.duration_ms,
            output_chars=len(result.output),
            error=result.error,
            strategy="direct",
        )
        conn.close()
    except Exception:
        logger.debug("Failed to log cli_delegate", exc_info=True)

    # Session history capture (opt-in)
    if os.getenv("LLM_RELAY_HISTORY", "0") == "1":
        try:
            from llm_relay.proxy.db import get_conn as get_proxy_conn
            from llm_relay.proxy.history import capture_delegation_turn
            hconn = get_proxy_conn()
            capture_delegation_turn(
                hconn,
                session_id="delegation-{}".format(int(time.time() * 1000)),
                cli_id=result.cli_id,
                prompt=prompt,
                output=result.output,
                model=model or None,
                duration_ms=result.duration_ms,
            )
        except Exception:
            logger.debug("Failed to capture delegation history", exc_info=True)

    payload = {
        "success": result.success,
        "cli_id": result.cli_id,
        "output": result.output,
        "error": result.error,
        "duration_ms": round(result.duration_ms, 1),
        "exit_code": result.exit_code,
    }
    # agy quota preflight verdict; getattr because an older DelegationResult has no quota field.
    quota = getattr(result, "quota", None)
    if quota is not None:
        payload["quota"] = quota
    return _json(payload)


# ── Tool 2: cli_status ──


@mcp.tool()
def cli_status() -> str:
    """Check which CLI tools are installed and authenticated.

    Returns the status of all registered CLI tools (Claude Code, Codex, Gemini, Antigravity)
    including installation path, authentication status, and preferred auth method.
    """
    from llm_relay.orch.discovery import discover_all

    statuses = discover_all()
    return _json([
        {
            "cli_id": s.cli_id,
            "binary_name": s.binary_name,
            "installed": s.installed,
            "authenticated": s.cli_authenticated,
            "api_key_available": s.api_key_available,
            "preferred_auth": s.preferred_auth.value,
            "version": s.version,
            "usable": s.is_usable(),
        }
        for s in statuses
    ])


# ── Tool 3: cli_probe ──


@mcp.tool()
def cli_probe(cli: str) -> str:
    """Deep probe of a specific CLI: version, auth status, default model, binary path.

    Args:
        cli: Which CLI to probe ("claude", "codex", "gemini", or "agy" / "antigravity")
    """
    from llm_relay.orch.discovery import discover_all

    cli_id = _CLI_ALIASES.get(cli, cli)

    for s in discover_all():
        if s.cli_id == cli_id or s.binary_name == cli:
            return _json({
                "cli_id": s.cli_id,
                "binary_name": s.binary_name,
                "binary_path": s.binary_path,
                "installed": s.installed,
                "authenticated": s.cli_authenticated,
                "api_key_name": s.api_key_name,
                "api_key_available": s.api_key_available,
                "preferred_auth": s.preferred_auth.value,
                "version": s.version,
                "usable": s.is_usable(),
            })

    return _json({"error": "CLI '{}' not found in registry".format(cli)})


# ── Tool 4: orch_delegate ──


@mcp.tool()
def orch_delegate(
    prompt: str,
    strategy: str = "auto",
    preferred_cli: str = "",
    model: str = "",
    working_dir: str = "",
    timeout: int = 120,
) -> str:
    """Smart delegation -- automatically picks the best available CLI based on strategy.

    Strategies:
    - auto: Smart selection (strongest model first)
    - fastest: Shortest response time (typically Antigravity, then Gemini)
    - cheapest: Prefer subscription CLIs (no extra cost)
    - strongest: Most capable model (typically Claude)
    - round_robin: Rotate through available CLIs

    Args:
        prompt: The task to delegate
        strategy: Routing strategy (default "auto")
        preferred_cli: Optional preferred CLI hint ("claude", "codex", "gemini", "agy")
        model: Optional model override (e.g. "sonnet", "gpt-5.4", "gemini-2.5-pro")
        working_dir: Optional working directory for the CLI
        timeout: Execution timeout in seconds (default 120)
    """
    from llm_relay.orch.models import DelegationRequest, DelegationStrategy
    from llm_relay.orch.router import route

    # Map strategy string to enum
    strategy_map = {
        "auto": DelegationStrategy.AUTO,
        "fastest": DelegationStrategy.FASTEST,
        "cheapest": DelegationStrategy.CHEAPEST,
        "strongest": DelegationStrategy.STRONGEST,
        "round_robin": DelegationStrategy.ROUND_ROBIN,
    }
    strat = strategy_map.get(strategy, DelegationStrategy.AUTO)

    # Map short name to cli_id
    pref = _CLI_ALIASES.get(preferred_cli, preferred_cli) if preferred_cli else None
    effective_timeout = timeout if isinstance(timeout, int) and not isinstance(timeout, bool) and timeout > 0 else 120

    request = DelegationRequest(
        prompt=prompt,
        preferred_cli=pref,
        strategy=strat,
        model=model or None,
        working_dir=working_dir or None,
        timeout=effective_timeout,
    )

    result = route(request)

    payload = {
        "success": result.success,
        "cli_id": result.cli_id,
        "auth_method": result.auth_method.value,
        "output": result.output,
        "error": result.error,
        "duration_ms": round(result.duration_ms, 1),
        "exit_code": result.exit_code,
        "strategy": strategy,
    }
    # agy quota preflight verdict; getattr because an older DelegationResult has no quota field.
    quota = getattr(result, "quota", None)
    if quota is not None:
        payload["quota"] = quota
    return _json(payload)


# ── Tool 5: orch_history ──


@mcp.tool()
def orch_history(limit: int = 20) -> str:
    """Recent delegation history with success/failure, duration, tokens used.

    Args:
        limit: Number of recent delegations to return (default 20)
    """
    from llm_relay.orch.db import get_delegation_history, get_orch_conn

    try:
        conn = get_orch_conn()
        history = get_delegation_history(conn, limit=limit)
        conn.close()
        return _json({"count": len(history), "delegations": history})
    except Exception as e:
        return _json({"error": str(e), "delegations": []})


# ── Tool 6: relay_stats ──


@mcp.tool()
def relay_stats(window_hours: float = 8) -> str:
    """Token usage, cost, and error rate statistics for recent delegations.

    Args:
        window_hours: How many hours to look back (default 8)
    """
    from llm_relay.orch.db import get_delegation_stats, get_orch_conn

    try:
        conn = get_orch_conn()
        stats = get_delegation_stats(conn, window_hours=window_hours)
        conn.close()
        return _json(stats)
    except Exception as e:
        return _json({"error": str(e)})


# ── Tool 7: session_turns ──


@mcp.tool()
def session_turns(session_id: str = "") -> str:
    """Get turn count for a specific session or all active sessions.

    Args:
        session_id: Session ID to query. If empty, returns all active sessions (last 8h)
    """
    from llm_relay.proxy.db import get_conn, get_session_summary, get_turn_count

    try:
        conn = get_conn()
        if session_id:
            data = get_turn_count(conn, session_id)
            turns = data["turns"]
            # Zone classification
            if turns >= 300:
                zone, zone_label = "red", t("zone.danger")
            elif turns >= 250:
                zone, zone_label = "orange", t("zone.warning")
            elif turns >= 200:
                zone, zone_label = "yellow", t("zone.caution")
            else:
                zone, zone_label = "green", t("zone.safe")
            duration_h = 0.0
            if data["first_ts"] and data["last_ts"]:
                duration_h = (data["last_ts"] - data["first_ts"]) / 3600
            return _json({
                "session_id": session_id,
                "turns": turns,
                "zone": zone,
                "zone_label": zone_label,
                "duration_h": round(duration_h, 2),
                "avg_turns_per_hour": round(turns / max(duration_h, 0.01), 1),
            })
        else:
            summaries = get_session_summary(conn, window_hours=8)
            return _json({
                "count": len(summaries),
                "sessions": [
                    {"session_id": s["session_id"], "turns": s["turns"]}
                    for s in summaries
                ],
            })
    except Exception as e:
        return _json({"error": str(e)})


# ── Tool 8: session_history ──


@mcp.tool()
def session_history(
    session_id: str,
    turn_start: int = 0,
    turn_end: int = -1,
    include_thinking: bool = False,
    all_turns: bool = False,
) -> str:
    """Retrieve conversation history for a session.

    Returns the conversation replay with messages, tool calls,
    and model responses. Supports turn range filtering.
    Requires LLM_RELAY_HISTORY=1 to be enabled for recording.
    Without a range only the newest LLM_RELAY_HISTORY_DEFAULT_TURNS turns
    (default 200) are returned, with truncated / total_turns_available.

    Args:
        session_id: Session ID to query
        turn_start: Start turn number (0-indexed, default: first)
        turn_end: End turn number (-1 = last, default: all)
        include_thinking: Include extended thinking blocks (default: false)
        all_turns: Return every turn even without a range (default: false)
    """
    from llm_relay.proxy.db import (
        get_conn,
        get_session_compactions,
        get_session_history,
        history_cap_fields,
        history_default_turns,
    )

    try:
        # Same default cap as GET /api/v1/history/{session_id} (2026-10-23, R9-10c).
        limit = None
        if turn_start == 0 and turn_end == -1 and not all_turns:
            cap = history_default_turns()
            limit = cap if cap > 0 else None
        conn = get_conn()
        turns = get_session_history(
            conn, session_id,
            turn_start=turn_start,
            turn_end=turn_end,
            include_thinking=include_thinking,
            limit=limit,
        )
        compactions = get_session_compactions(conn, session_id)
        return _json({
            "session_id": session_id,
            "total_turns": len(turns),
            **history_cap_fields(conn, session_id, len(turns), limit),
            "compaction_count": len(compactions),
            "turns": turns,
            "compactions": compactions,
        })
    except Exception as e:
        return _json({"error": str(e)})
