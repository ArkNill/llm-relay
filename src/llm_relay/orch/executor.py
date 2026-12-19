"""Subprocess execution wrapper for CLI tools -- stdlib only."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import subprocess
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

from llm_relay.orch import agy_quota
from llm_relay.orch.models import CLIStatus, DelegationResult

logger = logging.getLogger(__name__)

_DEFAULT_TIMEOUT = int(os.environ.get("LLM_RELAY_ORCH_EXEC_TIMEOUT", "120"))

# Codex GitHub App token injection — when llm-relay's cli_delegate spawns
# Codex (cli.cli_id == "openai-codex"), we generate a fresh GitHub App
# installation token via a user-provided script and inject it as GH_TOKEN
# in the subprocess env. This lets Codex use a dedicated bot identity for
# `gh` operations (PR comments, label changes, branch pushes) instead of
# falling back to the operator's personal token.
#
# Tokens are GitHub-installation tokens that expire after 60 minutes; we
# cache for 50 minutes to leave a comfortable margin.
#
# Disable by unsetting LLM_RELAY_CODEX_GH_TOKEN_SCRIPT (or pointing it at a
# non-existent path). Disabled by default — feature only activates when the
# script exists and is executable.
_CODEX_GH_TOKEN_SCRIPT = os.environ.get(
    "LLM_RELAY_CODEX_GH_TOKEN_SCRIPT",
    os.path.expanduser("~/.llm-relay/github-apps/generate-token.sh"),
)
_CODEX_GH_TOKEN_AGENT = os.environ.get("LLM_RELAY_CODEX_GH_AGENT", "codex-reviewer")
_CODEX_GH_TOKEN_TTL_S = 3000  # 50 min cache; tokens themselves expire at 60
_codex_gh_token_cache: Optional[tuple] = None  # (token, expiry_monotonic)

# Antigravity CLI (agy) headless settings.
# --print-timeout is set this many seconds below the subprocess timeout so agy
# can emit its own JSON envelope (with a real error) before we kill it.
_AGY_PRINT_TIMEOUT_MARGIN_S = 10
# Model used when a delegation does not name one (override: LLM_RELAY_AGY_DEFAULT_MODEL).
_AGY_DEFAULT_MODEL = "gemini-4-carbon-high"
# Default permission rules passed via --settings. Without explicit rules, a tool
# call that needs approval is auto-denied in headless mode and the whole answer
# is lost (rc=0, status SUCCESS, empty response). With explicit deny rules the
# denied tool returns an error to the model and the answer still comes back.
_AGY_READ_ONLY_SETTINGS = {
    "permissions": {
        "allow": ["read_file(*)", "read_url(*)"],
        "deny": ["command(*)", "write_file(*)", "execute_url(*)", "mcp(*)"],
    },
}


def _get_codex_gh_token() -> Optional[str]:
    """Generate (or return cached) GitHub App installation token for Codex.

    Returns None silently if the script doesn't exist, isn't executable, or
    fails — callers must tolerate that and continue without the env injection.
    """
    global _codex_gh_token_cache
    if _codex_gh_token_cache:
        token, expiry = _codex_gh_token_cache
        if time.monotonic() < expiry:
            return token

    script = _CODEX_GH_TOKEN_SCRIPT
    if not script or not os.path.isfile(script) or not os.access(script, os.X_OK):
        return None

    try:
        proc = subprocess.run(
            [script, _CODEX_GH_TOKEN_AGENT],
            capture_output=True,
            text=True,
            timeout=15,
            stdin=subprocess.DEVNULL,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            token = proc.stdout.strip()
            _codex_gh_token_cache = (token, time.monotonic() + _CODEX_GH_TOKEN_TTL_S)
            logger.debug("Codex GH token generated (cached %ds)", _CODEX_GH_TOKEN_TTL_S)
            return token
        logger.debug("Codex GH token script returned %d: %s", proc.returncode, proc.stderr.strip()[:200])
    except Exception:
        logger.debug("Codex GH token generation failed", exc_info=True)
    return None


def _reset_codex_gh_token_cache_for_test() -> None:
    """Test helper — clear the in-memory cache."""
    global _codex_gh_token_cache
    _codex_gh_token_cache = None


def execute_cli(
    cli: CLIStatus,
    prompt: str,
    *,
    model: Optional[str] = None,
    working_dir: Optional[str] = None,
    max_budget_usd: Optional[float] = None,
    timeout: int = _DEFAULT_TIMEOUT,
    quota_check: bool = True,
    quota_block_pct: Optional[float] = None,
) -> DelegationResult:
    """Execute a headless CLI command and return parsed result.

    Builds the command based on cli.cli_id:
      claude:  claude -p "{prompt}" --output-format=json [--model X]
      codex:   codex exec --json --skip-git-repo-check
               (-p PROFILE | -s SANDBOX | --dangerously-bypass-approvals-and-sandbox)
               [-m X] [-C DIR] [-o FILE] "{prompt}"
      gemini:  gemini -p "{prompt}" --output-format=json -y [--model X]
      agy:     agy -p "{prompt}" --output-format json [--print-timeout Ns]
               (--settings {read-only rules} | --dangerously-skip-permissions) [--model X]

    For antigravity-cli the JSON envelope decides success: agy can exit 0 with
    status SUCCESS and an empty response (tool approval auto-denied), so the
    return code alone is not trusted.

    For antigravity-cli a quota preflight (orch.agy_quota) runs first unless
    quota_check is False or LLM_RELAY_AGY_QUOTA_CHECK=0. When a bucket the model
    draws from is below the floor (quota_block_pct, else
    LLM_RELAY_AGY_QUOTA_BLOCK_PCT, default 10) agy is not started and the result
    fails with an error starting "quota preflight:" and exit_code -1. A failed
    quota query never blocks. The verdict (and, after a call that ran at least
    LLM_RELAY_AGY_QUOTA_AFTER_MIN_S, the quota spent) is attached as
    result.quota; read it with getattr(result, "quota", None).
    """
    if not cli.binary_path:
        return DelegationResult(
            cli_id=cli.cli_id,
            auth_method=cli.preferred_auth,
            success=False,
            output="",
            error="CLI binary not found",
            exit_code=-1,
        )

    builders = {
        "claude-code": _build_claude_cmd,
        "openai-codex": _build_codex_cmd,
        "gemini-cli": _build_gemini_cmd,
        "antigravity-cli": _build_antigravity_cmd,
    }

    builder = builders.get(cli.cli_id)
    if builder is None:
        return DelegationResult(
            cli_id=cli.cli_id,
            auth_method=cli.preferred_auth,
            success=False,
            output="",
            error="Unknown CLI: {}".format(cli.cli_id),
            exit_code=-1,
        )

    codex_output_file: Optional[str] = None
    if cli.cli_id == "openai-codex":
        fd, codex_output_file = tempfile.mkstemp(prefix="llm-relay-codex-", suffix=".txt")
        os.close(fd)

    try:
        builder_kwargs: Dict[str, Any] = {
            "model": model,
            "working_dir": working_dir,
            "max_budget_usd": max_budget_usd,
            "timeout": timeout,
        }
        if codex_output_file is not None:
            builder_kwargs["output_file"] = codex_output_file
        cmd = builder(cli, prompt, **builder_kwargs)

        # agy quota preflight. quota stays None for every other CLI and when the check is off.
        quota: Optional[Dict[str, Any]] = None
        quota_model: Optional[str] = None
        quota_cwd: Optional[str] = None
        if cli.cli_id == "antigravity-cli" and quota_check and agy_quota.check_enabled():
            quota_model = _agy_effective_model(model)
            # The query only needs a directory to start in; a missing one must not fail it.
            quota_cwd = working_dir if working_dir and os.path.isdir(working_dir) else None
            quota, preflight_ms = _agy_quota_preflight(cli, quota_model, quota_cwd, quota_block_pct)
            if quota.get("verdict") == "blocked":
                blocked = DelegationResult(
                    cli_id=cli.cli_id,
                    auth_method=cli.preferred_auth,
                    success=False,
                    output="",
                    error=agy_quota.block_message(quota),
                    duration_ms=preflight_ms,
                    exit_code=-1,
                )
                # Attached, not passed to the constructor: a long-lived MCP process may still
                # hold an older DelegationResult without the quota field.
                blocked.quota = quota
                return blocked

        logger.info("Executing %s: %s", cli.cli_id, " ".join(cmd[:4]) + " ...")

        # Inject Codex bot-account GitHub App token when invoking Codex. None
        # = inherit current env (the default subprocess behavior); falling back
        # to operator's gh credentials. See _get_codex_gh_token above for the
        # opt-in / disable contract.
        env = None
        if cli.cli_id == "openai-codex":
            gh_token = _get_codex_gh_token()
            if gh_token:
                env = {**os.environ, "GH_TOKEN": gh_token}

        start = time.monotonic()
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd=working_dir,
                stdin=subprocess.DEVNULL,
                env=env,
            )
            duration_ms = (time.monotonic() - start) * 1000

            stdout = proc.stdout or ""
            stderr = proc.stderr or ""
            success = proc.returncode == 0

            # Parse output based on CLI type
            failure_reason: Optional[str] = None
            codex_usage: Optional[Dict[str, int]] = None
            if cli.cli_id == "antigravity-cli":
                output, failure_reason = _parse_antigravity_output(stdout)
            elif cli.cli_id == "openai-codex":
                output, failure_reason, codex_usage = _parse_codex_output(
                    stdout, stderr, proc.returncode, output_file=codex_output_file,
                )
            else:
                output = _extract_output(cli.cli_id, stdout, stderr)
            error = stderr.strip() if not success and stderr.strip() else None
            if failure_reason is not None:
                # The structured output/envelope overrides the return code (rc=0 can still mean no answer).
                success = False
                error = failure_reason

            result = DelegationResult(
                cli_id=cli.cli_id,
                auth_method=cli.preferred_auth,
                success=success,
                output=output,
                error=error,
                duration_ms=duration_ms,
                exit_code=proc.returncode,
            )
            if codex_usage is not None:
                # Attached after construction (same pattern as quota) for backward compatibility.
                result.usage = codex_usage
            logger.info(
                "Completed %s: success=%s, duration=%.0fms, output=%d chars",
                cli.cli_id, success, duration_ms, len(output),
            )

        except subprocess.TimeoutExpired:
            duration_ms = (time.monotonic() - start) * 1000
            logger.warning("Timeout after %.0fms for %s", duration_ms, cli.cli_id)
            result = DelegationResult(
                cli_id=cli.cli_id,
                auth_method=cli.preferred_auth,
                success=False,
                output="",
                error="Execution timed out after {}s".format(timeout),
                duration_ms=duration_ms,
                exit_code=-1,
            )
        except OSError as e:
            duration_ms = (time.monotonic() - start) * 1000
            logger.error("OS error executing %s: %s", cli.cli_id, e)
            result = DelegationResult(
                cli_id=cli.cli_id,
                auth_method=cli.preferred_auth,
                success=False,
                output="",
                error=str(e),
                duration_ms=duration_ms,
                exit_code=-1,
            )
    finally:
        if codex_output_file:
            try:
                os.unlink(codex_output_file)
            except OSError:
                pass

    if quota is not None:
        # Outside the try: the follow-up query must not be mistaken for a failure of the call itself.
        _agy_quota_after(quota, cli, quota_model, quota_cwd, result.duration_ms)
        result.quota = quota
    return result


def _agy_quota_preflight(
    cli: CLIStatus,
    model: Optional[str],
    cwd: Optional[str],
    block_pct: Optional[float],
) -> Tuple[Dict[str, Any], float]:
    """Query agy's quota and judge it for ``model``; returns (quota, elapsed ms). Never raises.

    A failed query gives verdict ``unknown`` so the delegation still runs (fail-open):
    agy updates itself often and the /usage shape may change.
    """
    start = time.monotonic()
    buckets, reason = agy_quota.fetch_usage(cli.binary_path, cwd=cwd)
    if buckets is None:
        quota: Dict[str, Any] = {"verdict": "unknown", "note": reason}
    else:
        env_block_pct, warn_pct = agy_quota.thresholds_from_env()
        quota = agy_quota.evaluate(
            buckets,
            model,
            block_pct=block_pct if block_pct is not None else env_block_pct,
            warn_pct=warn_pct,
        )
    elapsed_ms = (time.monotonic() - start) * 1000
    logger.info(
        "agy quota preflight: verdict=%s, lowest=%s, took=%.0fms",
        quota["verdict"], _lowest_bucket(quota), elapsed_ms,
    )
    return quota, elapsed_ms


def _lowest_bucket(quota: Dict[str, Any]) -> str:
    """``id remaining%`` of the tightest bucket in quota["before"], or ``-`` (log text only)."""
    known = [
        (info["remaining_pct"], bucket_id)
        for bucket_id, info in (quota.get("before") or {}).items()
        if isinstance(info, dict) and info.get("remaining_pct") is not None
    ]
    if not known:
        return "-"
    pct, bucket_id = min(known)
    return "{} {:.1f}%".format(bucket_id, pct)


def _agy_quota_after(
    quota: Dict[str, Any],
    cli: CLIStatus,
    model: Optional[str],
    cwd: Optional[str],
    run_ms: float,
) -> None:
    """Re-query after a long enough call and record what it spent (in place). Never raises.

    Runs whatever the call's outcome: a call that failed because the quota ran out
    should show that. Skipped when the preflight had no usable reading.

    agy shows one quota pool per /usage call and the pool can differ between two calls
    (see orch.agy_quota). A bucket whose reset time changed while its window was open
    is therefore another pool or a new window: it is left out of ``used_pct`` and named
    in ``after_note``. A window that opened during the call is still counted.
    """
    if quota.get("verdict") not in ("ok", "warn"):
        return
    if run_ms / 1000.0 < agy_quota.after_min_seconds():
        return
    buckets, reason = agy_quota.fetch_usage(cli.binary_path, cwd=cwd)
    if buckets is None:
        quota["after_note"] = reason
        return
    after = agy_quota.summarize(agy_quota.relevant_buckets(buckets, quota.get("group") or "", model))
    before = quota.get("before") or {}
    quota["after"] = after
    moved = sorted(
        bucket_id
        for bucket_id, info in after.items()
        if bucket_id in before
        and before[bucket_id].get("resets_in_min") is not None
        and before[bucket_id].get("reset_time") != info.get("reset_time")
    )
    quota["used_pct"] = {
        bucket_id: round(before[bucket_id]["remaining_pct"] - info["remaining_pct"], 1)
        for bucket_id, info in after.items()
        if bucket_id in before
        and bucket_id not in moved
        and before[bucket_id].get("remaining_pct") is not None
        and info.get("remaining_pct") is not None
    }
    if moved:
        quota["after_note"] = (
            "used_pct left out for {}: the reset time changed between the two readings "
            "(another quota pool or a new window)".format(", ".join(moved))
        )


def _build_claude_cmd(
    cli: CLIStatus,
    prompt: str,
    *,
    model: Optional[str] = None,
    working_dir: Optional[str] = None,
    max_budget_usd: Optional[float] = None,
    timeout: Optional[int] = None,
) -> List[str]:
    """Build Claude Code headless command."""
    cmd = [cli.binary_path, "-p", prompt, "--output-format", "json"]
    if model:
        cmd.extend(["--model", model])
    if max_budget_usd is not None and max_budget_usd > 0:
        cmd.extend(["--max-budget-usd", str(max_budget_usd)])
    return cmd


def _build_codex_cmd(
    cli: CLIStatus,
    prompt: str,
    *,
    model: Optional[str] = None,
    working_dir: Optional[str] = None,
    max_budget_usd: Optional[float] = None,
    timeout: Optional[int] = None,
    output_file: Optional[str] = None,
) -> List[str]:
    """Build Codex CLI headless command.

    Permission/sandbox selection is read from env on every invocation so operators
    can update settings without restarting a long-lived orchestrator process:
      - If LLM_RELAY_CODEX_PROFILE is non-empty: pass ``-p <profile>`` and omit
        ``-s`` (passing ``-s`` overrides permission profiles in Codex).
      - Otherwise honor LLM_RELAY_CODEX_SANDBOX:
        - "none": ``--dangerously-bypass-approvals-and-sandbox``
        - any other non-empty value: ``-s <value>`` (default: "read-only")
    """
    cmd = [cli.binary_path, "exec", "--json", "--skip-git-repo-check"]
    profile = os.environ.get("LLM_RELAY_CODEX_PROFILE", "").strip()
    if profile:
        cmd.extend(["-p", profile])
    else:
        sandbox = os.environ.get("LLM_RELAY_CODEX_SANDBOX", "").strip() or "read-only"
        if sandbox == "none":
            cmd.append("--dangerously-bypass-approvals-and-sandbox")
        else:
            cmd.extend(["-s", sandbox])
    if model:
        cmd.extend(["-m", model])
    if working_dir:
        cmd.extend(["-C", working_dir])
    if output_file:
        cmd.extend(["-o", output_file])
    cmd.append(prompt)
    return cmd


def _build_gemini_cmd(
    cli: CLIStatus,
    prompt: str,
    *,
    model: Optional[str] = None,
    working_dir: Optional[str] = None,
    max_budget_usd: Optional[float] = None,
    timeout: Optional[int] = None,
) -> List[str]:
    """Build Gemini CLI headless command."""
    cmd = [cli.binary_path, "-p", prompt, "--output-format", "json", "-y"]
    if model:
        cmd.extend(["-m", model])
    return cmd


def _agy_effective_model(model: Optional[str]) -> Optional[str]:
    """Model an agy delegation runs with; shared by the command builder and the quota preflight.

    No model given: pin one instead of inheriting whatever the interactive agy session last
    selected (its /model choice is saved to settings.json and would silently change
    delegated calls). An empty LLM_RELAY_AGY_DEFAULT_MODEL leaves the choice to agy.
    """
    return model or os.environ.get("LLM_RELAY_AGY_DEFAULT_MODEL", _AGY_DEFAULT_MODEL)


def _build_antigravity_cmd(
    cli: CLIStatus,
    prompt: str,
    *,
    model: Optional[str] = None,
    working_dir: Optional[str] = None,
    max_budget_usd: Optional[float] = None,
    timeout: Optional[int] = None,
) -> List[str]:
    """Build Antigravity CLI (agy) headless command.

    When a positive timeout is given, --print-timeout is set to
    timeout - _AGY_PRINT_TIMEOUT_MARGIN_S (at least 1s) so agy returns its own
    error envelope before the subprocess is killed. agy start-up time is not
    counted by --print-timeout, which the margin also absorbs.

    Permission mode is controlled by LLM_RELAY_AGY_PERMISSIONS env var, read on
    every invocation so operators can change the setting without restarting
    the orchestrator process:
      - "read-only" (default, and any value other than "full"): pass
        _AGY_READ_ONLY_SETTINGS via --settings -- file/URL reads allowed,
        shell commands, file writes, URL execution and MCP tools denied
      - "full": --dangerously-skip-permissions (every tool call auto-approved)

    Without an explicit model the call uses LLM_RELAY_AGY_DEFAULT_MODEL (default
    "gemini-4-carbon-high"), read on every invocation; set it to an empty string to
    let agy use its own configured default.

    Read-only rules are the default because headless agy without explicit rules
    auto-denies any tool call that needs approval and then returns an empty
    response with status SUCCESS and exit code 0, losing the whole answer. With
    explicit deny rules the denied tool only returns an error to the model and
    the answer still comes back.
    """
    cmd = [cli.binary_path, "-p", prompt, "--output-format", "json"]
    if isinstance(timeout, int) and not isinstance(timeout, bool) and timeout > 0:
        print_timeout = max(timeout - _AGY_PRINT_TIMEOUT_MARGIN_S, 1)
        cmd.extend(["--print-timeout", "{}s".format(print_timeout)])
    permissions = os.environ.get("LLM_RELAY_AGY_PERMISSIONS", "read-only")
    if permissions == "full":
        cmd.append("--dangerously-skip-permissions")
    else:
        cmd.extend(["--settings", json.dumps(_AGY_READ_ONLY_SETTINGS, separators=(",", ":"))])
    model = _agy_effective_model(model)
    if model:
        cmd.extend(["--model", model])
    return cmd


def _extract_output(cli_id: str, stdout: str, stderr: str) -> str:
    """Extract meaningful output from CLI response."""
    if cli_id == "openai-codex":
        output, _, _ = _parse_codex_jsonl(stdout)
        return output
    # For claude and gemini, try to parse JSON and extract the result text
    return _parse_json_output(stdout)


def _parse_json_output(stdout: str) -> str:
    """Parse JSON output and extract the result text."""
    if not stdout.strip():
        return ""
    try:
        data = json.loads(stdout)
        # Claude Code JSON output has a "result" field
        if isinstance(data, dict):
            if "result" in data:
                return str(data["result"])
            if "content" in data:
                return str(data["content"])
            if "text" in data:
                return str(data["text"])
        return stdout.strip()
    except (json.JSONDecodeError, ValueError):
        return stdout.strip()


def _parse_antigravity_output(stdout: str) -> Tuple[str, Optional[str]]:
    """Parse the agy JSON envelope into (output, failure_reason).

    failure_reason is None when the envelope is acceptable. A non-None reason
    marks the delegation as failed even when agy exited 0: a tool approval that
    is auto-denied in headless mode yields status SUCCESS with an empty
    response and a denied_actions list.
    """
    if not stdout.strip():
        return "", "empty output"
    try:
        data = json.loads(stdout)
    except (json.JSONDecodeError, ValueError):
        return stdout.strip(), None
    if not isinstance(data, dict):
        return stdout.strip(), None

    response = data.get("response")
    response = "" if response is None else str(response)

    status = data.get("status")
    if status is not None and status != "SUCCESS":
        return response, str(data.get("error") or "status {}".format(status))

    if not response.strip():
        denied = data.get("denied_actions")
        if isinstance(denied, list) and denied:
            names = []
            for entry in denied:
                if isinstance(entry, dict):
                    name = entry.get("display_name") or entry.get("action")
                    if name:
                        names.append(str(name))
            reason = "tool permission auto-denied in headless mode ({}); no output produced".format(
                ", ".join(names),
            )
            return "", reason
        return "", "empty response"

    # A non-empty response is a success even if some tool calls were denied.
    return response, None


_CODEX_USAGE_REQUIRED_KEYS = (
    "input_tokens",
    "cached_input_tokens",
    "output_tokens",
)
_CODEX_USAGE_OPTIONAL_KEYS = (
    "cache_write_input_tokens",
    "reasoning_output_tokens",
)

_CODEX_AUTH_MARKERS = (
    "not logged in",
    "login required",
    "unauthenticated",
    "unauthorized",
    "authentication failed",
    "authentication error",
    "invalid api key",
    "invalid_api_key",
    "incorrect api key",
    "token expired",
    "failed to refresh token",
    "invalid_grant",
    "http 401",
    "status 401",
)

_CODEX_RATE_LIMIT_MARKERS = (
    "usage limit",
    "rate limit",
    "rate_limit",
    "ratelimit",
    "too many requests",
    "quota exceeded",
    "insufficient_quota",
    "http 429",
    "status 429",
)


def _extract_codex_event_error(event: Dict[str, Any]) -> Optional[str]:
    """Extract an error message from a Codex ``turn.failed`` or top-level ``error`` event."""
    err = event.get("error")
    if isinstance(err, dict):
        msg = err.get("message")
        if isinstance(msg, str) and msg.strip():
            return msg.strip()
    elif isinstance(err, str) and err.strip():
        return err.strip()
    msg = event.get("message")
    if isinstance(msg, str) and msg.strip():
        return msg.strip()
    return None


def _parse_codex_usage(raw: Dict[str, Any]) -> Optional[Dict[str, int]]:
    """Parse token usage counters from a Codex ``turn.completed`` event."""
    has_any = False
    parsed: Dict[str, int] = {}
    for key in _CODEX_USAGE_REQUIRED_KEYS:
        val = raw.get(key)
        if isinstance(val, int) and not isinstance(val, bool):
            parsed[key] = val
            has_any = True
        else:
            parsed[key] = 0
    for key in _CODEX_USAGE_OPTIONAL_KEYS:
        val = raw.get(key)
        if isinstance(val, int) and not isinstance(val, bool):
            parsed[key] = val
            has_any = True
    return parsed if has_any else None


def _classify_codex_failure(text: str) -> Optional[str]:
    """Classify a Codex failure string into ``auth``, ``rate_limit``, or ``None``."""
    if not text:
        return None
    lower = text.lower()
    if any(marker in lower for marker in _CODEX_AUTH_MARKERS):
        return "auth"
    if any(marker in lower for marker in _CODEX_RATE_LIMIT_MARKERS):
        return "rate_limit"
    return None


def _format_codex_error(returncode: int, stderr: str, event_error: Optional[str]) -> str:
    """Build a classified failure reason for a failed Codex execution."""
    stderr_clean = stderr.strip()
    if event_error:
        category = _classify_codex_failure(event_error)
        if category:
            return "{}: {}".format(category, event_error)
    if stderr_clean:
        category = _classify_codex_failure(stderr_clean)
        if category:
            return "{}: {}".format(category, stderr_clean)
    if event_error:
        return event_error
    if returncode != 0:
        if stderr_clean:
            return stderr_clean
        return "codex exited with code {}".format(returncode)
    return "empty output"


def _read_codex_output_file(output_file: Optional[str]) -> str:
    """Read the last message written via ``codex exec -o``; empty string on absence/error."""
    if not output_file:
        return ""
    try:
        with open(output_file, encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError:
        return ""


def _parse_codex_jsonl(stdout: str) -> Tuple[str, Optional[str], Optional[Dict[str, int]]]:
    """Parse Codex ``exec --json`` JSONL events into ``(last_message, event_error, usage)``.

    Extracts ``item.text`` from the last ``item.completed`` event where
    ``item.type == "agent_message"``, detects top-level ``turn.failed`` and ``error``
    events, and aggregates token counts from ``turn.completed.usage``. Never returns
    raw stdout JSONL as the answer.
    """
    if not stdout.strip():
        return "", None, None

    last_message = ""
    has_turn_failed = False
    has_top_error = False
    turn_failed_msg: Optional[str] = None
    top_error_msg: Optional[str] = None
    usage: Optional[Dict[str, int]] = None

    for raw_line in stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            event = json.loads(line)
        except (json.JSONDecodeError, ValueError):
            continue
        if not isinstance(event, dict):
            continue

        event_type = event.get("type")
        if event_type == "item.completed":
            item = event.get("item")
            if isinstance(item, dict) and item.get("type") == "agent_message":
                text = item.get("text")
                if isinstance(text, str) and text.strip():
                    last_message = text
        elif event_type == "turn.completed":
            raw_usage = event.get("usage")
            if isinstance(raw_usage, dict):
                parsed = _parse_codex_usage(raw_usage)
                if parsed is not None:
                    if usage is None:
                        usage = parsed
                    else:
                        for key, val in parsed.items():
                            usage[key] = usage.get(key, 0) + val
        elif event_type == "turn.failed":
            has_turn_failed = True
            msg = _extract_codex_event_error(event)
            if msg:
                turn_failed_msg = msg
        elif event_type == "error":
            has_top_error = True
            msg = _extract_codex_event_error(event)
            if msg:
                top_error_msg = msg

    event_error: Optional[str] = None
    if has_turn_failed or has_top_error:
        event_error = turn_failed_msg or top_error_msg or ("turn failed" if has_turn_failed else "codex error")

    return last_message, event_error, usage


def _parse_codex_output(
    stdout: str,
    stderr: str,
    returncode: int,
    *,
    output_file: Optional[str] = None,
) -> Tuple[str, Optional[str], Optional[Dict[str, int]]]:
    """Assemble Codex execution output into ``(output, failure_reason, usage)``.

    Prefers non-empty ``-o`` file content over the last ``agent_message`` from JSONL.
    Success requires ``returncode == 0``, a non-empty answer, and no ``turn.failed``
    or top-level ``error`` event.
    """
    file_text = _read_codex_output_file(output_file)
    jsonl_text, event_error, usage = _parse_codex_jsonl(stdout)
    output = file_text if file_text.strip() else jsonl_text

    if returncode == 0 and event_error is None and output.strip():
        return output, None, usage

    failure_reason = _format_codex_error(returncode, stderr, event_error)
    return output if output.strip() else "", failure_reason, usage


def prompt_hash(prompt: str) -> str:
    """SHA-256 hash of a prompt for dedup/tracking (no full prompt stored)."""
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16]


def prompt_preview(prompt: str, max_len: int = 200) -> str:
    """Truncated preview of a prompt for logging."""
    if len(prompt) <= max_len:
        return prompt
    return prompt[:max_len] + "..."
