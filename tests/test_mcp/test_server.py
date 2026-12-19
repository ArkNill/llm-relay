"""Tests for mcp/server.py — MCP tool functions (unit tests, no actual CLI calls)."""

import json
import sys
from unittest.mock import MagicMock, patch

import pytest

if sys.version_info < (3, 10):
    pytest.skip("mcp requires Python 3.10+", allow_module_level=True)

from llm_relay.orch.models import AuthMethod, CLIStatus, DelegationResult


def _make_statuses():
    return [
        CLIStatus(
            "claude-code", "claude", "/usr/bin/claude", True, True,
            "ANTHROPIC_API_KEY", False, AuthMethod.CLI_OAUTH, "2.1.91",
        ),
        CLIStatus(
            "openai-codex", "codex", "/usr/bin/codex", True, True,
            "OPENAI_API_KEY", False, AuthMethod.CLI_OAUTH, "0.118.0",
        ),
        CLIStatus(
            "gemini-cli", "gemini", "/usr/bin/gemini", True, True,
            "GEMINI_API_KEY", False, AuthMethod.CLI_OAUTH, "0.36.0",
        ),
    ]


def _make_statuses_with_agy():
    return _make_statuses() + [
        CLIStatus(
            "antigravity-cli", "agy", "/usr/bin/agy", True, True,
            None, False, AuthMethod.CLI_OAUTH, "1.5.13",
        ),
    ]


class TestCliStatus:
    @patch("llm_relay.orch.discovery.discover_all", return_value=_make_statuses())
    def test_returns_all_clis(self, mock_discover):
        from llm_relay.mcp.server import cli_status
        result = json.loads(cli_status())
        assert len(result) == 3
        assert result[0]["cli_id"] == "claude-code"
        assert result[0]["usable"] is True
        assert result[0]["version"] == "2.1.91"

    @patch("llm_relay.orch.discovery.discover_all", return_value=[])
    def test_empty_when_no_clis(self, mock_discover):
        from llm_relay.mcp.server import cli_status
        result = json.loads(cli_status())
        assert result == []


class TestCliProbe:
    @patch("llm_relay.orch.discovery.discover_all", return_value=_make_statuses())
    def test_probe_by_short_name(self, mock_discover):
        from llm_relay.mcp.server import cli_probe
        result = json.loads(cli_probe("claude"))
        assert result["cli_id"] == "claude-code"
        assert result["binary_path"] == "/usr/bin/claude"
        assert result["installed"] is True

    @patch("llm_relay.orch.discovery.discover_all", return_value=_make_statuses())
    def test_probe_by_cli_id(self, mock_discover):
        from llm_relay.mcp.server import cli_probe
        result = json.loads(cli_probe("gemini-cli"))
        assert result["cli_id"] == "gemini-cli"

    @patch("llm_relay.orch.discovery.discover_all", return_value=_make_statuses())
    def test_probe_not_found(self, mock_discover):
        from llm_relay.mcp.server import cli_probe
        result = json.loads(cli_probe("unknown"))
        assert "error" in result


class TestCliDelegate:
    @patch("llm_relay.orch.discovery.discover_all", return_value=_make_statuses())
    @patch("llm_relay.orch.executor.execute_cli")
    def test_delegate_success(self, mock_exec, mock_discover):
        mock_exec.return_value = DelegationResult(
            cli_id="claude-code", auth_method=AuthMethod.CLI_OAUTH,
            success=True, output="Hello!", duration_ms=150.0, exit_code=0,
        )
        from llm_relay.mcp.server import cli_delegate
        result = json.loads(cli_delegate("claude", "say hello"))
        assert result["success"] is True
        assert result["output"] == "Hello!"
        assert result["cli_id"] == "claude-code"

    @patch("llm_relay.orch.discovery.discover_all", return_value=[])
    def test_delegate_no_cli_available(self, mock_discover):
        from llm_relay.mcp.server import cli_delegate
        result = json.loads(cli_delegate("claude", "say hello"))
        assert result["success"] is False
        assert "not available" in result["error"]

    @patch("llm_relay.orch.discovery.discover_all", return_value=_make_statuses())
    @patch("llm_relay.orch.executor.execute_cli")
    def test_delegate_with_options(self, mock_exec, mock_discover):
        mock_exec.return_value = DelegationResult(
            cli_id="gemini-cli", auth_method=AuthMethod.CLI_OAUTH,
            success=True, output="done", duration_ms=80.0, exit_code=0,
        )
        from llm_relay.mcp.server import cli_delegate
        result = json.loads(cli_delegate("gemini", "analyze", model="gemini-2.5-pro", timeout=60))
        assert result["success"] is True
        mock_exec.assert_called_once()
        call_kwargs = mock_exec.call_args
        assert call_kwargs.kwargs["model"] == "gemini-2.5-pro"
        assert call_kwargs.kwargs["timeout"] == 60


class TestOrchDelegate:
    @patch("llm_relay.orch.router.get_available")
    @patch("llm_relay.orch.router.execute_cli")
    @patch("llm_relay.orch.router.get_orch_conn")
    def test_smart_delegate(self, mock_conn, mock_exec, mock_avail):
        mock_avail.return_value = _make_statuses()
        mock_exec.return_value = DelegationResult(
            cli_id="claude-code", auth_method=AuthMethod.CLI_OAUTH,
            success=True, output="result", duration_ms=200.0, exit_code=0,
        )
        mock_conn.return_value = MagicMock()

        from llm_relay.mcp.server import orch_delegate
        result = json.loads(orch_delegate("test task", strategy="strongest"))
        assert result["success"] is True
        assert result["strategy"] == "strongest"
        assert mock_exec.call_args.kwargs["model"] is None
        assert mock_exec.call_args.kwargs["working_dir"] is None
        assert mock_exec.call_args.kwargs["timeout"] == 120

    @patch("llm_relay.orch.router.get_available")
    @patch("llm_relay.orch.router.execute_cli")
    @patch("llm_relay.orch.router.get_orch_conn")
    def test_smart_delegate_forwards_working_dir_timeout_model(self, mock_conn, mock_exec, mock_avail):
        mock_avail.return_value = _make_statuses()
        mock_exec.return_value = DelegationResult(
            cli_id="openai-codex", auth_method=AuthMethod.CLI_OAUTH,
            success=True, output="OK1", duration_ms=120.0, exit_code=0,
        )
        mock_conn.return_value = MagicMock()

        from llm_relay.mcp.server import orch_delegate
        result = json.loads(orch_delegate(
            "review changes",
            strategy="auto",
            preferred_cli="codex",
            model="gpt-5.4",
            working_dir="/tmp/repo",
            timeout=300,
        ))
        assert result["success"] is True
        assert result["cli_id"] == "openai-codex"
        assert mock_exec.call_args.args[0].cli_id == "openai-codex"
        assert mock_exec.call_args.kwargs["model"] == "gpt-5.4"
        assert mock_exec.call_args.kwargs["working_dir"] == "/tmp/repo"
        assert mock_exec.call_args.kwargs["timeout"] == 300

    @patch("llm_relay.orch.router.get_available")
    @patch("llm_relay.orch.router.execute_cli")
    @patch("llm_relay.orch.router.get_orch_conn")
    def test_smart_delegate_nonpositive_timeout_falls_back_to_default(self, mock_conn, mock_exec, mock_avail):
        mock_avail.return_value = _make_statuses()
        mock_exec.return_value = DelegationResult(
            cli_id="claude-code", auth_method=AuthMethod.CLI_OAUTH,
            success=True, output="ok", duration_ms=10.0, exit_code=0,
        )
        mock_conn.return_value = MagicMock()

        from llm_relay.mcp.server import orch_delegate
        orch_delegate("test task", timeout=0)
        assert mock_exec.call_args.kwargs["timeout"] == 120

    @patch("llm_relay.orch.router.get_available", return_value=[])
    def test_no_available_cli(self, mock_avail):
        from llm_relay.mcp.server import orch_delegate
        result = json.loads(orch_delegate("test"))
        assert result["success"] is False
        assert "No authenticated" in result["error"]


class TestAntigravityAliases:
    def test_alias_table(self):
        from llm_relay.mcp.server import _CLI_ALIASES
        assert _CLI_ALIASES["agy"] == "antigravity-cli"
        assert _CLI_ALIASES["antigravity"] == "antigravity-cli"
        assert _CLI_ALIASES["gemini"] == "gemini-cli"
        assert _CLI_ALIASES["claude"] == "claude-code"
        assert _CLI_ALIASES["codex"] == "openai-codex"

    @patch("llm_relay.orch.discovery.discover_all", return_value=_make_statuses_with_agy())
    @patch("llm_relay.orch.executor.execute_cli")
    def test_cli_delegate_agy(self, mock_exec, mock_discover):
        mock_exec.return_value = DelegationResult(
            cli_id="antigravity-cli", auth_method=AuthMethod.CLI_OAUTH,
            success=True, output="pong\n", duration_ms=8000.0, exit_code=0,
        )
        from llm_relay.mcp.server import cli_delegate
        result = json.loads(cli_delegate("agy", "ping", model="gemini-4-neon-medium"))
        assert result["success"] is True
        assert result["cli_id"] == "antigravity-cli"
        target = mock_exec.call_args.args[0]
        assert target.cli_id == "antigravity-cli"
        assert mock_exec.call_args.kwargs["model"] == "gemini-4-neon-medium"

    @patch("llm_relay.orch.discovery.discover_all", return_value=_make_statuses_with_agy())
    @patch("llm_relay.orch.executor.execute_cli")
    def test_cli_delegate_gemini_still_means_gemini_cli(self, mock_exec, mock_discover):
        mock_exec.return_value = DelegationResult(
            cli_id="gemini-cli", auth_method=AuthMethod.CLI_OAUTH,
            success=True, output="done", duration_ms=80.0, exit_code=0,
        )
        from llm_relay.mcp.server import cli_delegate
        cli_delegate("gemini", "analyze")
        assert mock_exec.call_args.args[0].cli_id == "gemini-cli"

    @patch("llm_relay.orch.discovery.discover_all", return_value=_make_statuses_with_agy())
    def test_cli_probe_antigravity(self, mock_discover):
        from llm_relay.mcp.server import cli_probe
        result = json.loads(cli_probe("antigravity"))
        assert result["cli_id"] == "antigravity-cli"
        assert result["binary_name"] == "agy"
        assert result["api_key_name"] is None

    @patch("llm_relay.orch.discovery.discover_all", return_value=_make_statuses_with_agy())
    def test_cli_probe_agy(self, mock_discover):
        from llm_relay.mcp.server import cli_probe
        assert json.loads(cli_probe("agy"))["cli_id"] == "antigravity-cli"

    @patch("llm_relay.orch.router.get_available", return_value=_make_statuses_with_agy())
    @patch("llm_relay.orch.router.execute_cli")
    @patch("llm_relay.orch.router.get_orch_conn")
    def test_orch_delegate_preferred_agy(self, mock_conn, mock_exec, mock_avail):
        mock_exec.return_value = DelegationResult(
            cli_id="antigravity-cli", auth_method=AuthMethod.CLI_OAUTH,
            success=True, output="ok", duration_ms=10.0, exit_code=0,
        )
        mock_conn.return_value = MagicMock()
        from llm_relay.mcp.server import orch_delegate
        result = json.loads(orch_delegate("task", preferred_cli="agy"))
        assert result["cli_id"] == "antigravity-cli"
        assert mock_exec.call_args.args[0].cli_id == "antigravity-cli"

    @patch("llm_relay.orch.router.get_available", return_value=_make_statuses_with_agy())
    @patch("llm_relay.orch.router.execute_cli")
    @patch("llm_relay.orch.router.get_orch_conn")
    def test_orch_delegate_fastest_picks_agy(self, mock_conn, mock_exec, mock_avail):
        mock_exec.return_value = DelegationResult(
            cli_id="antigravity-cli", auth_method=AuthMethod.CLI_OAUTH,
            success=True, output="ok", duration_ms=10.0, exit_code=0,
        )
        mock_conn.return_value = MagicMock()
        from llm_relay.mcp.server import orch_delegate
        orch_delegate("task", strategy="fastest")
        assert mock_exec.call_args.args[0].cli_id == "antigravity-cli"


_QUOTA = {"verdict": "blocked", "group": "gemini", "note": "gemini-5h 4.0% < floor 10%"}


def _agy_result(quota=None) -> DelegationResult:
    result = DelegationResult(
        cli_id="antigravity-cli", auth_method=AuthMethod.CLI_OAUTH,
        success=quota is None, output="" if quota else "pong\n", exit_code=-1 if quota else 0,
        error="quota preflight: gemini-5h has 4.0% left (floor 10%). agy was not started." if quota else None,
    )
    if quota is not None:
        result.quota = quota
    return result


class TestDelegateQuotaPayload:
    @patch("llm_relay.orch.discovery.discover_all", return_value=_make_statuses_with_agy())
    @patch("llm_relay.orch.executor.execute_cli")
    def test_cli_delegate_carries_quota(self, mock_exec, mock_discover):
        mock_exec.return_value = _agy_result(_QUOTA)
        from llm_relay.mcp.server import cli_delegate
        result = json.loads(cli_delegate("agy", "ping"))
        assert result["success"] is False and result["quota"] == _QUOTA
        assert result["error"].startswith("quota preflight:")
        assert set(mock_exec.call_args.kwargs) == {"model", "working_dir", "max_budget_usd", "timeout"}

    @patch("llm_relay.orch.discovery.discover_all", return_value=_make_statuses_with_agy())
    @patch("llm_relay.orch.executor.execute_cli")
    def test_cli_delegate_without_quota_has_no_key(self, mock_exec, mock_discover):
        mock_exec.return_value = _agy_result()
        from llm_relay.mcp.server import cli_delegate
        result = json.loads(cli_delegate("agy", "ping"))
        assert "quota" not in result

    @patch("llm_relay.orch.discovery.discover_all", return_value=_make_statuses_with_agy())
    @patch("llm_relay.orch.executor.execute_cli")
    def test_cli_delegate_result_without_quota_attribute(self, mock_exec, mock_discover):
        # A result object from an older class that has no quota attribute at all.
        mock_exec.return_value = MagicMock(
            spec=["cli_id", "auth_method", "success", "output", "error", "duration_ms", "exit_code"],
            cli_id="antigravity-cli", auth_method=AuthMethod.CLI_OAUTH, success=True, output="pong",
            error=None, duration_ms=1.0, exit_code=0,
        )
        from llm_relay.mcp.server import cli_delegate
        assert "quota" not in json.loads(cli_delegate("agy", "ping"))

    @patch("llm_relay.orch.router.get_available", return_value=_make_statuses_with_agy())
    @patch("llm_relay.orch.router.execute_cli")
    @patch("llm_relay.orch.router.get_orch_conn")
    def test_orch_delegate_carries_quota(self, mock_conn, mock_exec, mock_avail):
        mock_exec.return_value = _agy_result(_QUOTA)
        mock_conn.return_value = MagicMock()
        from llm_relay.mcp.server import orch_delegate
        result = json.loads(orch_delegate("task", preferred_cli="agy"))
        assert result["quota"] == _QUOTA

    @patch("llm_relay.orch.router.get_available", return_value=_make_statuses())
    @patch("llm_relay.orch.router.execute_cli")
    @patch("llm_relay.orch.router.get_orch_conn")
    def test_orch_delegate_other_cli_has_no_key(self, mock_conn, mock_exec, mock_avail):
        mock_exec.return_value = DelegationResult(
            cli_id="claude-code", auth_method=AuthMethod.CLI_OAUTH,
            success=True, output="result", duration_ms=200.0, exit_code=0,
        )
        mock_conn.return_value = MagicMock()
        from llm_relay.mcp.server import orch_delegate
        assert "quota" not in json.loads(orch_delegate("task", strategy="strongest"))


class TestOrchHistory:
    @patch("llm_relay.orch.db.get_orch_conn")
    @patch("llm_relay.orch.db.get_delegation_history")
    def test_returns_history(self, mock_history, mock_conn):
        mock_conn.return_value = MagicMock()
        mock_history.return_value = [
            {"id": 1, "cli_id": "claude-code", "success": 1, "duration_ms": 100},
            {"id": 2, "cli_id": "gemini-cli", "success": 0, "duration_ms": 50},
        ]
        from llm_relay.mcp.server import orch_history
        result = json.loads(orch_history(limit=10))
        assert result["count"] == 2
        assert len(result["delegations"]) == 2

    @patch("llm_relay.orch.db.get_orch_conn", side_effect=Exception("DB error"))
    def test_db_error_graceful(self, mock_conn):
        from llm_relay.mcp.server import orch_history
        result = json.loads(orch_history())
        assert "error" in result
        assert result["delegations"] == []


class TestRelayStats:
    @patch("llm_relay.orch.db.get_orch_conn")
    @patch("llm_relay.orch.db.get_delegation_stats")
    def test_returns_stats(self, mock_stats, mock_conn):
        mock_conn.return_value = MagicMock()
        mock_stats.return_value = {
            "window_hours": 8,
            "total_delegations": 5,
            "per_cli": {"claude-code": {"total": 3, "successes": 3}},
        }
        from llm_relay.mcp.server import relay_stats
        result = json.loads(relay_stats(window_hours=8))
        assert result["total_delegations"] == 5

    @patch("llm_relay.orch.db.get_orch_conn", side_effect=Exception("DB error"))
    def test_db_error_graceful(self, mock_conn):
        from llm_relay.mcp.server import relay_stats
        result = json.loads(relay_stats())
        assert "error" in result
