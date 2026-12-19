"""Tests for orch/executor.py — subprocess wrapper."""

import json
import os
import subprocess
from unittest.mock import MagicMock, patch

import pytest

from llm_relay.orch.executor import (
    _AGY_READ_ONLY_SETTINGS,
    _build_antigravity_cmd,
    _build_claude_cmd,
    _build_codex_cmd,
    _build_gemini_cmd,
    _classify_codex_failure,
    _parse_antigravity_output,
    _parse_codex_jsonl,
    _parse_codex_output,
    _parse_json_output,
    execute_cli,
    prompt_hash,
    prompt_preview,
)
from llm_relay.orch.models import AuthMethod, CLIStatus


@pytest.fixture(autouse=True)
def _no_agy_quota_preflight(monkeypatch):
    """Keep the agy tests here about the main command only (one subprocess call each).

    The quota preflight that execute_cli runs before agy has its own tests in
    test_agy_quota.py, which switch it back on.
    """
    monkeypatch.setenv("LLM_RELAY_AGY_QUOTA_CHECK", "0")


def _make_cli(cli_id: str = "claude-code", binary_name: str = "claude", path: str = "/usr/bin/claude") -> CLIStatus:
    return CLIStatus(
        cli_id=cli_id,
        binary_name=binary_name,
        binary_path=path,
        installed=True,
        cli_authenticated=True,
        api_key_name="TEST_KEY",
        api_key_available=False,
        preferred_auth=AuthMethod.CLI_OAUTH,
    )


class TestBuildCommands:
    def test_claude_basic(self):
        cli = _make_cli()
        cmd = _build_claude_cmd(cli, "hello world")
        assert cmd == ["/usr/bin/claude", "-p", "hello world", "--output-format", "json"]

    def test_claude_with_model(self):
        cli = _make_cli()
        cmd = _build_claude_cmd(cli, "test", model="sonnet")
        assert "--model" in cmd
        assert "sonnet" in cmd

    def test_claude_with_budget(self):
        cli = _make_cli()
        cmd = _build_claude_cmd(cli, "test", max_budget_usd=0.5)
        assert "--max-budget-usd" in cmd
        assert "0.5" in cmd

    def test_codex_basic(self):
        cli = _make_cli("openai-codex", "codex", "/usr/bin/codex")
        with patch.dict(os.environ, _env_without_codex_vars(), clear=True):
            cmd = _build_codex_cmd(cli, "fix bug")
        assert cmd == [
            "/usr/bin/codex", "exec", "--json", "--skip-git-repo-check",
            "-s", "read-only", "fix bug",
        ]
        assert "--full-auto" not in cmd

    def test_codex_with_dir_model_and_output_file(self):
        cli = _make_cli("openai-codex", "codex", "/usr/bin/codex")
        with patch.dict(os.environ, _env_without_codex_vars(), clear=True):
            cmd = _build_codex_cmd(
                cli, "test", model="gpt-5.4", working_dir="/tmp/project", output_file="/tmp/last.txt",
            )
        assert cmd == [
            "/usr/bin/codex", "exec", "--json", "--skip-git-repo-check",
            "-s", "read-only", "-m", "gpt-5.4", "-C", "/tmp/project", "-o", "/tmp/last.txt", "test",
        ]
        assert "--full-auto" not in cmd

    def test_codex_profile_omits_sandbox(self):
        cli = _make_cli("openai-codex", "codex", "/usr/bin/codex")
        env = dict(_env_without_codex_vars(), LLM_RELAY_CODEX_PROFILE="review")
        with patch.dict(os.environ, env, clear=True):
            cmd = _build_codex_cmd(cli, "fix bug")
        assert cmd == [
            "/usr/bin/codex", "exec", "--json", "--skip-git-repo-check",
            "-p", "review", "fix bug",
        ]
        assert "-s" not in cmd
        assert "--sandbox" not in cmd
        assert "--dangerously-bypass-approvals-and-sandbox" not in cmd
        assert "--full-auto" not in cmd

    def test_codex_profile_and_sandbox_are_mutually_exclusive(self):
        """Passing -s overrides permission profiles in Codex, so profile suppresses sandbox."""
        cli = _make_cli("openai-codex", "codex", "/usr/bin/codex")
        for sandbox_val in ("workspace-write", "danger-full-access", "none"):
            env = dict(
                _env_without_codex_vars(),
                LLM_RELAY_CODEX_PROFILE="review",
                LLM_RELAY_CODEX_SANDBOX=sandbox_val,
            )
            with patch.dict(os.environ, env, clear=True):
                cmd = _build_codex_cmd(cli, "fix bug")
            assert cmd[cmd.index("-p") + 1] == "review"
            assert "-s" not in cmd
            assert "--sandbox" not in cmd
            assert "--dangerously-bypass-approvals-and-sandbox" not in cmd
            assert "--full-auto" not in cmd

    def test_codex_blank_profile_falls_back_to_sandbox(self):
        cli = _make_cli("openai-codex", "codex", "/usr/bin/codex")
        env = dict(_env_without_codex_vars(), LLM_RELAY_CODEX_PROFILE="   ")
        with patch.dict(os.environ, env, clear=True):
            cmd = _build_codex_cmd(cli, "fix bug")
        assert "-p" not in cmd
        assert cmd[cmd.index("-s") + 1] == "read-only"
        assert "--full-auto" not in cmd

    def test_codex_sandbox_none(self):
        cli = _make_cli("openai-codex", "codex", "/usr/bin/codex")
        env = dict(_env_without_codex_vars(), LLM_RELAY_CODEX_SANDBOX="none")
        with patch.dict(os.environ, env, clear=True):
            cmd = _build_codex_cmd(cli, "fix bug")
        assert "--dangerously-bypass-approvals-and-sandbox" in cmd
        assert "--full-auto" not in cmd
        assert "-s" not in cmd
        assert "--sandbox" not in cmd
        assert "-p" not in cmd

    def test_codex_sandbox_danger_full_access(self):
        cli = _make_cli("openai-codex", "codex", "/usr/bin/codex")
        env = dict(_env_without_codex_vars(), LLM_RELAY_CODEX_SANDBOX="danger-full-access")
        with patch.dict(os.environ, env, clear=True):
            cmd = _build_codex_cmd(cli, "fix bug")
        assert "--full-auto" not in cmd
        assert cmd[cmd.index("-s") + 1] == "danger-full-access"
        assert "--dangerously-bypass-approvals-and-sandbox" not in cmd

    def test_codex_sandbox_empty_defaults_to_read_only(self):
        cli = _make_cli("openai-codex", "codex", "/usr/bin/codex")
        env = dict(_env_without_codex_vars(), LLM_RELAY_CODEX_SANDBOX="")
        with patch.dict(os.environ, env, clear=True):
            cmd = _build_codex_cmd(cli, "fix bug")
        assert cmd[cmd.index("-s") + 1] == "read-only"

    def test_codex_sandbox_and_profile_read_per_invocation(self):
        """Profile and sandbox env vars are re-read on each call, not cached at import."""
        cli = _make_cli("openai-codex", "codex", "/usr/bin/codex")
        with patch.dict(os.environ, dict(_env_without_codex_vars(), LLM_RELAY_CODEX_SANDBOX="workspace-write"),
                        clear=True):
            cmd1 = _build_codex_cmd(cli, "first")
        with patch.dict(os.environ, dict(_env_without_codex_vars(), LLM_RELAY_CODEX_SANDBOX="none"), clear=True):
            cmd2 = _build_codex_cmd(cli, "second")
        with patch.dict(os.environ, dict(_env_without_codex_vars(), LLM_RELAY_CODEX_PROFILE="strict"), clear=True):
            cmd3 = _build_codex_cmd(cli, "third")
        assert cmd1[cmd1.index("-s") + 1] == "workspace-write"
        assert "--dangerously-bypass-approvals-and-sandbox" in cmd2
        assert cmd3[cmd3.index("-p") + 1] == "strict"
        assert "-s" not in cmd3

    def test_gemini_basic(self):
        cli = _make_cli("gemini-cli", "gemini", "/usr/bin/gemini")
        cmd = _build_gemini_cmd(cli, "analyze")
        assert cmd == ["/usr/bin/gemini", "-p", "analyze", "--output-format", "json", "-y"]

    def test_gemini_with_model(self):
        cli = _make_cli("gemini-cli", "gemini", "/usr/bin/gemini")
        cmd = _build_gemini_cmd(cli, "test", model="gemini-2.5-pro")
        assert "-m" in cmd
        assert "gemini-2.5-pro" in cmd


# Envelopes measured from agy 1.5.13 (see spec 2026-11-20).
_AGY_SUCCESS = (
    '{"conversation_id":"55728780-8beb-4b28-914c-50ef1383a106","status":"SUCCESS","response":"pong\\n",'
    '"duration_seconds":2.663791273,"num_turns":1,"usage":{"input_tokens":9667,"output_tokens":19,'
    '"thinking_tokens":14,"cache_read_tokens":0,"total_tokens":9686}}'
)
_AGY_DENIED = (
    '{"conversation_id":"aa7ec76b-9bd4-47e9-98e4-0d87f2d08ad1","status":"SUCCESS","response":"",'
    '"duration_seconds":4.596510701,"num_turns":1,"usage":{"input_tokens":9707,"output_tokens":227,'
    '"thinking_tokens":98,"cache_read_tokens":0,"total_tokens":9934},'
    '"denied_actions":[{"action":"command","display_name":"Bash"}]}'
)
_AGY_INVALID_MODEL = (
    '{"conversation_id":"","status":"ERROR","response":"","error":"invalid model selection '
    '(--model \\"no-such-model\\" --effort \\"\\"): model no-such-model is not recognized as a known '
    'model or custom model in settings","duration_seconds":0,"num_turns":0,"usage":{"input_tokens":0,'
    '"output_tokens":0,"thinking_tokens":0,"cache_read_tokens":0,"total_tokens":0}}'
)
_AGY_PRINT_TIMEOUT = (
    '{"conversation_id":"f07ecce6-bcd9-489a-9f12-ee4b69b11e23","status":"ERROR","response":"",'
    '"error":"print timeout after 2s with the turn still in progress; the response is partial",'
    '"duration_seconds":0,"num_turns":1,"usage":{"input_tokens":0,"output_tokens":0,"thinking_tokens":0,'
    '"cache_read_tokens":0,"total_tokens":0},"finished_reason":"print_timeout"}'
)
_AGY_INVALID_MODEL_ERROR = (
    'invalid model selection (--model "no-such-model" --effort ""): model no-such-model is not '
    "recognized as a known model or custom model in settings"
)


def _agy_cli() -> CLIStatus:
    return _make_cli("antigravity-cli", "agy", "/usr/bin/agy")


def _env_without_agy_permissions():
    return {k: v for k, v in os.environ.items() if k != "LLM_RELAY_AGY_PERMISSIONS"}


def _env_without_codex_vars():
    return {k: v for k, v in os.environ.items() if k not in ("LLM_RELAY_CODEX_PROFILE", "LLM_RELAY_CODEX_SANDBOX")}


# Real Codex 0.179.0 `codex exec --json` event stream shape.
_CODEX_0179_JSONL = "\n".join([
    '{"type":"thread.started","thread_id":"01a28d64-d67b-7862-b48e-fcf33c9f6812"}',
    '{"type":"turn.started"}',
    '{"type":"item.completed","item":{"id":"item_0","type":"agent_message","text":"OK1","phase":"final_answer"}}',
    '{"type":"turn.completed","usage":{"input_tokens":11465,"cached_input_tokens":9472,'
    '"cache_write_input_tokens":0,"output_tokens":6,"reasoning_output_tokens":0}}',
])


def _codex_cli() -> CLIStatus:
    return _make_cli("openai-codex", "codex", "/usr/bin/codex")


class TestBuildAntigravityCmd:
    def test_default_is_read_only(self):
        with patch.dict(os.environ, _env_without_agy_permissions(), clear=True):
            cmd = _build_antigravity_cmd(_agy_cli(), "ping")
        assert cmd == [
            "/usr/bin/agy", "-p", "ping", "--output-format", "json",
            "--settings", json.dumps(_AGY_READ_ONLY_SETTINGS, separators=(",", ":")),
            "--model", "gemini-4-carbon-high",
        ]

    def test_default_model_is_pinned(self):
        with patch.dict(os.environ, _env_without_agy_permissions(), clear=True):
            cmd = _build_antigravity_cmd(_agy_cli(), "ping")
        assert cmd[cmd.index("--model") + 1] == "gemini-4-carbon-high"

    def test_explicit_model_wins_over_default(self):
        env = dict(_env_without_agy_permissions(), LLM_RELAY_AGY_DEFAULT_MODEL="gemini-4-neon-high")
        with patch.dict(os.environ, env, clear=True):
            cmd = _build_antigravity_cmd(_agy_cli(), "ping", model="gemini-4-hydrogen-low")
        assert cmd.count("--model") == 1
        assert cmd[cmd.index("--model") + 1] == "gemini-4-hydrogen-low"

    def test_default_model_env_override(self):
        env = dict(_env_without_agy_permissions(), LLM_RELAY_AGY_DEFAULT_MODEL="gemini-4-neon-medium")
        with patch.dict(os.environ, env, clear=True):
            cmd = _build_antigravity_cmd(_agy_cli(), "ping")
        assert cmd[cmd.index("--model") + 1] == "gemini-4-neon-medium"

    def test_empty_default_model_env_leaves_choice_to_agy(self):
        env = dict(_env_without_agy_permissions(), LLM_RELAY_AGY_DEFAULT_MODEL="")
        with patch.dict(os.environ, env, clear=True):
            cmd = _build_antigravity_cmd(_agy_cli(), "ping")
        assert "--model" not in cmd
        assert "--dangerously-skip-permissions" not in cmd
        assert "--print-timeout" not in cmd
        assert "--model" not in cmd

    def test_settings_parse_back_to_read_only_rules(self):
        with patch.dict(os.environ, _env_without_agy_permissions(), clear=True):
            cmd = _build_antigravity_cmd(_agy_cli(), "ping")
        settings = cmd[cmd.index("--settings") + 1]
        assert json.loads(settings) == _AGY_READ_ONLY_SETTINGS
        assert " " not in settings  # compact JSON

    def test_with_model(self):
        with patch.dict(os.environ, _env_without_agy_permissions(), clear=True):
            cmd = _build_antigravity_cmd(_agy_cli(), "ping", model="gemini-4-neon-medium")
        assert cmd[-2:] == ["--model", "gemini-4-neon-medium"]

    def test_full_permissions(self):
        with patch.dict(os.environ, {"LLM_RELAY_AGY_PERMISSIONS": "full"}):
            cmd = _build_antigravity_cmd(_agy_cli(), "ping")
        assert "--dangerously-skip-permissions" in cmd
        assert "--settings" not in cmd

    def test_unknown_permissions_value_falls_back_to_read_only(self):
        with patch.dict(os.environ, {"LLM_RELAY_AGY_PERMISSIONS": "FULL"}):
            cmd = _build_antigravity_cmd(_agy_cli(), "ping")
        assert "--dangerously-skip-permissions" not in cmd
        assert "--settings" in cmd

    def test_permissions_read_per_invocation(self):
        with patch.dict(os.environ, {"LLM_RELAY_AGY_PERMISSIONS": "read-only"}):
            cmd1 = _build_antigravity_cmd(_agy_cli(), "first")
        with patch.dict(os.environ, {"LLM_RELAY_AGY_PERMISSIONS": "full"}):
            cmd2 = _build_antigravity_cmd(_agy_cli(), "second")
        assert "--settings" in cmd1
        assert "--dangerously-skip-permissions" in cmd2

    def test_print_timeout_margin(self):
        cmd = _build_antigravity_cmd(_agy_cli(), "ping", timeout=120)
        assert cmd[cmd.index("--print-timeout") + 1] == "110s"

    def test_print_timeout_floor(self):
        cmd = _build_antigravity_cmd(_agy_cli(), "ping", timeout=5)
        assert cmd[cmd.index("--print-timeout") + 1] == "1s"

    def test_print_timeout_absent_without_timeout(self):
        assert "--print-timeout" not in _build_antigravity_cmd(_agy_cli(), "ping", timeout=None)
        assert "--print-timeout" not in _build_antigravity_cmd(_agy_cli(), "ping", timeout=0)

    def test_other_builders_ignore_timeout(self):
        claude = _make_cli()
        codex = _make_cli("openai-codex", "codex", "/usr/bin/codex")
        gemini = _make_cli("gemini-cli", "gemini", "/usr/bin/gemini")
        assert _build_claude_cmd(claude, "x", timeout=120) == _build_claude_cmd(claude, "x")
        assert _build_codex_cmd(codex, "x", timeout=120) == _build_codex_cmd(codex, "x")
        assert _build_gemini_cmd(gemini, "x", timeout=120) == _build_gemini_cmd(gemini, "x")


class TestParseAntigravityOutput:
    def test_success(self):
        assert _parse_antigravity_output(_AGY_SUCCESS) == ("pong\n", None)

    def test_auto_denied_tool_is_failure(self):
        output, reason = _parse_antigravity_output(_AGY_DENIED)
        assert output == ""
        assert reason == "tool permission auto-denied in headless mode (Bash); no output produced"

    def test_denied_names_fall_back_to_action(self):
        stdout = json.dumps({
            "status": "SUCCESS", "response": "",
            "denied_actions": [{"action": "command", "display_name": "Bash"}, {"action": "write_file"}],
        })
        _, reason = _parse_antigravity_output(stdout)
        assert "(Bash, write_file)" in reason

    def test_invalid_model(self):
        assert _parse_antigravity_output(_AGY_INVALID_MODEL) == ("", _AGY_INVALID_MODEL_ERROR)

    def test_print_timeout(self):
        output, reason = _parse_antigravity_output(_AGY_PRINT_TIMEOUT)
        assert output == ""
        assert reason == "print timeout after 2s with the turn still in progress; the response is partial"

    def test_error_status_without_error_field(self):
        assert _parse_antigravity_output('{"status":"ERROR","response":""}') == ("", "status ERROR")

    def test_response_with_denied_actions_is_success(self):
        stdout = json.dumps({
            "status": "SUCCESS", "response": "answer",
            "denied_actions": [{"action": "command", "display_name": "Bash"}],
        })
        assert _parse_antigravity_output(stdout) == ("answer", None)

    def test_empty_response_without_denials(self):
        assert _parse_antigravity_output('{"status":"SUCCESS","response":"  "}') == ("", "empty response")

    def test_non_json(self):
        assert _parse_antigravity_output("  plain text\n") == ("plain text", None)

    def test_json_not_an_object(self):
        assert _parse_antigravity_output("[1, 2]") == ("[1, 2]", None)

    def test_blank(self):
        assert _parse_antigravity_output("") == ("", "empty output")
        assert _parse_antigravity_output("  \n") == ("", "empty output")


class TestExecuteAntigravity:
    @patch("llm_relay.orch.executor.subprocess.run")
    def test_success(self, mock_run):
        mock_run.return_value = MagicMock(returncode=0, stdout=_AGY_SUCCESS, stderr="")
        result = execute_cli(_agy_cli(), "ping", timeout=120)
        assert result.success is True
        assert result.output == "pong\n"
        assert result.error is None
        assert result.exit_code == 0
        cmd = mock_run.call_args[0][0]
        assert cmd[:5] == ["/usr/bin/agy", "-p", "ping", "--output-format", "json"]
        assert cmd[cmd.index("--print-timeout") + 1] == "110s"
        assert mock_run.call_args[1]["timeout"] == 120
        assert mock_run.call_args[1]["stdin"] == subprocess.DEVNULL

    @patch("llm_relay.orch.executor.subprocess.run")
    def test_auto_denied_rc0_is_failure(self, mock_run):
        mock_run.return_value = MagicMock(returncode=0, stdout=_AGY_DENIED, stderr="")
        result = execute_cli(_agy_cli(), "run ls")
        assert result.success is False
        assert "Bash" in result.error
        assert result.output == ""
        assert result.exit_code == 0

    @patch("llm_relay.orch.executor.subprocess.run")
    def test_invalid_model_uses_envelope_error(self, mock_run):
        mock_run.return_value = MagicMock(returncode=1, stdout=_AGY_INVALID_MODEL, stderr="some stderr noise")
        result = execute_cli(_agy_cli(), "ping", model="no-such-model")
        assert result.success is False
        assert result.error == _AGY_INVALID_MODEL_ERROR
        assert result.exit_code == 1

    @patch("llm_relay.orch.executor.subprocess.run")
    def test_print_timeout_rc3(self, mock_run):
        mock_run.return_value = MagicMock(returncode=3, stdout=_AGY_PRINT_TIMEOUT, stderr="")
        result = execute_cli(_agy_cli(), "ping")
        assert result.success is False
        assert "print timeout" in result.error
        assert result.exit_code == 3

    @patch("llm_relay.orch.executor.subprocess.run")
    def test_non_json_nonzero_rc_falls_back_to_stderr(self, mock_run):
        mock_run.return_value = MagicMock(returncode=2, stdout="boom", stderr="agy: crashed")
        result = execute_cli(_agy_cli(), "ping")
        assert result.success is False
        assert result.error == "agy: crashed"
        assert result.output == "boom"
        assert result.exit_code == 2

    @patch("llm_relay.orch.executor.subprocess.run")
    def test_gemini_empty_rc0_unchanged(self, mock_run):
        # The envelope check is agy-only; other CLIs keep the return-code rule.
        mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")
        result = execute_cli(_make_cli("gemini-cli", "gemini", "/usr/bin/gemini"), "ping")
        assert result.success is True
        assert result.output == ""


class TestParseOutput:
    def test_json_with_result(self):
        stdout = json.dumps({"result": "Hello, world!"})
        assert _parse_json_output(stdout) == "Hello, world!"

    def test_json_with_content(self):
        stdout = json.dumps({"content": "Some content"})
        assert _parse_json_output(stdout) == "Some content"

    def test_json_with_text(self):
        stdout = json.dumps({"text": "text output"})
        assert _parse_json_output(stdout) == "text output"

    def test_json_fallback_raw(self):
        stdout = json.dumps({"unknown_field": "value"})
        assert "unknown_field" in _parse_json_output(stdout)

    def test_non_json_passthrough(self):
        assert _parse_json_output("plain text output") == "plain text output"

    def test_empty_string(self):
        assert _parse_json_output("") == ""

    def test_codex_jsonl_0179_sample(self):
        text, err, usage = _parse_codex_jsonl(_CODEX_0179_JSONL)
        assert text == "OK1"
        assert err is None
        assert usage == {
            "input_tokens": 11465,
            "cached_input_tokens": 9472,
            "output_tokens": 6,
            "cache_write_input_tokens": 0,
            "reasoning_output_tokens": 0,
        }

    def test_codex_jsonl_uses_last_completed_agent_message(self):
        lines = [
            json.dumps({"type": "thread.started", "thread_id": "t-1"}),
            json.dumps({"type": "turn.started"}),
            json.dumps({"type": "item.started", "item": {"id": "i0", "type": "agent_message", "text": "in progress"}}),
            json.dumps({"type": "item.completed", "item": {"id": "i0", "type": "agent_message", "text": "draft"}}),
            json.dumps({"type": "item.completed", "item": {"id": "i1", "type": "reasoning", "text": "thinking"}}),
            json.dumps({"type": "item.completed", "item": {"id": "i2", "type": "command_execution", "text": "ls"}}),
            json.dumps({"type": "item.completed", "item": {"id": "i3", "type": "agent_message", "text": "Final"}}),
            json.dumps({"type": "item.updated", "item": {"id": "i4", "type": "agent_message", "text": "partial"}}),
            json.dumps({
                "type": "turn.completed",
                "usage": {"input_tokens": 200, "cached_input_tokens": 50, "output_tokens": 12},
            }),
        ]
        text, err, usage = _parse_codex_jsonl("\n".join(lines))
        assert text == "Final"
        assert err is None
        assert usage == {"input_tokens": 200, "cached_input_tokens": 50, "output_tokens": 12}

    def test_codex_jsonl_empty_and_non_json_never_returns_raw_stdout(self):
        assert _parse_codex_jsonl("") == ("", None, None)
        assert _parse_codex_jsonl("not json at all") == ("", None, None)
        events_only = "\n".join([
            '{"type":"thread.started","thread_id":"t-1"}',
            '{"type":"turn.started"}',
            '{"type":"turn.completed","usage":{"input_tokens":10,"cached_input_tokens":0,"output_tokens":0}}',
        ])
        text, err, usage = _parse_codex_jsonl(events_only)
        assert text == ""
        assert err is None
        assert usage == {"input_tokens": 10, "cached_input_tokens": 0, "output_tokens": 0}

    def test_codex_jsonl_turn_failed_and_error_events(self):
        nested = json.dumps({"type": "turn.failed", "error": {"message": "You have hit your usage limit"}})
        assert _parse_codex_jsonl(nested) == ("", "You have hit your usage limit", None)

        flat = json.dumps({"type": "turn.failed", "message": "Rate limit exceeded"})
        assert _parse_codex_jsonl(flat) == ("", "Rate limit exceeded", None)

        top_err = json.dumps({"type": "error", "message": "Not logged in"})
        assert _parse_codex_jsonl(top_err) == ("", "Not logged in", None)

        err_then_bare_failed = "\n".join([
            json.dumps({"type": "error", "message": "Stream disconnected"}),
            json.dumps({"type": "turn.failed"}),
        ])
        assert _parse_codex_jsonl(err_then_bare_failed) == ("", "Stream disconnected", None)

        assert _parse_codex_jsonl(json.dumps({"type": "turn.failed"})) == ("", "turn failed", None)
        assert _parse_codex_jsonl(json.dumps({"type": "error"})) == ("", "codex error", None)

    def test_codex_output_file_priority_and_fallback(self, tmp_path):
        out_file = tmp_path / "last.txt"
        out_file.write_text("Answer from -o file\n", encoding="utf-8")
        output, reason, usage = _parse_codex_output(_CODEX_0179_JSONL, "", 0, output_file=str(out_file))
        assert output == "Answer from -o file\n"
        assert reason is None
        assert usage["input_tokens"] == 11465

        # Empty/whitespace -o file falls back to JSONL agent_message
        out_file.write_text("   \n", encoding="utf-8")
        output2, reason2, usage2 = _parse_codex_output(_CODEX_0179_JSONL, "", 0, output_file=str(out_file))
        assert output2 == "OK1"
        assert reason2 is None
        assert usage2["output_tokens"] == 6

    def test_codex_output_empty_answer_is_failure(self, tmp_path):
        out_file = tmp_path / "last.txt"
        out_file.write_text("", encoding="utf-8")
        no_answer_jsonl = '{"type":"thread.started","thread_id":"t-1"}\n{"type":"turn.started"}'
        output, reason, _ = _parse_codex_output(no_answer_jsonl, "", 0, output_file=str(out_file))
        assert output == ""
        assert reason == "empty output"

    def test_codex_failure_classification(self):
        assert _classify_codex_failure("Error: Not logged in. Run `codex login`.") == "auth"
        assert _classify_codex_failure("You have reached your usage limit.") == "rate_limit"
        assert _classify_codex_failure("429 Rate limit exceeded") == "rate_limit"
        assert _classify_codex_failure("unexpected argument '--foo'") is None


class TestExecuteCodex:
    @patch("llm_relay.orch.executor._get_codex_gh_token", return_value=None)
    @patch("llm_relay.orch.executor.subprocess.run")
    def test_success_uses_output_file_parses_usage_and_cleans_temp_file(self, mock_run, _mock_tok):
        captured_output_paths = []

        def fake_run(cmd, **kwargs):
            out_path = cmd[cmd.index("-o") + 1]
            captured_output_paths.append(out_path)
            assert os.path.exists(out_path)
            with open(out_path, "w", encoding="utf-8") as f:
                f.write("Answer via -o")
            return MagicMock(returncode=0, stdout=_CODEX_0179_JSONL, stderr="")

        mock_run.side_effect = fake_run
        with patch.dict(os.environ, _env_without_codex_vars(), clear=True):
            result = execute_cli(_codex_cli(), "ping", model="gpt-5.4", working_dir="/tmp")

        assert result.success is True
        assert result.output == "Answer via -o"
        assert result.error is None
        assert result.exit_code == 0
        assert result.usage["input_tokens"] == 11465
        assert result.usage["cached_input_tokens"] == 9472
        assert result.usage["output_tokens"] == 6
        cmd = mock_run.call_args.args[0]
        assert "--full-auto" not in cmd
        assert cmd[cmd.index("-s") + 1] == "read-only"
        assert cmd[cmd.index("-m") + 1] == "gpt-5.4"
        assert cmd[cmd.index("-C") + 1] == "/tmp"
        assert mock_run.call_args.kwargs["stdin"] == subprocess.DEVNULL
        assert len(captured_output_paths) == 1
        assert not os.path.exists(captured_output_paths[0])

    @patch("llm_relay.orch.executor._get_codex_gh_token", return_value=None)
    @patch("llm_relay.orch.executor.subprocess.run")
    def test_falls_back_to_jsonl_when_output_file_empty(self, mock_run, _mock_tok):
        mock_run.return_value = MagicMock(returncode=0, stdout=_CODEX_0179_JSONL, stderr="")
        with patch.dict(os.environ, _env_without_codex_vars(), clear=True):
            result = execute_cli(_codex_cli(), "ping")
        assert result.success is True
        assert result.output == "OK1"
        assert result.usage["input_tokens"] == 11465
        out_path = mock_run.call_args.args[0][mock_run.call_args.args[0].index("-o") + 1]
        assert not os.path.exists(out_path)

    @patch("llm_relay.orch.executor._get_codex_gh_token", return_value=None)
    @patch("llm_relay.orch.executor.subprocess.run")
    def test_empty_answer_rc0_fails_and_does_not_leak_raw_jsonl(self, mock_run, _mock_tok):
        raw = '{"type":"thread.started","thread_id":"t-1"}\n{"type":"turn.started"}'
        mock_run.return_value = MagicMock(returncode=0, stdout=raw, stderr="")
        with patch.dict(os.environ, _env_without_codex_vars(), clear=True):
            result = execute_cli(_codex_cli(), "ping")
        assert result.success is False
        assert result.output == ""
        assert result.error == "empty output"
        assert result.exit_code == 0

    @patch("llm_relay.orch.executor._get_codex_gh_token", return_value=None)
    @patch("llm_relay.orch.executor.subprocess.run")
    def test_turn_failed_event_forces_failure_even_with_rc0(self, mock_run, _mock_tok):
        stream = "\n".join([
            '{"type":"item.completed","item":{"id":"i0","type":"agent_message","text":"partial"}}',
            '{"type":"turn.failed","error":{"message":"You have hit your usage limit"}}',
        ])
        mock_run.return_value = MagicMock(returncode=0, stdout=stream, stderr="")
        with patch.dict(os.environ, _env_without_codex_vars(), clear=True):
            result = execute_cli(_codex_cli(), "ping")
        assert result.success is False
        assert result.error == "rate_limit: You have hit your usage limit"

    @patch("llm_relay.orch.executor._get_codex_gh_token", return_value=None)
    @patch("llm_relay.orch.executor.subprocess.run")
    def test_top_level_error_event_forces_failure(self, mock_run, _mock_tok):
        stream = '{"type":"error","message":"Rate limit reached for model"}'
        mock_run.return_value = MagicMock(returncode=1, stdout=stream, stderr="")
        with patch.dict(os.environ, _env_without_codex_vars(), clear=True):
            result = execute_cli(_codex_cli(), "ping")
        assert result.success is False
        assert result.error == "rate_limit: Rate limit reached for model"
        assert result.exit_code == 1

    @patch("llm_relay.orch.executor._get_codex_gh_token", return_value=None)
    @patch("llm_relay.orch.executor.subprocess.run")
    def test_stderr_not_logged_in_classified_as_auth(self, mock_run, _mock_tok):
        mock_run.return_value = MagicMock(
            returncode=1,
            stdout="",
            stderr="Error: Not logged in. Run `codex login` or set CODEX_API_KEY.\n",
        )
        with patch.dict(os.environ, _env_without_codex_vars(), clear=True):
            result = execute_cli(_codex_cli(), "ping")
        assert result.success is False
        assert result.output == ""
        assert result.error.startswith("auth: ")
        assert "Not logged in" in result.error
        assert result.exit_code == 1

    @patch("llm_relay.orch.executor._get_codex_gh_token", return_value=None)
    @patch("llm_relay.orch.executor.subprocess.run")
    def test_temp_file_cleaned_up_on_timeout_and_os_error(self, mock_run, _mock_tok):
        seen_paths = []

        def raise_timeout(cmd, **kwargs):
            seen_paths.append(cmd[cmd.index("-o") + 1])
            raise subprocess.TimeoutExpired(cmd=cmd, timeout=5)

        mock_run.side_effect = raise_timeout
        result = execute_cli(_codex_cli(), "ping", timeout=5)
        assert result.success is False
        assert "timed out" in result.error
        assert len(seen_paths) == 1 and not os.path.exists(seen_paths[0])

        def raise_oserror(cmd, **kwargs):
            seen_paths.append(cmd[cmd.index("-o") + 1])
            raise OSError("exec failed")

        mock_run.side_effect = raise_oserror
        result2 = execute_cli(_codex_cli(), "ping")
        assert result2.success is False
        assert "exec failed" in result2.error
        assert len(seen_paths) == 2 and not os.path.exists(seen_paths[1])


class TestExecuteCli:
    @patch("llm_relay.orch.executor.subprocess.run")
    def test_success(self, mock_run):
        mock_run.return_value = MagicMock(
            returncode=0,
            stdout=json.dumps({"result": "done"}),
            stderr="",
        )
        cli = _make_cli()
        result = execute_cli(cli, "hello")
        assert result.success is True
        assert result.output == "done"
        assert result.exit_code == 0
        assert result.duration_ms >= 0

    @patch("llm_relay.orch.executor.subprocess.run")
    def test_failure(self, mock_run):
        mock_run.return_value = MagicMock(
            returncode=1,
            stdout="",
            stderr="Error: authentication failed",
        )
        cli = _make_cli()
        result = execute_cli(cli, "hello")
        assert result.success is False
        assert result.error == "Error: authentication failed"
        assert result.exit_code == 1

    @patch("llm_relay.orch.executor.subprocess.run")
    def test_timeout(self, mock_run):
        mock_run.side_effect = subprocess.TimeoutExpired(cmd=["claude"], timeout=5)
        cli = _make_cli()
        result = execute_cli(cli, "hello", timeout=5)
        assert result.success is False
        assert "timed out" in result.error
        assert result.exit_code == -1

    @patch("llm_relay.orch.executor.subprocess.run")
    def test_os_error(self, mock_run):
        mock_run.side_effect = OSError("No such file")
        cli = _make_cli()
        result = execute_cli(cli, "hello")
        assert result.success is False
        assert "No such file" in result.error

    def test_no_binary_path(self):
        cli = CLIStatus(
            cli_id="claude-code", binary_name="claude", binary_path=None,
            installed=False, cli_authenticated=False,
            api_key_name="TEST", api_key_available=False,
            preferred_auth=AuthMethod.NONE,
        )
        result = execute_cli(cli, "hello")
        assert result.success is False
        assert "not found" in result.error

    def test_unknown_cli(self):
        cli = CLIStatus(
            cli_id="unknown-cli", binary_name="unknown", binary_path="/usr/bin/unknown",
            installed=True, cli_authenticated=True,
            api_key_name="TEST", api_key_available=False,
            preferred_auth=AuthMethod.CLI_OAUTH,
        )
        result = execute_cli(cli, "hello")
        assert result.success is False
        assert "Unknown CLI" in result.error


class TestCodexGhTokenInjection:
    """Verify that Codex invocations get GH_TOKEN injected from a user-supplied
    GitHub App token script when configured, and skip cleanly otherwise."""

    def setup_method(self):
        from llm_relay.orch.executor import _reset_codex_gh_token_cache_for_test
        _reset_codex_gh_token_cache_for_test()

    @patch("llm_relay.orch.executor.subprocess.run")
    def test_codex_no_script_configured_no_env_injection(self, mock_run, tmp_path):
        """When the script path doesn't exist, env stays None (subprocess
        inherits the operator's environment) — no failure."""
        mock_run.return_value = MagicMock(returncode=0, stdout=_CODEX_0179_JSONL, stderr="")
        cli = _make_cli(cli_id="openai-codex", binary_name="codex", path="/usr/bin/codex")

        with patch("llm_relay.orch.executor._CODEX_GH_TOKEN_SCRIPT", str(tmp_path / "missing.sh")):
            execute_cli(cli, "hello")

        # subprocess.run was called with env=None (inherit current env)
        assert mock_run.call_args.kwargs.get("env") is None

    @patch("llm_relay.orch.executor.subprocess.run")
    def test_codex_with_token_script_injects_gh_token(self, mock_run, tmp_path):
        """When the script exists, token is generated and merged into subprocess env."""
        # Script that prints a fake token
        token_script = tmp_path / "gen.sh"
        token_script.write_text("#!/bin/bash\necho 'fake-token-abc123'\n")
        token_script.chmod(0o755)

        # First call to subprocess.run returns the token (script invocation),
        # second returns the codex result.
        def run_side_effect(*args, **kwargs):
            cmd = args[0]
            if cmd[0] == str(token_script):
                return MagicMock(returncode=0, stdout="fake-token-abc123\n", stderr="")
            return MagicMock(returncode=0, stdout=_CODEX_0179_JSONL, stderr="")
        mock_run.side_effect = run_side_effect

        cli = _make_cli(cli_id="openai-codex", binary_name="codex", path="/usr/bin/codex")
        with patch("llm_relay.orch.executor._CODEX_GH_TOKEN_SCRIPT", str(token_script)):
            execute_cli(cli, "hello")

        # Find the codex execution call (not the token-generation call)
        codex_call = next(
            c for c in mock_run.call_args_list
            if c.args[0][0] != str(token_script)
        )
        env = codex_call.kwargs.get("env")
        assert env is not None
        assert env.get("GH_TOKEN") == "fake-token-abc123"

    @patch("llm_relay.orch.executor.subprocess.run")
    def test_non_codex_cli_never_calls_token_script(self, mock_run, tmp_path):
        """A claude-code or gemini-cli invocation must not trigger the token script."""
        token_script = tmp_path / "gen.sh"
        token_script.write_text("#!/bin/bash\necho 'should-not-be-called'\n")
        token_script.chmod(0o755)

        mock_run.return_value = MagicMock(returncode=0, stdout='{"result":"x"}', stderr="")
        cli = _make_cli(cli_id="claude-code", binary_name="claude", path="/usr/bin/claude")

        with patch("llm_relay.orch.executor._CODEX_GH_TOKEN_SCRIPT", str(token_script)):
            execute_cli(cli, "hello")

        # Token script must not appear in any subprocess.run invocation
        for call in mock_run.call_args_list:
            assert call.args[0][0] != str(token_script), \
                f"non-Codex CLI should not invoke token script, but did: {call.args[0]}"
        # And env must be None (no injection)
        assert mock_run.call_args.kwargs.get("env") is None

    @patch("llm_relay.orch.executor.subprocess.run")
    def test_token_script_failure_is_silent_no_injection(self, mock_run, tmp_path):
        """When the token script fails, env stays None — Codex still runs."""
        token_script = tmp_path / "gen.sh"
        token_script.write_text("#!/bin/bash\necho 'boom' >&2\nexit 1\n")
        token_script.chmod(0o755)

        def run_side_effect(*args, **kwargs):
            cmd = args[0]
            if cmd[0] == str(token_script):
                return MagicMock(returncode=1, stdout="", stderr="boom\n")
            return MagicMock(returncode=0, stdout=_CODEX_0179_JSONL, stderr="")
        mock_run.side_effect = run_side_effect

        cli = _make_cli(cli_id="openai-codex", binary_name="codex", path="/usr/bin/codex")
        with patch("llm_relay.orch.executor._CODEX_GH_TOKEN_SCRIPT", str(token_script)):
            result = execute_cli(cli, "hello")

        # Codex still ran (success), but with no GH_TOKEN injected
        codex_call = next(
            c for c in mock_run.call_args_list
            if c.args[0][0] != str(token_script)
        )
        assert codex_call.kwargs.get("env") is None
        assert result.success is True

    @patch("llm_relay.orch.executor.subprocess.run")
    def test_token_is_cached_between_calls(self, mock_run, tmp_path):
        """Two Codex invocations within TTL only call the token script once."""
        token_script = tmp_path / "gen.sh"
        token_script.write_text("#!/bin/bash\necho 'cached-token'\n")
        token_script.chmod(0o755)

        script_calls = {"count": 0}
        def run_side_effect(*args, **kwargs):
            cmd = args[0]
            if cmd[0] == str(token_script):
                script_calls["count"] += 1
                return MagicMock(returncode=0, stdout="cached-token\n", stderr="")
            return MagicMock(returncode=0, stdout=_CODEX_0179_JSONL, stderr="")
        mock_run.side_effect = run_side_effect

        cli = _make_cli(cli_id="openai-codex", binary_name="codex", path="/usr/bin/codex")
        with patch("llm_relay.orch.executor._CODEX_GH_TOKEN_SCRIPT", str(token_script)):
            execute_cli(cli, "first")
            execute_cli(cli, "second")
            execute_cli(cli, "third")

        assert script_calls["count"] == 1, \
            f"token script should only be called once due to caching, was called {script_calls['count']} times"


class TestPromptUtils:
    def test_hash_deterministic(self):
        h1 = prompt_hash("hello")
        h2 = prompt_hash("hello")
        assert h1 == h2
        assert len(h1) == 16

    def test_hash_different(self):
        assert prompt_hash("hello") != prompt_hash("world")

    def test_preview_short(self):
        assert prompt_preview("short") == "short"

    def test_preview_truncated(self):
        long = "x" * 300
        p = prompt_preview(long, max_len=200)
        assert len(p) == 203  # 200 + "..."
        assert p.endswith("...")
