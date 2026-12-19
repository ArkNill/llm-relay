"""Tests for api/display.py — multi-CLI session prompt extraction and process detection."""

from __future__ import annotations

import json
from unittest.mock import MagicMock

from llm_relay.api.display import (
    _extract_prompt_from_cc,
    _extract_prompt_from_codex,
    _extract_prompt_from_gemini,
    _is_cli_process,
    _is_real_user_prompt,
    _parse_codex_session_raw,
    find_claude_pid_by_tty,
    find_cli_pid_by_tty,
    get_last_user_prompt,
    is_cc_process_alive,
    is_cli_process_alive,
)

# ── _is_cli_process ──

class TestIsCliProcess:
    def test_claude(self):
        assert _is_cli_process("claude", "") is True

    def test_codex(self):
        assert _is_cli_process("codex", "") is True

    def test_gemini(self):
        assert _is_cli_process("gemini", "") is True

    def test_unknown(self):
        assert _is_cli_process("bash", "") is False

    def test_cmdline_match(self):
        assert _is_cli_process("node", "/usr/bin/claude --arg") is True
        assert _is_cli_process("node", "/usr/bin/codex app-server") is True

    def test_case_insensitive(self):
        assert _is_cli_process("Claude", "") is True
        assert _is_cli_process("CODEX", "") is True


# ── backward compatibility aliases ──

class TestBackwardCompat:
    def test_find_claude_alias(self):
        assert find_claude_pid_by_tty is find_cli_pid_by_tty

    def test_is_cc_alias(self):
        assert is_cc_process_alive is is_cli_process_alive


# ── _is_real_user_prompt ──

class TestIsRealUserPrompt:
    def test_normal(self):
        assert _is_real_user_prompt("hello world") is True

    def test_empty(self):
        assert _is_real_user_prompt("") is False

    def test_wrapper(self):
        assert _is_real_user_prompt("<task-notification>...") is False
        assert _is_real_user_prompt("<tool_use_error>...") is False

    def test_system_reminder(self):
        assert _is_real_user_prompt("<system-reminder>data</system-reminder>") is False


# ── Claude Code prompt extraction ──

class TestExtractPromptCC:
    def test_basic(self):
        lines = [
            json.dumps({
                "type": "user",
                "timestamp": "2026-04-15T10:00:00Z",
                "message": {"role": "user", "content": "fix the bug"},
            }),
        ]
        result = _extract_prompt_from_cc(lines)
        assert result["text"] == "fix the bug"
        assert result["timestamp"] == "2026-04-15T10:00:00Z"

    def test_skips_assistant(self):
        lines = [
            json.dumps({
                "type": "user",
                "message": {"role": "user", "content": "hello"},
            }),
            json.dumps({
                "type": "assistant",
                "message": {"role": "assistant", "content": "hi"},
            }),
        ]
        result = _extract_prompt_from_cc(lines)
        assert result["text"] == "hello"

    def test_empty(self):
        result = _extract_prompt_from_cc([])
        assert result["text"] == ""
        assert result["timestamp"] is None

    def test_skips_wrapper(self):
        lines = [
            json.dumps({
                "type": "user",
                "message": {"role": "user", "content": "<task-notification>..."},
            }),
        ]
        result = _extract_prompt_from_cc(lines)
        assert result["text"] == ""


# ── Codex prompt extraction ──

class TestExtractPromptCodex:
    def test_basic_type_user(self):
        lines = [
            json.dumps({
                "type": "user",
                "timestamp": "2026-04-14T11:02:32Z",
                "message": {"content": "refactor the module"},
            }),
        ]
        result = _extract_prompt_from_codex(lines)
        assert result["text"] == "refactor the module"

    def test_role_user(self):
        lines = [
            json.dumps({
                "role": "user",
                "created_at": "2026-04-14T12:00:00Z",
                "content": "run tests",
            }),
        ]
        result = _extract_prompt_from_codex(lines)
        assert result["text"] == "run tests"
        assert result["timestamp"] == "2026-04-14T12:00:00Z"

    def test_text_field(self):
        lines = [
            json.dumps({
                "type": "user",
                "text": "deploy to staging",
            }),
        ]
        result = _extract_prompt_from_codex(lines)
        assert result["text"] == "deploy to staging"

    def test_empty(self):
        result = _extract_prompt_from_codex([])
        assert result["text"] == ""

    def test_response_item_user_message(self):
        lines = [
            json.dumps({
                "timestamp": "2026-12-19T08:00:00Z",
                "type": "response_item",
                "payload": {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "audit codex zones"}],
                },
            }),
        ]
        result = _extract_prompt_from_codex(lines)
        assert result["text"] == "audit codex zones"
        assert result["timestamp"] == "2026-12-19T08:00:00Z"

    def test_event_msg_user_message(self):
        lines = [
            json.dumps({
                "timestamp": "2026-12-19T08:01:00Z",
                "type": "event_msg",
                "payload": {
                    "type": "user_message",
                    "message": "check rate limits",
                },
            }),
        ]
        result = _extract_prompt_from_codex(lines)
        assert result["text"] == "check rate limits"
        assert result["timestamp"] == "2026-12-19T08:01:00Z"


# ── Codex raw session parsing ──

class TestParseCodexSessionRaw:
    def test_token_count_metrics(self, tmp_path):
        session_file = tmp_path / "rollout-live.jsonl"
        session_file.write_text(
            "\n".join([
                json.dumps({
                    "timestamp": "2026-04-24T00:00:00Z",
                    "type": "response_item",
                    "payload": {
                        "role": "user",
                        "content": [{"text": "first prompt"}],
                    },
                }),
                json.dumps({
                    "timestamp": "2026-04-24T00:00:01Z",
                    "type": "event_msg",
                    "payload": {
                        "type": "token_count",
                        "info": {
                            "total_token_usage": {
                                "input_tokens": 1000,
                                "cached_input_tokens": 200,
                                "output_tokens": 50,
                                "total_tokens": 1050,
                            },
                            "last_token_usage": {
                                "input_tokens": 1000,
                                "cached_input_tokens": 200,
                                "output_tokens": 50,
                                "total_tokens": 1050,
                            },
                            "model_context_window": 258400,
                        },
                    },
                }),
                json.dumps({
                    "timestamp": "2026-04-24T00:00:02Z",
                    "type": "event_msg",
                    "payload": {
                        "type": "token_count",
                        "info": {
                            "total_token_usage": {
                                "input_tokens": 4500,
                                "cached_input_tokens": 900,
                                "output_tokens": 150,
                                "total_tokens": 4650,
                            },
                            "last_token_usage": {
                                "input_tokens": 2500,
                                "cached_input_tokens": 700,
                                "output_tokens": 100,
                                "total_tokens": 2600,
                            },
                            "model_context_window": 258400,
                        },
                    },
                }),
            ]) + "\n"
        )

        result = _parse_codex_session_raw(session_file)
        assert result["user_turns"] == 1
        assert result["last_user_text"] == "first prompt"
        assert result["current_ctx"] == 2500
        assert result["peak_ctx"] == 2500
        assert result["recent_peak"] == 2500
        # cumul = sum of per-request (input + output) from last_token_usage
        assert result["cumul_unique"] == (1000 + 50) + (2500 + 100)
        assert result["model_window"] == 258400
        assert result["rate_limits"] is None

    def test_token_count_rate_limits_extracted(self, tmp_path):
        from llm_relay.api._zones import _extract_codex_token_metrics

        rate_limits = {
            "primary": {"used_percent": 12.5, "window_minutes": 300, "resets_at": 1790000000},
            "secondary": {"used_percent": 40.0, "window_minutes": 10080, "resets_at": 1790500000},
            "credits": {"has_credits": False, "unlimited": False},
            "plan_type": "pro",
        }
        session_file = tmp_path / "rollout-rate-limits.jsonl"
        session_file.write_text(
            "\n".join([
                json.dumps({
                    "timestamp": "2026-12-19T08:00:00Z",
                    "type": "response_item",
                    "payload": {"role": "user", "content": [{"text": "check quota"}]},
                }),
                json.dumps({
                    "timestamp": "2026-12-19T08:00:01Z",
                    "type": "event_msg",
                    "payload": {
                        "type": "token_count",
                        "info": None,
                        "rate_limits": {"primary": {"used_percent": 5.0}},
                    },
                }),
                json.dumps({
                    "timestamp": "2026-12-19T08:00:02Z",
                    "type": "event_msg",
                    "payload": {
                        "type": "token_count",
                        "info": {
                            "total_token_usage": {
                                "input_tokens": 2000,
                                "cached_input_tokens": 500,
                                "output_tokens": 100,
                                "total_tokens": 2100,
                            },
                            "last_token_usage": {
                                "input_tokens": 2000,
                                "cached_input_tokens": 500,
                                "output_tokens": 100,
                                "total_tokens": 2100,
                            },
                            "model_context_window": 272000,
                        },
                        "rate_limits": rate_limits,
                    },
                }),
            ]) + "\n"
        )

        # Direct extractor handles info=None with rate_limits
        null_info_metrics = _extract_codex_token_metrics(
            {"type": "token_count", "info": None, "rate_limits": {"primary": {"used_percent": 5.0}}},
            [],
        )
        assert null_info_metrics == {"rate_limits": {"primary": {"used_percent": 5.0}}}

        # Direct extractor omits rate_limits when absent (non-breaking optional field)
        no_rl_metrics = _extract_codex_token_metrics(
            {"type": "token_count", "info": {"model_context_window": 272000}},
            [],
        )
        assert "rate_limits" not in no_rl_metrics
        assert no_rl_metrics["model_window"] == 272000

        # Raw session parser exposes latest rate_limits
        result = _parse_codex_session_raw(session_file)
        assert result["model_window"] == 272000
        assert result["rate_limits"] == rate_limits


# ── Gemini prompt extraction ──

class TestExtractPromptGemini:
    def test_json_array(self):
        content = json.dumps([
            {"type": "user", "message": "hello gemini", "timestamp": "2026-04-13T06:32:26Z"},
            {"type": "gemini", "message": "hi there"},
        ])
        result = _extract_prompt_from_gemini(content)
        assert result["text"] == "hello gemini"

    def test_jsonl(self):
        lines = [
            json.dumps({"type": "user", "text": "search for patterns"}),
            json.dumps({"type": "assistant", "text": "found 3 matches"}),
        ]
        content = "\n".join(lines)
        result = _extract_prompt_from_gemini(content)
        assert result["text"] == "search for patterns"

    def test_empty(self):
        result = _extract_prompt_from_gemini("")
        assert result["text"] == ""

    def test_role_user(self):
        content = json.dumps([
            {"role": "user", "content": "explain this code", "createdAt": "2026-04-13T07:00:00Z"},
        ])
        result = _extract_prompt_from_gemini(content)
        assert result["text"] == "explain this code"
        assert result["timestamp"] == "2026-04-13T07:00:00Z"


# ── get_last_user_prompt with file system ──

class TestGetLastUserPrompt:
    def test_empty_session_id(self):
        result = get_last_user_prompt("")
        assert result["text"] == ""

    def test_cc_session_file(self, tmp_path):
        # Create a CC-style session directory
        project_dir = tmp_path / "project1"
        project_dir.mkdir()
        session_file = project_dir / "test-session-123.jsonl"
        session_file.write_text(
            json.dumps({
                "type": "user",
                "timestamp": "2026-04-15T10:00:00Z",
                "message": {"role": "user", "content": "CC prompt"},
            }) + "\n",
        )
        result = get_last_user_prompt("test-session-123", projects_dir=tmp_path)
        assert result["text"] == "CC prompt"

    def test_codex_session_file(self, tmp_path):
        # Simulate Codex-style path with .codex in the name
        codex_dir = tmp_path / ".codex" / "sessions" / "2026" / "04"
        codex_dir.mkdir(parents=True)
        session_file = codex_dir / "rollout-codex-session-456.jsonl"
        session_file.write_text(
            json.dumps({
                "type": "user",
                "timestamp": "2026-04-14T11:00:00Z",
                "message": {"content": "Codex prompt"},
            }) + "\n",
        )
        # Point to the .codex/sessions dir
        result = get_last_user_prompt(
            "rollout-codex-session-456",
            projects_dir=codex_dir,
        )
        # Direct file match — since codex_dir path contains .codex
        assert result["text"] == "Codex prompt"

    def test_codex_non_dot_rollout_session_file(self, tmp_path, monkeypatch):
        """Custom non-dot CODEX_HOME rollout-*.jsonl paths must be recognized as Codex."""
        monkeypatch.delenv("LLM_RELAY_CODEX_HOME", raising=False)
        monkeypatch.delenv("CCPULSE_CODEX_HOME", raising=False)
        monkeypatch.delenv("CODEX_HOME", raising=False)

        codex_dir = tmp_path / "isolated_codex" / "sessions" / "2026" / "12" / "19"
        codex_dir.mkdir(parents=True)
        session_file = codex_dir / "rollout-2026-12-19T08-00-00-abc.jsonl"
        session_file.write_text(
            json.dumps({
                "timestamp": "2026-12-19T08:00:00Z",
                "type": "response_item",
                "payload": {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "Non-dot rollout prompt"}],
                },
            }) + "\n",
        )
        result = get_last_user_prompt(
            "rollout-2026-12-19T08-00-00-abc",
            projects_dir=tmp_path / "isolated_codex" / "sessions",
        )
        assert result["text"] == "Non-dot rollout prompt"
        assert result["timestamp"] == "2026-12-19T08:00:00Z"

    def test_codex_home_env_discovery_for_prompt(self, tmp_path, monkeypatch):
        """get_last_user_prompt discovers sessions via CODEX_HOME without projects_dir."""
        codex_home = tmp_path / "my_codex_home"
        day_dir = codex_home / "sessions" / "2026" / "12" / "19"
        day_dir.mkdir(parents=True)
        session_file = day_dir / "rollout-2026-12-19T09-00-00-env.jsonl"
        session_file.write_text(
            json.dumps({
                "type": "user",
                "timestamp": "2026-12-19T09:00:00Z",
                "message": {"content": "Prompt via CODEX_HOME"},
            }) + "\n",
        )

        monkeypatch.delenv("LLM_RELAY_CODEX_HOME", raising=False)
        monkeypatch.delenv("CCPULSE_CODEX_HOME", raising=False)
        monkeypatch.setenv("CODEX_HOME", str(codex_home))
        # Isolate from user's real ~/.claude / ~/.gemini dirs
        monkeypatch.setenv("LLM_RELAY_CLAUDE_PROJECTS_DIR", str(tmp_path / "no_claude"))
        monkeypatch.setenv("LLM_RELAY_GEMINI_HOME", str(tmp_path / "no_gemini"))
        monkeypatch.setattr("llm_relay.api.display.find_projects_dir", lambda: tmp_path / "no_stock")

        result = get_last_user_prompt("rollout-2026-12-19T09-00-00-env")
        assert result["text"] == "Prompt via CODEX_HOME"

    def test_nonexistent_session(self, tmp_path):
        result = get_last_user_prompt("nonexistent-id", projects_dir=tmp_path)
        assert result["text"] == ""


# ── is_cli_process_alive ──

class TestIsCliProcessAlive:
    def test_none_pid(self):
        assert is_cli_process_alive(None) is False

    def test_zero_pid(self):
        assert is_cli_process_alive(0) is False

    def test_negative_pid(self):
        assert is_cli_process_alive(-1) is False

    def test_nonexistent_pid(self):
        assert is_cli_process_alive(999999999) is False


# ── find_cli_pid_by_tty ──

class TestFindCliPidByTty:
    def test_none_tty(self):
        assert find_cli_pid_by_tty(None) is None

    def test_empty_tty(self):
        assert find_cli_pid_by_tty("") is None

    def test_dev_only(self):
        assert find_cli_pid_by_tty("/dev/") is None


# ── collect_owned_cc_pids ──

class TestCollectOwnedCcPids:
    def test_empty_terminals(self):
        from llm_relay.api.display import collect_owned_cc_pids
        assert collect_owned_cc_pids({}) == set()

    def test_skips_terminals_without_cc_pid(self):
        from llm_relay.api.display import collect_owned_cc_pids
        terms = {"sid": {"tty": "/dev/pts/1"}}
        assert collect_owned_cc_pids(terms) == set()

    def test_includes_only_alive_pids(self, monkeypatch):
        import llm_relay.api.display as disp
        monkeypatch.setattr(disp, "is_cc_process_alive", lambda pid: pid == 1000)
        terms = {
            "alive-sid": {"cc_pid": 1000, "tty": "/dev/pts/1"},
            "dead-sid":  {"cc_pid": 2000, "tty": "/dev/pts/2"},
        }
        assert disp.collect_owned_cc_pids(terms) == {1000}


# ── check_cc_session_alive ──

class TestCheckCcSessionAlive:
    def test_empty_term_returns_false(self):
        from llm_relay.api.display import check_cc_session_alive
        assert check_cc_session_alive({}, 100.0, set(), 200.0) is False

    def test_alive_pid_wins(self, monkeypatch):
        import llm_relay.api.display as disp
        monkeypatch.setattr(disp, "is_cc_process_alive", lambda pid: pid == 1000)
        term = {"cc_pid": 1000, "tty": "/dev/pts/1"}
        assert disp.check_cc_session_alive(term, 100.0, set(), 200.0) is True

    def test_tty_fallback_when_pid_dead(self, monkeypatch):
        import llm_relay.api.display as disp
        monkeypatch.setattr(disp, "is_cc_process_alive", lambda pid: False)
        monkeypatch.setattr(disp, "find_claude_pid_by_tty", lambda tty: 9999)
        term = {"cc_pid": 1000, "tty": "/dev/pts/1"}
        assert disp.check_cc_session_alive(term, 195.0, set(), 200.0) is True

    def test_tty_fallback_rejects_owned_pid(self, monkeypatch):
        """A dead session must not resurrect via TTY when that PID belongs
        to another live registered session."""
        import llm_relay.api.display as disp
        monkeypatch.setattr(disp, "is_cc_process_alive", lambda pid: False)
        monkeypatch.setattr(disp, "find_claude_pid_by_tty", lambda tty: 8000)
        term = {"cc_pid": 7000, "tty": "/dev/pts/1"}
        assert disp.check_cc_session_alive(term, 195.0, {8000}, 200.0) is False

    def test_tty_fallback_skipped_for_stale_last_ts(self, monkeypatch):
        import llm_relay.api.display as disp
        monkeypatch.setattr(disp, "is_cc_process_alive", lambda pid: False)
        monkeypatch.setattr(disp, "find_claude_pid_by_tty", lambda tty: 9999)
        term = {"cc_pid": 1000, "tty": "/dev/pts/1"}
        # last_ts is 1200s old — well past default 600s window
        assert disp.check_cc_session_alive(term, 100.0, set(), 1300.0) is False


# ── _collect_open_session_path_pids ──

class TestCollectOpenSessionPaths:
    def _make_proc_with_fd(self, tmp_path, pid, target_path):
        """Build a fake /proc/<pid>/fd/<n> -> target_path symlink layout."""
        import os
        proc_dir = tmp_path / "proc"
        fd_dir = proc_dir / str(pid) / "fd"
        fd_dir.mkdir(parents=True)
        os.symlink(str(target_path), str(fd_dir / "5"))
        return proc_dir

    def test_finds_jsonl_fd(self, tmp_path):
        from llm_relay.api.display import _collect_open_session_path_pids
        target = tmp_path / "session.jsonl"
        target.write_text("")
        proc_dir = self._make_proc_with_fd(tmp_path, 12345, target)
        paths = _collect_open_session_path_pids(proc_dir)
        assert str(target.resolve()) in paths

    def test_ignores_non_session_files(self, tmp_path):
        from llm_relay.api.display import _collect_open_session_path_pids
        target = tmp_path / "log.txt"
        target.write_text("")
        proc_dir = self._make_proc_with_fd(tmp_path, 12345, target)
        paths = _collect_open_session_path_pids(proc_dir)
        assert str(target.resolve()) not in paths

    def test_skips_non_pid_entries(self, tmp_path):
        from llm_relay.api.display import _collect_open_session_path_pids
        proc_dir = tmp_path / "proc"
        (proc_dir / "self").mkdir(parents=True)
        (proc_dir / "stat").write_text("")
        # Should not raise
        assert _collect_open_session_path_pids(proc_dir) == {}

    def test_finds_json_fd(self, tmp_path):
        from llm_relay.api.display import _collect_open_session_path_pids
        target = tmp_path / "gemini-chat.json"
        target.write_text("")
        proc_dir = self._make_proc_with_fd(tmp_path, 12345, target)
        paths = _collect_open_session_path_pids(proc_dir)
        assert str(target.resolve()) in paths


# ── discover_external_cli_sessions alive filter ──

class TestDiscoverExternalAliveFilter:
    def _make_provider(self, provider_id, sessions):
        """Build a minimal mock provider that returns the given SessionFile list."""
        provider = MagicMock()
        provider.provider_id = provider_id
        provider.display_name = provider_id
        provider.discover_sessions = MagicMock(return_value=sessions)
        return provider

    def _make_session_file(self, tmp_path, name, content):
        path = tmp_path / name
        path.write_text(content)
        sf = MagicMock()
        sf.path = path
        sf.session_id = name.replace(".jsonl", "")
        sf.mtime = path.stat().st_mtime
        return sf

    def test_dead_session_filtered_by_default(self, tmp_path, monkeypatch):
        """A Codex session whose file is NOT held open by any process should be
        filtered out unless include_dead=True."""
        import llm_relay.api.display as disp
        # One Codex session with at least one user turn
        codex_jsonl = (
            '{"type":"response_item","timestamp":"2026-04-16T13:00:00Z",'
            '"payload":{"role":"user","content":[{"text":"hi"}]}}\n'
        )
        sf = self._make_session_file(tmp_path, "rollout-dead.jsonl", codex_jsonl)
        provider = self._make_provider("openai-codex", [sf])
        monkeypatch.setattr(disp, "_collect_open_session_path_pids", lambda *a, **kw: {})
        monkeypatch.setattr(
            "llm_relay.providers.get_all_providers", lambda: [provider], raising=False,
        )

        results = disp.discover_external_cli_sessions(window_hours=24)
        assert results == []

    def test_dead_session_included_when_flag_set(self, tmp_path, monkeypatch):
        import llm_relay.api.display as disp
        codex_jsonl = (
            '{"type":"response_item","timestamp":"2026-04-16T13:00:00Z",'
            '"payload":{"role":"user","content":[{"text":"hi"}]}}\n'
        )
        sf = self._make_session_file(tmp_path, "rollout-dead.jsonl", codex_jsonl)
        provider = self._make_provider("openai-codex", [sf])
        monkeypatch.setattr(disp, "_collect_open_session_path_pids", lambda *a, **kw: {})
        monkeypatch.setattr(
            "llm_relay.providers.get_all_providers", lambda: [provider], raising=False,
        )

        results = disp.discover_external_cli_sessions(window_hours=24, include_dead=True)
        assert len(results) == 1
        assert results[0]["alive"] is False

    def test_alive_session_when_fd_open(self, tmp_path, monkeypatch):
        import llm_relay.api.display as disp
        codex_jsonl = (
            '{"type":"response_item","timestamp":"2026-04-16T13:00:00Z",'
            '"payload":{"role":"user","content":[{"text":"hi"}]}}\n'
        )
        sf = self._make_session_file(tmp_path, "rollout-live.jsonl", codex_jsonl)
        provider = self._make_provider("openai-codex", [sf])
        monkeypatch.setattr(
            disp, "_collect_open_session_path_pids",
            lambda *a, **kw: {str(sf.path.resolve()): 12345},
        )
        monkeypatch.setattr(
            "llm_relay.providers.get_all_providers", lambda: [provider], raising=False,
        )

        results = disp.discover_external_cli_sessions(window_hours=24)
        assert len(results) == 1
        assert results[0]["alive"] is True
        assert results[0]["provider"] == "openai-codex"

    def test_codex_zone_uses_current_ctx_not_cumul_unique(self, tmp_path, monkeypatch):
        """Zone classification must use current_ctx, not cumul_unique."""
        import llm_relay.api.display as disp

        codex_jsonl = (
            '{"type":"response_item","timestamp":"2026-04-16T13:00:00Z",'
            '"payload":{"role":"user","content":[{"text":"hi"}]}}\n'
            '{"type":"event_msg","timestamp":"2026-04-16T13:00:01Z","payload":{"type":"token_count","info":'
            '{"total_token_usage":{"input_tokens":700000,"cached_input_tokens":640000,"output_tokens":5000,"total_tokens":705000},'
            '"last_token_usage":{"input_tokens":80000,"cached_input_tokens":75000,"output_tokens":120,"total_tokens":80120},'
            '"model_context_window":760000}}}\n'
        )
        sf = self._make_session_file(tmp_path, "rollout-cumul.jsonl", codex_jsonl)
        provider = self._make_provider("openai-codex", [sf])
        monkeypatch.setenv("CODEX_TOKEN_DISPLAY_CEILING", "684000")
        monkeypatch.setenv("CODEX_TOKEN_ZONE_CEILING", "760000")
        monkeypatch.setattr(
            disp, "_collect_open_session_path_pids",
            lambda *a, **kw: {str(sf.path.resolve()): 12345},
        )
        monkeypatch.setattr(
            "llm_relay.providers.get_all_providers", lambda: [provider], raising=False,
        )

        results = disp.discover_external_cli_sessions(window_hours=24)
        assert len(results) == 1
        assert results[0]["ceiling"] == 684000
        assert results[0]["current_ctx"] == 80000
        # cumul from last_token_usage (input + output per request)
        assert results[0]["cumul_unique"] == 80000 + 120
        assert results[0]["zone"] == "green"
        assert results[0]["zone_a"] == "green"
        assert results[0]["zone_b"] == "green"

    def test_codex_default_ceiling_is_272k_when_model_window_absent(self, tmp_path, monkeypatch):
        """Without env overrides or model_context_window, display & zone ceilings default to 272K."""
        import llm_relay.api.display as disp

        codex_jsonl = (
            '{"type":"response_item","timestamp":"2026-12-19T08:00:00Z",'
            '"payload":{"role":"user","content":[{"text":"hi"}]}}\n'
            '{"type":"event_msg","timestamp":"2026-12-19T08:00:01Z","payload":{"type":"token_count","info":'
            '{"total_token_usage":{"input_tokens":300000,"cached_input_tokens":250000,"output_tokens":5000,'
            '"total_tokens":305000},'
            '"last_token_usage":{"input_tokens":80000,"cached_input_tokens":75000,"output_tokens":120,'
            '"total_tokens":80120}}}}\n'
        )
        sf = self._make_session_file(tmp_path, "rollout-default.jsonl", codex_jsonl)
        provider = self._make_provider("openai-codex", [sf])
        monkeypatch.delenv("CODEX_TOKEN_DISPLAY_CEILING", raising=False)
        monkeypatch.delenv("CODEX_TOKEN_ZONE_CEILING", raising=False)
        monkeypatch.delenv("CODEX_TOKEN_A_YELLOW", raising=False)
        monkeypatch.delenv("CODEX_TOKEN_A_ORANGE", raising=False)
        monkeypatch.delenv("CODEX_TOKEN_A_RED", raising=False)
        monkeypatch.delenv("CODEX_TOKEN_A_HARD", raising=False)
        monkeypatch.setattr(
            disp, "_collect_open_session_path_pids",
            lambda *a, **kw: {str(sf.path.resolve()): 12345},
        )
        monkeypatch.setattr(
            "llm_relay.providers.get_all_providers", lambda: [provider], raising=False,
        )

        results = disp.discover_external_cli_sessions(window_hours=24)
        assert len(results) == 1
        assert results[0]["ceiling"] == 272000
        assert results[0]["official_context_window"] == 272000
        assert results[0]["model_window"] == 0
        # current_ctx=80K -> 29% of 272K -> green for both zones
        assert results[0]["zone"] == "green"
        assert results[0]["zone_a"] == "green"
        assert results[0]["zone_b"] == "green"

    def test_codex_dynamic_model_window_258k(self, tmp_path, monkeypatch):
        """Zone ceiling and thresholds dynamically track model_context_window (258.4K)."""
        import llm_relay.api.display as disp

        # current_ctx=206K, model_window=258.4K -> 79.7% -> orange (both Zone A and Zone B)
        codex_jsonl = (
            '{"type":"response_item","timestamp":"2026-12-19T08:00:00Z",'
            '"payload":{"role":"user","content":[{"text":"check"}]}}\n'
            '{"type":"event_msg","timestamp":"2026-12-19T08:00:01Z","payload":{"type":"token_count","info":'
            '{"total_token_usage":{"input_tokens":600000,"cached_input_tokens":400000,"output_tokens":8000,'
            '"total_tokens":608000},'
            '"last_token_usage":{"input_tokens":206000,"cached_input_tokens":180000,"output_tokens":500,'
            '"total_tokens":206500},'
            '"model_context_window":258400}}}\n'
        )
        sf = self._make_session_file(tmp_path, "rollout-258k.jsonl", codex_jsonl)
        provider = self._make_provider("openai-codex", [sf])
        monkeypatch.delenv("CODEX_TOKEN_DISPLAY_CEILING", raising=False)
        monkeypatch.delenv("CODEX_TOKEN_ZONE_CEILING", raising=False)
        monkeypatch.delenv("CODEX_TOKEN_A_YELLOW", raising=False)
        monkeypatch.delenv("CODEX_TOKEN_A_ORANGE", raising=False)
        monkeypatch.delenv("CODEX_TOKEN_A_RED", raising=False)
        monkeypatch.delenv("CODEX_TOKEN_A_HARD", raising=False)
        monkeypatch.setattr(
            disp, "_collect_open_session_path_pids",
            lambda *a, **kw: {str(sf.path.resolve()): 12345},
        )
        monkeypatch.setattr(
            "llm_relay.providers.get_all_providers", lambda: [provider], raising=False,
        )

        results = disp.discover_external_cli_sessions(window_hours=24)
        assert len(results) == 1
        assert results[0]["ceiling"] == 258400
        assert results[0]["model_window"] == 258400
        assert results[0]["current_ctx"] == 206000
        # 206K / 258.4K = 79.7% -> orange (>= 70%, < 90%)
        assert results[0]["zone_a"] == "orange"
        assert results[0]["zone_b"] == "orange"
        assert results[0]["zone"] == "orange"

    def test_codex_dynamic_model_window_872k_avoids_false_red(self, tmp_path, monkeypatch):
        """An 872K session at 245K tokens must stay green (not falsely trigger red at 245K)."""
        import llm_relay.api.display as disp

        rate_limits = {
            "primary": {"used_percent": 15.0, "window_minutes": 300, "resets_at": 1790000000},
            "secondary": {"used_percent": 32.0, "window_minutes": 10080, "resets_at": 1790500000},
        }
        codex_jsonl = (
            json.dumps({
                "type": "response_item",
                "timestamp": "2026-12-19T08:00:00Z",
                "payload": {"role": "user", "content": [{"text": "large window"}]},
            }) + "\n"
            + json.dumps({
                "type": "event_msg",
                "timestamp": "2026-12-19T08:00:01Z",
                "payload": {
                    "type": "token_count",
                    "info": {
                        "total_token_usage": {
                            "input_tokens": 245000,
                            "cached_input_tokens": 200000,
                            "output_tokens": 500,
                            "total_tokens": 245500,
                        },
                        "last_token_usage": {
                            "input_tokens": 245000,
                            "cached_input_tokens": 200000,
                            "output_tokens": 500,
                            "total_tokens": 245500,
                        },
                        "model_context_window": 872000,
                    },
                    "rate_limits": rate_limits,
                },
            }) + "\n"
        )
        sf = self._make_session_file(tmp_path, "rollout-872k.jsonl", codex_jsonl)
        provider = self._make_provider("openai-codex", [sf])
        monkeypatch.delenv("CODEX_TOKEN_DISPLAY_CEILING", raising=False)
        monkeypatch.delenv("CODEX_TOKEN_ZONE_CEILING", raising=False)
        monkeypatch.delenv("CODEX_TOKEN_A_YELLOW", raising=False)
        monkeypatch.delenv("CODEX_TOKEN_A_ORANGE", raising=False)
        monkeypatch.delenv("CODEX_TOKEN_A_RED", raising=False)
        monkeypatch.delenv("CODEX_TOKEN_A_HARD", raising=False)
        monkeypatch.setattr(
            disp, "_collect_open_session_path_pids",
            lambda *a, **kw: {str(sf.path.resolve()): 12345},
        )
        monkeypatch.setattr(
            "llm_relay.providers.get_all_providers", lambda: [provider], raising=False,
        )

        results = disp.discover_external_cli_sessions(window_hours=24)
        assert len(results) == 1
        assert results[0]["ceiling"] == 872000
        assert results[0]["model_window"] == 872000
        assert results[0]["current_ctx"] == 245000
        assert results[0]["zone_a"] == "green"
        assert results[0]["zone_b"] == "green"
        assert results[0]["zone"] == "green"
        assert results[0]["rate_limits"] == rate_limits

        # At 90% of 872K (784,800), both Zone A and Zone B trigger red
        bundle_red = disp._codex_compute_zone_bundle(784800, 784800, model_window=872000)
        assert bundle_red["zone_a"] == "red"
        assert bundle_red["zone_b"] == "red"
        assert bundle_red["zone"] == "red"

    def test_codex_zone_a_boundary_transitions(self, monkeypatch):
        """Zone A defaults scale to 50/70/90/100% of ceiling (272K fallback: 136K/190.4K/244.8K/272K)."""
        import llm_relay.api.display as disp

        monkeypatch.delenv("CODEX_TOKEN_A_YELLOW", raising=False)
        monkeypatch.delenv("CODEX_TOKEN_A_ORANGE", raising=False)
        monkeypatch.delenv("CODEX_TOKEN_A_RED", raising=False)
        monkeypatch.delenv("CODEX_TOKEN_A_HARD", raising=False)

        # Default 272K fallback
        assert disp._codex_classify_absolute(135999)[0] == "green"
        assert disp._codex_classify_absolute(136000)[0] == "yellow"
        assert disp._codex_classify_absolute(190399)[0] == "yellow"
        assert disp._codex_classify_absolute(190400)[0] == "orange"
        assert disp._codex_classify_absolute(244799)[0] == "orange"
        assert disp._codex_classify_absolute(244800)[0] == "red"
        assert disp._codex_classify_absolute(271999)[0] == "red"
        assert disp._codex_classify_absolute(272000)[0] == "hard"

        # Proportional 258,400 ceiling: 129,200 / 180,880 / 232,560 / 258,400
        assert disp._codex_classify_absolute(129199, ceiling=258400)[0] == "green"
        assert disp._codex_classify_absolute(129200, ceiling=258400)[0] == "yellow"
        assert disp._codex_classify_absolute(180880, ceiling=258400)[0] == "orange"
        assert disp._codex_classify_absolute(232560, ceiling=258400)[0] == "red"
        assert disp._codex_classify_absolute(258400, ceiling=258400)[0] == "hard"

        # Proportional 872,000 ceiling: 436,000 / 610,400 / 784,800 / 872,000
        assert disp._codex_classify_absolute(245000, ceiling=872000)[0] == "green"
        assert disp._codex_classify_absolute(436000, ceiling=872000)[0] == "yellow"
        assert disp._codex_classify_absolute(610400, ceiling=872000)[0] == "orange"
        assert disp._codex_classify_absolute(784800, ceiling=872000)[0] == "red"
        assert disp._codex_classify_absolute(872000, ceiling=872000)[0] == "hard"

        # Explicit CODEX_TOKEN_A_* env vars override proportional defaults
        monkeypatch.setenv("CODEX_TOKEN_A_RED", "200000")
        assert disp._codex_classify_absolute(200000, ceiling=872000)[0] == "red"

    def test_codex_ceiling_precedence(self, monkeypatch):
        """Env override > positive model_window > 272K default."""
        import llm_relay.api.display as disp

        monkeypatch.delenv("CODEX_TOKEN_DISPLAY_CEILING", raising=False)
        monkeypatch.delenv("CODEX_TOKEN_ZONE_CEILING", raising=False)

        assert disp._codex_display_ceiling() == 272000
        assert disp._codex_display_ceiling(0) == 272000
        assert disp._codex_display_ceiling(-100) == 272000
        assert disp._codex_display_ceiling(258400) == 258400
        assert disp._codex_display_ceiling(872000) == 872000

        assert disp._codex_zone_ceiling() == 272000
        assert disp._codex_zone_ceiling(0) == 272000
        assert disp._codex_zone_ceiling(872000) == 872000

        monkeypatch.setenv("CODEX_TOKEN_DISPLAY_CEILING", "300000")
        monkeypatch.setenv("CODEX_TOKEN_ZONE_CEILING", "320000")
        assert disp._codex_display_ceiling(872000) == 300000
        assert disp._codex_zone_ceiling(872000) == 320000

    def test_codex_zone_b_message_shows_actual_ratio(self, monkeypatch):
        """Zone B messages must show the actual current ratio, not a fixed label."""
        import llm_relay.api.display as disp

        monkeypatch.delenv("CODEX_TOKEN_ZONE_CEILING", raising=False)

        ceiling = 272000
        tokens = 150000  # 55.1%
        result = disp._codex_classify_ratio(tokens, ceiling)
        assert result[0] == "yellow"
        msg = result[3]
        assert "55%" in msg
        assert "150K" in msg
        assert "272K" in msg

        # 75% test
        tokens_orange = 204000  # 75%
        result_orange = disp._codex_classify_ratio(tokens_orange, ceiling)
        assert result_orange[0] == "orange"
        msg_orange = result_orange[3]
        assert "75%" in msg_orange
        assert "204K" in msg_orange


# ── CODEX_HOME discovery ──


class TestCodexHomeDiscovery:
    def test_find_codex_home_precedence(self, tmp_path, monkeypatch):
        from pathlib import Path

        from llm_relay.providers.openai_codex import _find_codex_home

        p_relay = tmp_path / "relay_codex"
        p_ccpulse = tmp_path / "ccpulse_codex"
        p_codex = tmp_path / "std_codex"

        monkeypatch.delenv("LLM_RELAY_CODEX_HOME", raising=False)
        monkeypatch.delenv("CCPULSE_CODEX_HOME", raising=False)
        monkeypatch.delenv("CODEX_HOME", raising=False)
        assert _find_codex_home() == Path.home() / ".codex"

        monkeypatch.setenv("CODEX_HOME", str(p_codex))
        assert _find_codex_home() == p_codex

        monkeypatch.setenv("CCPULSE_CODEX_HOME", str(p_ccpulse))
        assert _find_codex_home() == p_ccpulse

        monkeypatch.setenv("LLM_RELAY_CODEX_HOME", str(p_relay))
        assert _find_codex_home() == p_relay

    def test_provider_discovers_sessions_under_codex_home(self, tmp_path, monkeypatch):
        from llm_relay.providers.openai_codex import OpenAICodexProvider

        codex_home = tmp_path / "custom_codex_home"
        day_dir = codex_home / "sessions" / "2026" / "12" / "19"
        day_dir.mkdir(parents=True)
        rollout = day_dir / "rollout-2026-12-19T08-00-00-test.jsonl"
        rollout.write_text('{"type":"user","content":"hello"}\n')

        monkeypatch.delenv("LLM_RELAY_CODEX_HOME", raising=False)
        monkeypatch.delenv("CCPULSE_CODEX_HOME", raising=False)
        monkeypatch.setenv("CODEX_HOME", str(codex_home))

        provider = OpenAICodexProvider()
        assert provider.detect() is True
        found = provider.discover_sessions()
        assert len(found) == 1
        assert found[0].path == rollout
        assert found[0].session_id == "rollout-2026-12-19T08-00-00-test"

    def test_display_get_projects_dirs_honors_codex_home(self, tmp_path, monkeypatch):
        from llm_relay.api.display import _get_projects_dirs

        codex_home = tmp_path / "env_codex_home"
        codex_sessions = codex_home / "sessions"
        codex_sessions.mkdir(parents=True)

        monkeypatch.delenv("LLM_RELAY_CODEX_HOME", raising=False)
        monkeypatch.delenv("CCPULSE_CODEX_HOME", raising=False)
        monkeypatch.setenv("CODEX_HOME", str(codex_home))

        dirs = _get_projects_dirs()
        assert codex_sessions in dirs
