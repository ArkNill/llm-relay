"""Local-only OpenAI Codex CLI rollout JSONL collector -- isolated from the Claude Code proxy path.

Reads rollout JSONL transcripts written by Codex CLI under ``sessions/**/rollout-*.jsonl``
and records steps, session metadata, and rate-limit quota snapshots in the shared
``provider_*`` tables (``provider_transcript_steps``, ``provider_transcript_sessions``,
``provider_quota``). Never opens Codex's own SQLite databases or auth files, and never
touches the Claude Code proxy tables (``requests``, ``conversation_turns``).
"""

PROVIDER = "openai-codex"
