"""Token-based zone classification (Claude Code + Codex dual-scale A/B).

Provides threshold classification for live context tokens across two scales:
  A) Absolute thresholds — env LLM_TOKEN_A_YELLOW/ORANGE/RED/HARD (CC) or CODEX_TOKEN_A_* (Codex)
  B) Ratio-of-ceiling    — env LLM_TOKEN_CEILING / CODEX_TOKEN_ZONE_CEILING (50/70/90/100%)

Overall zone = worst of A and B (max). For Claude Code, LLM_TOKEN_ZONE_B=off
takes scale B out of that judgment so the zone follows scale A alone.
Also contains token metric utilities shared by session parsers.
"""

from __future__ import annotations

import os
from typing import Optional

from llm_relay.i18n import t

# ── Zone ordering (shared by CC + Codex) ──

_ZONE_ORDER = {"green": 0, "yellow": 1, "orange": 2, "red": 3, "hard": 4}


# ── Claude Code zone classification ──

# Cached at module load — avoids repeated os.getenv in hot path.
# Zone A defaults aligned with Zone B ratios of the 1M model window:
#   Yellow 500K (50%) / Orange 700K (70%) / Red 900K (90%) / Hard 1M (100%).
# Rationale: Claude Code on Opus 4.7 [1m] supports a 1M context window.
# Client-side auto-compact triggers around 95% (~950K), not the 650-670K
# observed in a single 5/13 session — that observation has not reproduced
# on subsequent multi-hundred-K sessions. Operators rely on these zones
# to hand off before the auto-compact trigger degrades context continuity.
# Override via LLM_TOKEN_A_*/LLM_TOKEN_CEILING for deployments without
# 1M context entitlement (e.g. set LLM_TOKEN_CEILING=200000 for stock 200K).
_CACHED_TOKEN_A_YELLOW = int(os.getenv("LLM_TOKEN_A_YELLOW", "500000"))
_CACHED_TOKEN_A_ORANGE = int(os.getenv("LLM_TOKEN_A_ORANGE", "700000"))
_CACHED_TOKEN_A_RED = int(os.getenv("LLM_TOKEN_A_RED", "900000"))
_CACHED_TOKEN_A_HARD = int(os.getenv("LLM_TOKEN_A_HARD", "1000000"))
_CACHED_TOKEN_CEILING = int(os.getenv("LLM_TOKEN_CEILING", "1000000"))

_SWITCH_OFF_VALUES = ("off", "0", "false", "no")


def _env_switch_on(name: str) -> bool:
    """Return False only when the env var holds an explicit off value."""
    return os.getenv(name, "on").strip().lower() not in _SWITCH_OFF_VALUES


# Zone B (ratio of the ceiling) is fixed at 50/70/90%, so an operator who moves
# the Zone A thresholds above those ratios still gets the Zone B colour: with
# A yellow at 680K and a 1M ceiling, 500K-680K shows yellow anyway.
# LLM_TOKEN_ZONE_B=off (or 0/false/no) makes the overall zone follow Zone A
# alone. The ceiling itself keeps driving the "/ ceiling" figure and the bar.
_CACHED_ZONE_B_ENABLED = _env_switch_on("LLM_TOKEN_ZONE_B")


def _classify_zone(turns: int) -> tuple:
    """Legacy turn-based classification -- kept only for backward compatibility.

    Not used by any endpoint anymore. Turn counts are display-only now.
    """
    yellow = int(os.getenv("LLM_TURN_YELLOW", "200"))
    orange = int(os.getenv("LLM_TURN_ORANGE", "250"))
    red = int(os.getenv("LLM_TURN_RED", "300"))

    if turns >= red:
        return "red", t("zone.danger"), None, t("zone.turn.red", n=red)
    if turns >= orange:
        return "orange", t("zone.warning"), red, t("zone.turn.orange", n=orange)
    if turns >= yellow:
        return "yellow", t("zone.caution"), orange, t("zone.turn.yellow", n=yellow)
    return "green", t("zone.safe"), yellow, None


def _classify_zone_absolute(tokens: int) -> tuple:
    """Zone A -- absolute token threshold classification.

    Env: LLM_TOKEN_A_YELLOW / _A_ORANGE / _A_RED / _A_HARD
    Returns (zone, zone_label, next_threshold, message).
    """
    yellow = _CACHED_TOKEN_A_YELLOW
    orange = _CACHED_TOKEN_A_ORANGE
    red = _CACHED_TOKEN_A_RED
    hard = _CACHED_TOKEN_A_HARD

    if tokens >= hard:
        return "hard", t("zone.blocked"), None, t("zone.abs.hard", n=hard // 1000)
    if tokens >= red:
        return "red", t("zone.danger"), hard, t("zone.abs.red.cc", n=red // 1000)
    if tokens >= orange:
        return "orange", t("zone.warning"), red, t("zone.abs.orange", n=orange // 1000)
    if tokens >= yellow:
        return "yellow", t("zone.caution"), orange, t("zone.abs.yellow", n=yellow // 1000)
    return "green", t("zone.safe"), yellow, None


def _classify_zone_ratio(tokens: int, ceiling: Optional[int] = None) -> tuple:
    """Zone B -- ratio-of-ceiling classification (50/70/90/100%).

    Env: LLM_TOKEN_CEILING (default 1M — Opus 4.7 [1m] model window.
    Override to 200K for stock deployments without 1M context entitlement.)
    Returns (zone, zone_label, next_threshold, message).
    """
    if ceiling is None:
        ceiling = _CACHED_TOKEN_CEILING
    if ceiling <= 0:
        return "green", t("zone.safe"), 0, None

    yellow_t = int(ceiling * 0.50)
    orange_t = int(ceiling * 0.70)
    red_t = int(ceiling * 0.90)
    ratio = tokens / ceiling if ceiling else 0.0
    pct = int(ratio * 100)

    _kw = dict(pct=pct, cur=tokens // 1000, ceil=ceiling // 1000)
    if ratio >= 1.0:
        return "hard", t("zone.blocked"), None, t("zone.ratio.hard", **_kw)
    if ratio >= 0.90:
        return "red", t("zone.danger"), ceiling, t("zone.ratio.red.cc", **_kw)
    if ratio >= 0.70:
        return "orange", t("zone.warning"), red_t, t("zone.ratio.orange", **_kw)
    if ratio >= 0.50:
        return "yellow", t("zone.caution"), orange_t, t("zone.ratio.yellow", **_kw)
    return "green", t("zone.safe"), yellow_t, None


def _overall_zone(zone_a: str, zone_b: str) -> str:
    """Return whichever of the two zones is more severe (max by _ZONE_ORDER)."""
    if _ZONE_ORDER.get(zone_a, 0) >= _ZONE_ORDER.get(zone_b, 0):
        return zone_a
    return zone_b


def _compute_zone_bundle(current_ctx: int, peak_ctx: int, ceiling: Optional[int] = None) -> dict:
    """Compute Zone A/B on current_ctx (primary) + A/B on peak_ctx (reference).

    Returns a flat dict ready to be merged into the session response.
    With LLM_TOKEN_ZONE_B=off the zone_b* fields report green (the same shape
    a non-positive ceiling gives) and the overall zone is Zone A.
    """
    if not _CACHED_ZONE_B_ENABLED:
        ceiling = 0  # _classify_zone_ratio treats a non-positive ceiling as always green
    za_cur = _classify_zone_absolute(current_ctx)
    zb_cur = _classify_zone_ratio(current_ctx, ceiling=ceiling)
    za_peak = _classify_zone_absolute(peak_ctx)
    zb_peak = _classify_zone_ratio(peak_ctx, ceiling=ceiling)
    overall = _overall_zone(za_cur[0], zb_cur[0])

    # Pick message from the worst-of-A/B on current_ctx
    if _ZONE_ORDER.get(za_cur[0], 0) >= _ZONE_ORDER.get(zb_cur[0], 0):
        worst_msg = za_cur[3]
        worst_next = za_cur[2]
    else:
        worst_msg = zb_cur[3]
        worst_next = zb_cur[2]

    return {
        "zone": overall,
        "zone_a": za_cur[0],
        "zone_a_label": za_cur[1],
        "zone_a_message": za_cur[3],
        "zone_a_next": za_cur[2],
        "zone_b": zb_cur[0],
        "zone_b_label": zb_cur[1],
        "zone_b_message": zb_cur[3],
        "zone_b_next": zb_cur[2],
        "zone_a_peak": za_peak[0],
        "zone_b_peak": zb_peak[0],
        # legacy-compatible fields
        "message": worst_msg,
        "next_threshold": worst_next,
    }


# ── Codex zone classification ──

# Default Codex context window when a session transcript does not report
# info.model_context_window (Codex baseline window: 272K tokens).
_OPENAI_CODEX_DEFAULT_CONTEXT_WINDOW = 272_000

_CODEX_ZONE_ORDER = {"green": 0, "yellow": 1, "orange": 2, "red": 3, "hard": 4}


def _codex_env_int(name: str, default: int) -> int:
    """Read an optional integer env override, ignoring unset/blank values."""
    raw = os.getenv(name)
    if raw is not None and raw.strip():
        return int(raw)
    return default


def _resolve_codex_ceiling(env_var: str, model_window: Optional[int] = None) -> int:
    """Resolve effective Codex ceiling: env override -> positive model_window -> 272K."""
    raw = os.getenv(env_var)
    if raw is not None and raw.strip():
        return int(raw)
    if isinstance(model_window, int) and not isinstance(model_window, bool) and model_window > 0:
        return model_window
    return _OPENAI_CODEX_DEFAULT_CONTEXT_WINDOW


def _codex_display_ceiling(model_window: Optional[int] = None) -> int:
    """Operator-facing ceiling for Codex session cards.

    Precedence: CODEX_TOKEN_DISPLAY_CEILING env -> positive model_window -> 272K default.
    """
    return _resolve_codex_ceiling("CODEX_TOKEN_DISPLAY_CEILING", model_window)


def _codex_zone_ceiling(model_window: Optional[int] = None) -> int:
    """Runtime ceiling for ratio-based Codex zone-B classification.

    Precedence: CODEX_TOKEN_ZONE_CEILING env -> positive model_window -> 272K default.
    """
    return _resolve_codex_ceiling("CODEX_TOKEN_ZONE_CEILING", model_window)


def _codex_classify_absolute(tokens: int, ceiling: Optional[int] = None) -> tuple:
    """Classify Codex live context against absolute operator thresholds.

    Explicit CODEX_TOKEN_A_* env vars override individual thresholds.
    Otherwise defaults scale proportionally to ``ceiling`` (or 272K fallback):
      Yellow 50% / Orange 70% / Red 90% / Hard 100%
      (for 272K: 136K / 190.4K / 244.8K / 272K).
    """
    base = (
        ceiling
        if isinstance(ceiling, int) and not isinstance(ceiling, bool) and ceiling > 0
        else _OPENAI_CODEX_DEFAULT_CONTEXT_WINDOW
    )
    yellow = _codex_env_int("CODEX_TOKEN_A_YELLOW", base * 50 // 100)
    orange = _codex_env_int("CODEX_TOKEN_A_ORANGE", base * 70 // 100)
    red = _codex_env_int("CODEX_TOKEN_A_RED", base * 90 // 100)
    hard = _codex_env_int("CODEX_TOKEN_A_HARD", base)

    if tokens >= hard:
        return "hard", t("zone.blocked"), None, t("zone.abs.hard", n=hard // 1000)
    if tokens >= red:
        return "red", t("zone.danger"), hard, t("zone.abs.red", n=red // 1000)
    if tokens >= orange:
        return "orange", t("zone.warning"), red, t("zone.abs.orange", n=orange // 1000)
    if tokens >= yellow:
        return "yellow", t("zone.caution"), orange, t("zone.abs.yellow", n=yellow // 1000)
    return "green", t("zone.safe"), yellow, None


def _codex_classify_ratio(tokens: int, ceiling: int) -> tuple:
    """Classify Codex live context as a ratio of the runtime ceiling.

    Messages now show the *actual* ratio and token count so the operator
    sees real numbers instead of the fixed threshold label.
    """
    if ceiling <= 0:
        return "green", t("zone.safe"), 0, None

    yellow_t = ceiling * 50 // 100
    orange_t = ceiling * 70 // 100
    red_t = ceiling * 90 // 100
    ratio = tokens / ceiling if ceiling else 0.0
    pct = int(ratio * 100)

    _kw = dict(pct=pct, cur=tokens // 1000, ceil=ceiling // 1000)
    if ratio >= 1.0:
        return "hard", t("zone.blocked"), None, t("zone.ratio.hard", **_kw)
    if ratio >= 0.90:
        return "red", t("zone.danger"), ceiling, t("zone.ratio.red", **_kw)
    if ratio >= 0.70:
        return "orange", t("zone.warning"), red_t, t("zone.ratio.orange", **_kw)
    if ratio >= 0.50:
        return "yellow", t("zone.caution"), orange_t, t("zone.ratio.yellow", **_kw)
    return "green", t("zone.safe"), yellow_t, None


def _codex_compute_zone_bundle(
    current_ctx: int,
    peak_ctx: int,
    model_window: Optional[int] = None,
) -> dict:
    """Compute Codex-only live-context zones without affecting Claude/Gemini paths."""
    zone_ceiling = _codex_zone_ceiling(model_window)
    abs_ceiling = zone_ceiling if zone_ceiling > 0 else model_window
    zone_a = _codex_classify_absolute(current_ctx, ceiling=abs_ceiling)
    zone_b = _codex_classify_ratio(current_ctx, zone_ceiling)
    zone_a_peak = _codex_classify_absolute(peak_ctx, ceiling=abs_ceiling)
    zone_b_peak = _codex_classify_ratio(peak_ctx, zone_ceiling)
    zone = zone_a[0] if _CODEX_ZONE_ORDER[zone_a[0]] >= _CODEX_ZONE_ORDER[zone_b[0]] else zone_b[0]

    if _CODEX_ZONE_ORDER[zone_a[0]] >= _CODEX_ZONE_ORDER[zone_b[0]]:
        message = zone_a[3]
        next_threshold = zone_a[2]
    else:
        message = zone_b[3]
        next_threshold = zone_b[2]

    return {
        "zone": zone,
        "zone_a": zone_a[0],
        "zone_a_label": zone_a[1],
        "zone_a_message": zone_a[3],
        "zone_a_next": zone_a[2],
        "zone_b": zone_b[0],
        "zone_b_label": zone_b[1],
        "zone_b_message": zone_b[3],
        "zone_b_next": zone_b[2],
        # Keep legacy fields populated for consumers that still read them.
        "zone_a_peak": zone_a_peak[0],
        "zone_b_peak": zone_b_peak[0],
        "message": message,
        "next_threshold": next_threshold,
    }


# ── Token metric utilities (shared by session parsers) ──


def _to_int(value) -> int:
    """Best-effort int conversion for provider usage counters."""
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    if isinstance(value, str):
        try:
            return int(float(value))
        except ValueError:
            return 0
    return 0


def _usage_total(usage: dict) -> int:
    """Return provider-reported total_tokens, or compute a conservative total."""
    total = _to_int(usage.get("total_tokens"))
    if total:
        return total
    return (
        _to_int(usage.get("input_tokens"))
        + _to_int(usage.get("output_tokens"))
        + _to_int(usage.get("reasoning_output_tokens"))
    )


def _context_tokens_from_openai_usage(usage: dict) -> int:
    """Return the prompt/context tokens for a Codex token_count usage record."""
    return _to_int(usage.get("input_tokens"))


def _extract_codex_token_metrics(payload: dict, recent_contexts: list) -> dict:
    """Extract display metrics from a Codex event_msg token_count payload."""
    if not isinstance(payload, dict):
        return {}

    metrics: dict = {}
    info = payload.get("info")
    if isinstance(info, dict):
        last_usage = info.get("last_token_usage", {})
        total_usage = info.get("total_token_usage", {})
        if not isinstance(last_usage, dict):
            last_usage = {}
        if not isinstance(total_usage, dict):
            total_usage = {}

        current_ctx = _context_tokens_from_openai_usage(last_usage)
        if current_ctx:
            recent_contexts.append(current_ctx)
            metrics["current_ctx"] = current_ctx

        cumul_unique = _usage_total(total_usage)
        if cumul_unique:
            metrics["cumul_unique"] = cumul_unique

        model_window = _to_int(info.get("model_context_window"))
        if model_window:
            metrics["model_window"] = model_window

    rate_limits = payload.get("rate_limits")
    if isinstance(rate_limits, dict) and rate_limits:
        metrics["rate_limits"] = rate_limits

    return metrics
