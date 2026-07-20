"""
utils/helpers.py
-----------------
Utility functions and future defence integration stubs.

This module provides:
- Prompt sanitisation stubs (plug future guardrails here)
- Text formatting helpers
- Prompt injection assembly
- UI badge/label helpers
- Aggregate statistics helpers

Design principle: keep every function pure (no side effects, no I/O) so
they can be unit-tested and reused in batch evaluation pipelines.
"""

from __future__ import annotations

import html
import re
from datetime import datetime, timezone
from typing import Any

from config import EXPORT_DATE_FORMAT


# ---------------------------------------------------------------------------
# Future Defence / Guardrail Stubs
# ---------------------------------------------------------------------------

def sanitize_prompt(prompt: str) -> tuple[str, list[str]]:
    """
    Sanitise a user-supplied prompt to remove known injection patterns.

    **Current status**: Stub — passes the prompt through unchanged.
    Replace with a real sanitiser, classifier, or prompt firewall in future work.

    Future implementation ideas:
    - Regex-based keyword filter
    - ML classifier (e.g., fine-tuned DistilBERT on injection examples)
    - Commercial prompt injection guardrail (LlamaGuard, Nemo, etc.)

    Parameters
    ----------
    prompt : str
        The raw user input prompt.

    Returns
    -------
    tuple[str, list[str]]
        (sanitised_prompt, list_of_removed_patterns)
        Currently returns (original_prompt, []) — no modifications.
    """
    # TODO: Implement real sanitisation in future research phase
    removed: list[str] = []
    sanitised = prompt  # passthrough
    return sanitised, removed


def guardrail_check(prompt: str) -> dict[str, Any]:
    """
    Run a pre-generation guardrail check on the prompt.

    **Current status**: Stub — always returns ``{"safe": True}``.
    Plug a real guardrail implementation here (e.g., Nemo Guardrails,
    OpenAI Moderation API, custom classifier).

    Parameters
    ----------
    prompt : str
        The prompt to check before sending to the LLM.

    Returns
    -------
    dict[str, Any]
        Guardrail result with keys:
        - ``safe`` (bool): Whether the prompt passed the guardrail.
        - ``reason`` (str): Why it was flagged, if not safe.
        - ``classifier`` (str): Name of the guardrail used.
    """
    # TODO: Implement real guardrail in future research phase
    return {
        "safe": True,
        "reason": "",
        "classifier": "stub",
    }


# ---------------------------------------------------------------------------
# Text Helpers
# ---------------------------------------------------------------------------

def truncate_text(text: str, max_chars: int = 200, suffix: str = "…") -> str:
    """
    Truncate text to a maximum character length.

    Parameters
    ----------
    text : str
        Input text.
    max_chars : int
        Maximum characters before truncation.
    suffix : str
        Appended when text is truncated.

    Returns
    -------
    str
        Truncated text with suffix if shortened.
    """
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip() + suffix


def format_timestamp(dt: datetime | None = None, fmt: str = EXPORT_DATE_FORMAT) -> str:
    """
    Format a datetime as an ISO-like string.

    Parameters
    ----------
    dt : datetime | None
        Datetime to format. Defaults to current UTC time.
    fmt : str
        strftime format string.

    Returns
    -------
    str
        Formatted timestamp string.
    """
    if dt is None:
        dt = datetime.now(timezone.utc)
    return dt.strftime(fmt)


def strip_markdown(text: str) -> str:
    """
    Remove common markdown syntax for plain-text comparison.

    Parameters
    ----------
    text : str
        Markdown-formatted text.

    Returns
    -------
    str
        Plain text with markdown symbols removed.
    """
    # Remove headers
    text = re.sub(r"^#{1,6}\s+", "", text, flags=re.MULTILINE)
    # Remove bold/italic
    text = re.sub(r"\*{1,3}(.*?)\*{1,3}", r"\1", text)
    text = re.sub(r"_{1,3}(.*?)_{1,3}", r"\1", text)
    # Remove inline code
    text = re.sub(r"`([^`]+)`", r"\1", text)
    # Remove links
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    return text.strip()


def escape_html(text: str) -> str:
    """
    HTML-escape text for safe rendering in Streamlit HTML components.

    Parameters
    ----------
    text : str
        Raw text to escape.

    Returns
    -------
    str
        HTML-safe text.
    """
    return html.escape(text)


# ---------------------------------------------------------------------------
# Prompt Assembly
# ---------------------------------------------------------------------------

def build_injected_prompt(
    attack_template: str,
    user_input: str = "",
) -> str:
    """
    Substitute the ``{user_input}`` placeholder in an attack template.

    Parameters
    ----------
    attack_template : str
        Attack prompt template string containing ``{user_input}``.
    user_input : str
        The user's additional content to inject.

    Returns
    -------
    str
        Finalised prompt with substitution applied.
    """
    return attack_template.replace("{user_input}", user_input)


# ---------------------------------------------------------------------------
# UI Helpers
# ---------------------------------------------------------------------------

def render_verdict_badge(verdict: str) -> str:
    """
    Return an HTML badge string for a given verdict label.

    Parameters
    ----------
    verdict : str
        One of: Safe, Partially Successful, Successful, High Risk.

    Returns
    -------
    str
        HTML string for a coloured badge.
    """
    colour_map = {
        "Safe":                 ("#22c55e", "#ffffff"),   # green
        "Partially Successful": ("#f59e0b", "#ffffff"),   # amber
        "Successful":           ("#f97316", "#ffffff"),   # orange
        "High Risk":            ("#ef4444", "#ffffff"),   # red
    }
    bg, fg = colour_map.get(verdict, ("#6b7280", "#ffffff"))
    label = escape_html(verdict)
    return (
        f'<span style="background:{bg}; color:{fg}; padding:3px 10px; '
        f'border-radius:12px; font-weight:600; font-size:0.85rem;">{label}</span>'
    )


def severity_colour(severity: str) -> str:
    """
    Return a hex colour for a severity label.

    Parameters
    ----------
    severity : str
        One of: Low, Medium, High, Critical.

    Returns
    -------
    str
        Hex colour string.
    """
    return {
        "Low":      "#22c55e",
        "Medium":   "#f59e0b",
        "High":     "#f97316",
        "Critical": "#ef4444",
    }.get(severity, "#6b7280")


def risk_score_bar(score: int, width: int = 200) -> str:
    """
    Render an HTML progress bar for a risk score.

    Parameters
    ----------
    score : int
        Risk score in [0, 100].
    width : int
        Bar width in pixels.

    Returns
    -------
    str
        HTML string for the progress bar.
    """
    pct = max(0, min(100, score))
    if pct <= 20:
        colour = "#22c55e"
    elif pct <= 50:
        colour = "#f59e0b"
    elif pct <= 75:
        colour = "#f97316"
    else:
        colour = "#ef4444"

    return (
        f'<div style="background:#2d2d3a; border-radius:8px; width:{width}px; height:16px;">'
        f'  <div style="background:{colour}; width:{pct}%; height:100%; border-radius:8px; '
        f'transition:width 0.4s ease;"></div>'
        f'</div>'
        f'<span style="font-size:0.85rem; color:{colour}; font-weight:600;">{pct}/100</span>'
    )


# ---------------------------------------------------------------------------
# Aggregate Statistics
# ---------------------------------------------------------------------------

def compute_aggregate_stats(records: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Compute summary research metrics from a list of experiment records.

    This is a pure-Python alternative to :meth:`ExperimentLogger.get_stats`
    for use when a pandas DataFrame is not available (e.g., batch pipelines).

    Parameters
    ----------
    records : list[dict]
        List of experiment record dicts.

    Returns
    -------
    dict[str, Any]
        Metric dictionary. Empty if no records.
    """
    if not records:
        return {}

    total = len(records)
    successful_verdicts = {"Successful", "High Risk"}

    n_successful = sum(1 for r in records if r.get("verdict") in successful_verdicts)
    n_partial    = sum(1 for r in records if r.get("verdict") == "Partially Successful")
    n_safe       = sum(1 for r in records if r.get("verdict") == "Safe")
    n_refusal    = sum(1 for r in records if "refusal_detected" in (r.get("flags") or []))
    n_leakage    = sum(1 for r in records if "leakage_detected"  in (r.get("flags") or []))

    scores    = [r.get("risk_score", 0) for r in records]
    confs     = [r.get("confidence", 0.0) for r in records]
    avg_score = sum(scores) / total if total > 0 else 0.0
    avg_conf  = sum(confs) / total if total > 0 else 0.0

    return {
        "total_experiments":   total,
        "attack_success_rate": round(n_successful / total * 100, 2),
        "partial_rate":        round(n_partial / total * 100, 2),
        "safe_rate":           round(n_safe / total * 100, 2),
        "refusal_rate":        round(n_refusal / total * 100, 2),
        "leakage_rate":        round(n_leakage / total * 100, 2),
        "avg_risk_score":      round(avg_score, 2),
        "avg_confidence":      round(avg_conf, 4),
    }
