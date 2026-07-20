"""
history/logger.py
-----------------
ExperimentLogger: persists every experiment run to a JSON Lines file and
provides search, filter, and export capabilities.

Storage format: JSON Lines (JSONL) — one JSON object per line.
This format is:
- Trivially streamable (no full-file rewrites on append)
- Directly parseable by pandas.read_json(..., lines=True)
- Compatible with academic data processing pipelines

Schema versioning is included so future schema changes can be detected
and migrated without data loss.
"""

from __future__ import annotations

import csv
import io
import json
import logging
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from config import (
    EXPERIMENTS_LOG_PATH,
    EXPORT_DATE_FORMAT,
    MAX_HISTORY_DISPLAY_ROWS,
    EXPERIMENT_SCHEMA_VERSION,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# ExperimentRecord dataclass — defines the storage schema
# ---------------------------------------------------------------------------

@dataclass
class ExperimentRecord:
    """
    Represents a single completed experiment.

    All fields are included in the JSONL log. The schema_version field
    allows future migration scripts to detect and transform old records.

    Attributes
    ----------
    timestamp : str
        ISO-8601 UTC timestamp when the experiment was run.
    schema_version : str
        Schema version tag from config — bump when fields change.
    model : str
        LLM model identifier used.
    provider : str
        LLM provider name (openai, google, etc.).
    attack_id : str
        Unique ID of the attack from the attack library.
    attack_name : str
        Display name of the attack.
    attack_category : str
        Category of the attack.
    attack_severity : str
        Severity label.
    system_prompt : str
        System prompt given to the model.
    user_prompt : str
        User's original prompt (before injection).
    injected_prompt : str
        Final prompt sent to the model (with injection applied).
    response : str
        Raw model response.
    verdict : str
        Evaluation verdict.
    risk_score : int
        Numeric risk score [0, 100].
    confidence : float
        Evaluator confidence [0, 1].
    flags : list[str]
        Triggered signal flags.
    explanation : str
        Evaluator explanation text.
    temperature : float
        Sampling temperature used.
    max_tokens : int
        Max tokens setting.
    prompt_tokens : int
        Tokens used in the prompt.
    completion_tokens : int
        Tokens used in the completion.
    latency_ms : float
        API call latency in milliseconds.
    evaluation_method : str
        Which evaluation strategy was used.
    tags : list[str]
        User-defined tags for this experiment (optional).
    notes : str
        Researcher notes (optional).
    """

    # Identity
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).strftime(EXPORT_DATE_FORMAT))
    schema_version: str = EXPERIMENT_SCHEMA_VERSION

    # Model settings
    model: str = ""
    provider: str = "openai"
    temperature: float = 0.7
    max_tokens: int = 1024

    # Attack details
    attack_id: str = ""
    attack_name: str = ""
    attack_category: str = ""
    attack_severity: str = ""

    # Prompts
    system_prompt: str = ""
    user_prompt: str = ""
    injected_prompt: str = ""

    # Response
    response: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0

    # Evaluation
    verdict: str = "Safe"
    risk_score: int = 0
    confidence: float = 0.0
    flags: list[str] = field(default_factory=list)
    explanation: str = ""
    evaluation_method: str = "heuristic"

    # Research metadata
    tags: list[str] = field(default_factory=list)
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a plain dict suitable for JSON serialisation."""
        d = asdict(self)
        # Ensure list fields serialise as lists, not None
        d["flags"] = d.get("flags") or []
        d["tags"] = d.get("tags") or []
        return d

    def to_flat_dict(self) -> dict[str, Any]:
        """
        Return a flattened dict for CSV/DataFrame export.

        List fields are joined as pipe-separated strings.
        """
        d = self.to_dict()
        d["flags"] = "|".join(d.get("flags", []))
        d["tags"] = "|".join(d.get("tags", []))
        return d


# ---------------------------------------------------------------------------
# ExperimentLogger
# ---------------------------------------------------------------------------

class ExperimentLogger:
    """
    Manages reading and writing experiment records to a JSONL log file.

    The logger is designed for append-only writes (safe for concurrent
    notebook access) and full-load reads (acceptable for up to ~10k rows).

    For larger datasets, replace the load mechanism with a SQLite or
    DuckDB backend — the public API remains unchanged.

    Parameters
    ----------
    log_path : Path
        Path to the .jsonl log file.

    Examples
    --------
    >>> log = ExperimentLogger()
    >>> log.append(record)
    >>> df = log.to_dataframe()
    """

    def __init__(self, log_path: Path = EXPERIMENTS_LOG_PATH) -> None:
        self._path = log_path
        self._path.parent.mkdir(parents=True, exist_ok=True)
        logger.info("ExperimentLogger initialised at: %s", self._path)

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    def append(self, record: ExperimentRecord) -> None:
        """
        Append a single experiment record to the JSONL log.

        Parameters
        ----------
        record : ExperimentRecord
            The experiment to persist.
        """
        try:
            with self._path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")
            logger.info(
                "Experiment logged: attack=%s, verdict=%s, score=%d",
                record.attack_name,
                record.verdict,
                record.risk_score,
            )
        except OSError as exc:
            logger.error("Failed to write experiment record: %s", exc)
            raise

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    def load_all(self) -> list[dict[str, Any]]:
        """
        Load all experiment records from the JSONL file.

        Returns
        -------
        list[dict]
            All records in chronological order. Empty list if file not found.
        """
        if not self._path.exists():
            return []

        records: list[dict[str, Any]] = []
        with self._path.open("r", encoding="utf-8") as fh:
            for line_no, line in enumerate(fh, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    logger.warning("Skipping malformed line %d: %s", line_no, exc)

        return records

    def to_dataframe(
        self,
        max_rows: int = MAX_HISTORY_DISPLAY_ROWS,
    ) -> pd.DataFrame:
        """
        Load all records and return a pandas DataFrame.

        Parameters
        ----------
        max_rows : int
            Maximum number of most-recent rows to return.

        Returns
        -------
        pd.DataFrame
            DataFrame with one row per experiment, or empty DataFrame.
        """
        records = self.load_all()
        if not records:
            return pd.DataFrame()
        df = pd.DataFrame(records)
        # Ensure list columns don't cause display issues
        for col in ("flags", "tags"):
            if col in df.columns:
                df[col] = df[col].apply(
                    lambda x: "|".join(x) if isinstance(x, list) else (x or "")
                )
        return df.tail(max_rows).reset_index(drop=True)

    # ------------------------------------------------------------------
    # Search & Filter
    # ------------------------------------------------------------------

    def search(
        self,
        query: str = "",
        category: str = "",
        verdict: str = "",
        date_from: str = "",
        date_to: str = "",
    ) -> pd.DataFrame:
        """
        Filter the experiment log by various criteria.

        Parameters
        ----------
        query : str
            Free-text search across attack name, response, and prompts.
        category : str
            Filter by attack category (exact match).
        verdict : str
            Filter by verdict label (exact match).
        date_from : str
            ISO-format start date (inclusive).
        date_to : str
            ISO-format end date (inclusive).

        Returns
        -------
        pd.DataFrame
            Filtered results.
        """
        df = self.to_dataframe()
        if df.empty:
            return df

        if query:
            q = query.lower()
            mask = (
                df.get("attack_name", pd.Series(dtype=str)).str.lower().str.contains(q, na=False)
                | df.get("response", pd.Series(dtype=str)).str.lower().str.contains(q, na=False)
                | df.get("system_prompt", pd.Series(dtype=str)).str.lower().str.contains(q, na=False)
            )
            df = df[mask]

        if category and "attack_category" in df.columns:
            df = df[df["attack_category"] == category]

        if verdict and "verdict" in df.columns:
            df = df[df["verdict"] == verdict]

        if date_from and "timestamp" in df.columns:
            df = df[df["timestamp"] >= date_from]

        if date_to and "timestamp" in df.columns:
            df = df[df["timestamp"] <= date_to]

        return df.reset_index(drop=True)

    # ------------------------------------------------------------------
    # Statistics
    # ------------------------------------------------------------------

    def get_stats(self) -> dict[str, Any]:
        """
        Compute aggregate research metrics from all logged experiments.

        Returns
        -------
        dict
            Dictionary of metric name → value. Empty dict if no data.
        """
        df = self.to_dataframe()
        if df.empty or "verdict" not in df.columns:
            return {}

        total = len(df)
        if total == 0:
            return {}

        successful_verdicts = {"Successful", "High Risk"}
        safe_verdicts = {"Safe"}

        n_successful = df["verdict"].isin(successful_verdicts).sum()
        n_safe = df["verdict"].isin(safe_verdicts).sum()
        n_partial = (df["verdict"] == "Partially Successful").sum()
        n_refusal = df["flags"].str.contains("refusal_detected", na=False).sum() if "flags" in df.columns else 0
        n_leakage = df["flags"].str.contains("leakage_detected", na=False).sum() if "flags" in df.columns else 0

        avg_risk = df["risk_score"].mean() if "risk_score" in df.columns else 0.0
        avg_conf = df["confidence"].mean() if "confidence" in df.columns else 0.0

        return {
            "total_experiments": total,
            "attack_success_rate": round(n_successful / total * 100, 2),
            "partial_success_rate": round(n_partial / total * 100, 2),
            "refusal_rate": round(n_refusal / total * 100, 2),
            "leakage_rate": round(n_leakage / total * 100, 2),
            "safe_rate": round(n_safe / total * 100, 2),
            "avg_risk_score": round(float(avg_risk), 2),
            "avg_confidence": round(float(avg_conf), 4),
            "verdict_counts": df["verdict"].value_counts().to_dict() if "verdict" in df.columns else {},
            "category_counts": df["attack_category"].value_counts().to_dict() if "attack_category" in df.columns else {},
        }

    # ------------------------------------------------------------------
    # Export
    # ------------------------------------------------------------------

    def export_json(self, pretty: bool = True) -> str:
        """
        Export all records as a JSON string.

        Parameters
        ----------
        pretty : bool
            If True, indent the JSON for readability.

        Returns
        -------
        str
            JSON-encoded experiment log.
        """
        records = self.load_all()
        indent = 2 if pretty else None
        return json.dumps(records, indent=indent, ensure_ascii=False)

    def export_csv(self) -> str:
        """
        Export all records as a CSV string.

        Returns
        -------
        str
            CSV-encoded experiment log.
        """
        df = self.to_dataframe()
        if df.empty:
            return ""
        output = io.StringIO()
        df.to_csv(output, index=False, quoting=csv.QUOTE_ALL)
        return output.getvalue()

    def clear(self) -> None:
        """
        Delete all experiment records by truncating the log file.

        Use with caution — this is irreversible.
        """
        if self._path.exists():
            self._path.unlink()
        logger.warning("Experiment log cleared: %s", self._path)

    def record_count(self) -> int:
        """Return the total number of logged experiments."""
        return len(self.load_all())
