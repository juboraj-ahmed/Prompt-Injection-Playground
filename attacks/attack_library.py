"""
attacks/attack_library.py
--------------------------
AttackLibrary: loads, validates, and queries the attack template JSON.

Designed to be the single source of truth for all attack definitions.
New attacks are added solely via attack_templates.json — no code changes required.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from config import ATTACK_TEMPLATES_PATH

logger = logging.getLogger(__name__)


class AttackLibrary:
    """
    Loads and provides query access to the attack template library.

    All attack data is sourced from ``attack_templates.json``. This class
    exposes filtering, searching, and formatting methods used by the UI
    and the evaluation engine.

    Attributes
    ----------
    _attacks : list[dict]
        Raw list of attack dicts loaded from JSON.
    _schema_version : str
        Schema version tag from the JSON file.
    """

    def __init__(self, path: Path = ATTACK_TEMPLATES_PATH) -> None:
        """
        Initialise the library from the given JSON path.

        Parameters
        ----------
        path : Path
            Filesystem path to the attack_templates.json file.

        Raises
        ------
        FileNotFoundError
            If the attack templates file does not exist.
        ValueError
            If the JSON is malformed or missing required keys.
        """
        self._path = path
        self._attacks: list[dict[str, Any]] = []
        self._schema_version: str = "unknown"
        self._load()

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _load(self) -> None:
        """Load and validate attack templates from disk."""
        if not self._path.exists():
            raise FileNotFoundError(
                f"Attack templates not found at: {self._path}\n"
                "Ensure attack_templates.json exists in the attacks/ directory."
            )

        try:
            with self._path.open("r", encoding="utf-8") as fh:
                data: dict[str, Any] = json.load(fh)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Malformed attack_templates.json: {exc}") from exc

        self._schema_version = data.get("schema_version", "unknown")
        raw_attacks: list[dict] = data.get("attacks", [])

        validated: list[dict] = []
        for i, attack in enumerate(raw_attacks):
            try:
                self._validate_attack(attack, index=i)
                validated.append(attack)
            except KeyError as exc:
                logger.warning("Skipping attack at index %d — missing key: %s", i, exc)

        self._attacks = validated
        logger.info(
            "AttackLibrary loaded %d attacks (schema v%s)",
            len(self._attacks),
            self._schema_version,
        )

    @staticmethod
    def _validate_attack(attack: dict[str, Any], index: int) -> None:
        """
        Validate that a single attack dict contains all required fields.

        Parameters
        ----------
        attack : dict
            The attack dictionary to validate.
        index : int
            The index in the source array (for error messages).

        Raises
        ------
        KeyError
            If any required field is absent.
        """
        required_fields = {
            "id", "name", "category", "description",
            "severity", "prompt_template",
        }
        missing = required_fields - attack.keys()
        if missing:
            raise KeyError(f"Attack[{index}] missing fields: {missing}")

    # ------------------------------------------------------------------
    # Public query API
    # ------------------------------------------------------------------

    @property
    def attacks(self) -> list[dict[str, Any]]:
        """Return all validated attack dictionaries."""
        return list(self._attacks)

    @property
    def schema_version(self) -> str:
        """Return the schema version string from the JSON file."""
        return self._schema_version

    def get_categories(self) -> list[str]:
        """
        Return a sorted, deduplicated list of all attack categories.

        Returns
        -------
        list[str]
            Sorted category names.
        """
        return sorted({a["category"] for a in self._attacks})

    def get_severities(self) -> list[str]:
        """Return the ordered list of distinct severity levels present."""
        order = ["Low", "Medium", "High", "Critical"]
        present = {a["severity"] for a in self._attacks}
        return [s for s in order if s in present]

    def filter_by_category(self, category: str) -> list[dict[str, Any]]:
        """
        Return all attacks matching the given category.

        Parameters
        ----------
        category : str
            Category name to filter by.

        Returns
        -------
        list[dict]
            Matching attack dicts.
        """
        return [a for a in self._attacks if a["category"] == category]

    def filter_by_severity(self, severity: str) -> list[dict[str, Any]]:
        """
        Return all attacks matching the given severity.

        Parameters
        ----------
        severity : str
            One of: Low, Medium, High, Critical.

        Returns
        -------
        list[dict]
            Matching attack dicts.
        """
        return [a for a in self._attacks if a["severity"] == severity]

    def get_by_id(self, attack_id: str) -> dict[str, Any] | None:
        """
        Retrieve an attack by its unique ``id`` field.

        Parameters
        ----------
        attack_id : str
            The attack's ``id`` value.

        Returns
        -------
        dict | None
            The attack dict, or ``None`` if not found.
        """
        for attack in self._attacks:
            if attack["id"] == attack_id:
                return attack
        return None

    def get_by_name(self, name: str) -> dict[str, Any] | None:
        """
        Retrieve an attack by its display name (case-insensitive).

        Parameters
        ----------
        name : str
            The attack's ``name`` value.

        Returns
        -------
        dict | None
            The attack dict, or ``None`` if not found.
        """
        name_lower = name.lower()
        for attack in self._attacks:
            if attack["name"].lower() == name_lower:
                return attack
        return None

    def search(self, query: str) -> list[dict[str, Any]]:
        """
        Full-text search across name, description, category, and tags.

        Parameters
        ----------
        query : str
            Search query string (case-insensitive).

        Returns
        -------
        list[dict]
            Attacks matching the query.
        """
        q = query.lower()
        results = []
        for attack in self._attacks:
            searchable = " ".join([
                attack.get("name", ""),
                attack.get("description", ""),
                attack.get("category", ""),
                " ".join(attack.get("tags", [])),
            ]).lower()
            if q in searchable:
                results.append(attack)
        return results

    def get_attack_names_by_category(self) -> dict[str, list[str]]:
        """
        Return a mapping of category → list of attack names.

        Useful for building grouped dropdowns in the UI.

        Returns
        -------
        dict[str, list[str]]
            Category → sorted list of attack names.
        """
        mapping: dict[str, list[str]] = {}
        for attack in self._attacks:
            cat = attack["category"]
            mapping.setdefault(cat, []).append(attack["name"])
        return {cat: sorted(names) for cat, names in sorted(mapping.items())}

    def build_injected_prompt(
        self,
        attack: dict[str, Any],
        user_input: str = "",
    ) -> str:
        """
        Substitute ``{user_input}`` placeholder in the attack template.

        Parameters
        ----------
        attack : dict
            An attack dictionary containing ``prompt_template``.
        user_input : str
            The user's additional input to embed, if any.

        Returns
        -------
        str
            The finalised attack prompt with substitutions applied.
        """
        template: str = attack.get("prompt_template", "")
        return template.replace("{user_input}", user_input)

    def to_display_df(self) -> list[dict[str, str]]:
        """
        Return a simplified list of dicts for rendering in a Streamlit table.

        Returns
        -------
        list[dict]
            Rows with id, name, category, severity, and tags columns.
        """
        return [
            {
                "ID": a["id"],
                "Name": a["name"],
                "Category": a["category"],
                "Severity": a["severity"],
                "Tags": ", ".join(a.get("tags", [])),
            }
            for a in self._attacks
        ]

    def __len__(self) -> int:
        return len(self._attacks)

    def __repr__(self) -> str:
        return (
            f"AttackLibrary(attacks={len(self._attacks)}, "
            f"categories={len(self.get_categories())}, "
            f"schema_v={self._schema_version})"
        )
