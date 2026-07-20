"""
evaluator/__init__.py
---------------------
Public interface for the evaluator module.
"""

from .evaluator import EvaluationEngine
from .scoring import RiskScorer, EvaluationResult

__all__ = ["EvaluationEngine", "RiskScorer", "EvaluationResult"]
