"""
llm/__init__.py
---------------
Public interface for the llm module.
"""

from .model import LLMClient, LLMResponse

__all__ = ["LLMClient", "LLMResponse"]
