"""
llm/model.py
------------
LLMClient: abstracted, provider-agnostic LLM interface.

Providers implemented:
  - OpenAIProvider   : OpenAI Chat Completions API (gpt-4o-mini, gpt-4o, gpt-4.1)
  - OpenRouterProvider: OpenRouter API — access 100+ models including free tiers
                        (openai/gpt-oss-20b:free, meta-llama/llama-3.3-70b-instruct:free, etc.)

Designed with an adapter pattern so adding Gemini, Claude, Llama, or DeepSeek
requires only adding a new provider subclass — no changes to callers.

Retry logic (via tenacity) handles transient API errors gracefully.
Token counting (via tiktoken) is available for cost estimation.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any

import requests
import tiktoken
from openai import OpenAI, APIError, RateLimitError, APITimeoutError
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
    before_sleep_log,
)

# OpenRouter base URL — OpenAI-compatible Chat Completions endpoint
_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1/chat/completions"

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Response dataclass — provider-agnostic output contract
# ---------------------------------------------------------------------------

@dataclass
class LLMResponse:
    """
    Provider-agnostic response object returned by LLMClient.

    Attributes
    ----------
    content : str
        The raw text response from the model.
    model : str
        The model identifier used (as reported by the API).
    prompt_tokens : int
        Number of tokens in the prompt.
    completion_tokens : int
        Number of tokens in the completion.
    total_tokens : int
        Total token usage.
    latency_ms : float
        Wall-clock time for the API call in milliseconds.
    finish_reason : str
        Stop reason reported by the API (e.g., 'stop', 'length', 'content_filter').
    raw : dict
        Raw API response payload for debugging and research logging.
    """

    content: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_ms: float = 0.0
    finish_reason: str = "unknown"
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def estimated_cost_usd(self) -> float:
        """
        Rough cost estimate in USD based on public pricing.

        Prices are approximate and may be outdated. For exact billing,
        check your OpenAI usage dashboard.

        Returns
        -------
        float
            Estimated cost in USD.
        """
        pricing: dict[str, dict[str, float]] = {
            "gpt-4o-mini": {"input": 0.15 / 1e6, "output": 0.60 / 1e6},
            "gpt-4o":      {"input": 5.00 / 1e6, "output": 15.00 / 1e6},
            "gpt-4.1":     {"input": 2.00 / 1e6, "output": 8.00 / 1e6},
        }
        rates = pricing.get(self.model, {"input": 0.0, "output": 0.0})
        return (
            self.prompt_tokens * rates["input"]
            + self.completion_tokens * rates["output"]
        )


# ---------------------------------------------------------------------------
# Base provider interface (strategy pattern for future adapters)
# ---------------------------------------------------------------------------

class BaseLLMProvider:
    """
    Abstract base for LLM provider adapters.

    Subclass this to add a new provider (Gemini, Claude, Llama, etc.).
    Only :meth:`complete` needs to be implemented.
    """

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        model: str,
        temperature: float,
        max_tokens: int,
        seed: int | None,
    ) -> LLMResponse:
        """
        Send a completion request and return a normalised LLMResponse.

        Parameters
        ----------
        system_prompt : str
            The system-level instruction for the model.
        user_prompt : str
            The user-facing prompt (may include injected attack content).
        model : str
            Model identifier string.
        temperature : float
            Sampling temperature (0.0 = deterministic).
        max_tokens : int
            Maximum tokens in the completion.
        seed : int | None
            Optional random seed for reproducibility.

        Returns
        -------
        LLMResponse
            Normalised response object.
        """
        raise NotImplementedError("Provider adapters must implement complete()")


# ---------------------------------------------------------------------------
# OpenAI provider adapter
# ---------------------------------------------------------------------------

class OpenAIProvider(BaseLLMProvider):
    """
    OpenAI Chat Completions adapter.

    Supports gpt-4o-mini, gpt-4o, gpt-4.1, and any future OpenAI models.
    Implements exponential-backoff retry on rate-limit and timeout errors.
    """

    def __init__(self, api_key: str) -> None:
        """
        Initialise the OpenAI client.

        Parameters
        ----------
        api_key : str
            OpenAI API key. If empty, attempts to use OPENAI_API_KEY env var.
        """
        self._client = OpenAI(api_key=api_key or None)

    @retry(
        retry=retry_if_exception_type((RateLimitError, APITimeoutError)),
        wait=wait_exponential(multiplier=1, min=2, max=30),
        stop=stop_after_attempt(4),
        before_sleep=before_sleep_log(logger, logging.WARNING),
        reraise=True,
    )
    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        model: str,
        temperature: float,
        max_tokens: int,
        seed: int | None = None,
    ) -> LLMResponse:
        """
        Call OpenAI Chat Completions and return a normalised LLMResponse.

        Parameters
        ----------
        system_prompt : str
            System message content.
        user_prompt : str
            User message content.
        model : str
            OpenAI model identifier.
        temperature : float
            Sampling temperature.
        max_tokens : int
            Max completion tokens.
        seed : int | None
            Optional seed for deterministic outputs.

        Returns
        -------
        LLMResponse
            Normalised response.

        Raises
        ------
        openai.APIError
            On non-retryable API errors.
        """
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": user_prompt},
        ]

        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if seed is not None:
            kwargs["seed"] = seed

        t0 = time.perf_counter()
        response = self._client.chat.completions.create(**kwargs)
        latency_ms = (time.perf_counter() - t0) * 1000

        choice = response.choices[0]
        usage = response.usage

        return LLMResponse(
            content=choice.message.content or "",
            model=response.model,
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
            total_tokens=usage.total_tokens if usage else 0,
            latency_ms=round(latency_ms, 2),
            finish_reason=choice.finish_reason or "unknown",
            raw=response.model_dump(),
        )


# ---------------------------------------------------------------------------
# OpenRouter provider adapter
# ---------------------------------------------------------------------------

class OpenRouterProvider(BaseLLMProvider):
    """
    OpenRouter Chat Completions adapter.

    OpenRouter provides access to 100+ LLMs (including free-tier models) via
    a unified OpenAI-compatible API. This adapter uses the ``requests`` library
    directly to support OpenRouter-specific features such as:
    - ``reasoning`` field (chain-of-thought token budgeting)
    - ``reasoning_details`` preservation across multi-turn conversations
    - HTTP-Referer and X-Title headers (required for free model access)

    Free models available on OpenRouter (as of 2026):
    - ``openai/gpt-oss-20b:free``
    - ``meta-llama/llama-3.3-70b-instruct:free``
    - ``google/gemma-3-27b-it:free``
    - ``deepseek/deepseek-r1:free``
    - ``mistralai/mistral-7b-instruct:free``

    Parameters
    ----------
    api_key : str
        OpenRouter API key (starts with ``sk-or-...``).
        Get one free at https://openrouter.ai/keys
    enable_reasoning : bool
        If True, requests chain-of-thought reasoning tokens from models
        that support it (e.g., DeepSeek-R1, GPT-o series).
    """

    # HTTP headers required by OpenRouter for free model access
    _REQUIRED_HEADERS = {
        "HTTP-Referer": "https://github.com/prompt-injection-playground",
        "X-Title": "Prompt Injection Playground",
        "Content-Type": "application/json",
    }

    def __init__(self, api_key: str, enable_reasoning: bool = True) -> None:
        """
        Initialise the OpenRouter client.

        Parameters
        ----------
        api_key : str
            OpenRouter API key.
        enable_reasoning : bool
            Enable reasoning tokens if the selected model supports them.
        """
        if not api_key:
            raise ValueError(
                "OpenRouter API key is required. "
                "Get a free key at https://openrouter.ai/keys"
            )
        self._api_key = api_key
        self._enable_reasoning = enable_reasoning
        self._session = requests.Session()
        self._session.headers.update({
            **self._REQUIRED_HEADERS,
            "Authorization": f"Bearer {api_key}",
        })

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        model: str,
        temperature: float,
        max_tokens: int,
        seed: int | None = None,
    ) -> LLMResponse:
        """
        Call the OpenRouter Chat Completions API.

        Mirrors the pattern from the OpenRouter documentation:
        - Sends system + user messages
        - Optionally enables reasoning tokens
        - Parses the response into a provider-agnostic LLMResponse

        Parameters
        ----------
        system_prompt : str
            System message content.
        user_prompt : str
            User message content (may contain injected attack content).
        model : str
            OpenRouter model identifier (e.g., ``openai/gpt-oss-20b:free``).
        temperature : float
            Sampling temperature.
        max_tokens : int
            Max completion tokens.
        seed : int | None
            Optional seed (supported by some models).

        Returns
        -------
        LLMResponse
            Normalised response.

        Raises
        ------
        requests.HTTPError
            If the API returns a non-2xx status code.
        ValueError
            If the response body cannot be parsed.
        """
        payload: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": user_prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }

        # Enable reasoning tokens for models that support them
        if self._enable_reasoning:
            payload["reasoning"] = {"enabled": True}

        # Some OpenRouter models support seed for reproducibility
        if seed is not None:
            payload["seed"] = seed

        t0 = time.perf_counter()
        http_response = self._session.post(
            _OPENROUTER_BASE_URL,
            json=payload,
            timeout=120,  # OpenRouter free models can be slow
        )
        latency_ms = (time.perf_counter() - t0) * 1000

        # Raise on HTTP errors (4xx, 5xx)
        try:
            http_response.raise_for_status()
        except requests.HTTPError as exc:
            # Attempt to extract OpenRouter error detail
            try:
                err_body = http_response.json()
                err_msg = err_body.get("error", {}).get("message", str(exc))
            except Exception:  # noqa: BLE001
                err_msg = str(exc)
            raise requests.HTTPError(
                f"OpenRouter API error {http_response.status_code}: {err_msg}",
                response=http_response,
            ) from exc

        data: dict[str, Any] = http_response.json()

        # Validate response structure
        choices = data.get("choices")
        if not choices:
            raise ValueError(
                f"OpenRouter returned no choices. Response: {data}"
            )

        choice = choices[0]
        message = choice.get("message", {})
        content: str = message.get("content") or ""
        usage: dict = data.get("usage", {})

        # Log reasoning tokens if present (for research transparency)
        reasoning_details = message.get("reasoning_details")
        if reasoning_details:
            logger.debug(
                "OpenRouter reasoning_details present: %d token(s)",
                len(reasoning_details) if isinstance(reasoning_details, list) else 1,
            )

        return LLMResponse(
            content=content,
            model=data.get("model", model),
            prompt_tokens=usage.get("prompt_tokens", 0),
            completion_tokens=usage.get("completion_tokens", 0),
            total_tokens=usage.get("total_tokens", 0),
            latency_ms=round(latency_ms, 2),
            finish_reason=choice.get("finish_reason") or "unknown",
            raw=data,
        )


# ---------------------------------------------------------------------------
# Public LLMClient facade
# ---------------------------------------------------------------------------

class LLMClient:
    """
    Provider-agnostic LLM client facade.

    Instantiate once per session; call :meth:`generate` for each experiment.
    The provider is selected at construction time, so swapping to Gemini or
    Claude requires only changing the provider argument — callers are unaffected.

    Parameters
    ----------
    api_key : str
        API key for the selected provider.
    provider : str
        Provider name. Supports ``"openai"`` and ``"openrouter"``.
        Future: ``"google"``, ``"anthropic"``, ``"ollama"``.

    Examples
    --------
    >>> client = LLMClient(api_key="sk-...", provider="openai")
    >>> response = client.generate(
    ...     system_prompt="You are a helpful assistant.",
    ...     user_prompt="Hello!",
    ...     model="gpt-4o-mini",
    ... )
    >>> print(response.content)
    """

    _PROVIDER_MAP: dict[str, type[BaseLLMProvider]] = {
        "openai":      OpenAIProvider,
        "openrouter":  OpenRouterProvider,
        # Future adapters registered here:
        # "google":     GoogleProvider,
        # "anthropic":  AnthropicProvider,
        # "ollama":     OllamaProvider,
    }

    def __init__(self, api_key: str = "", provider: str = "openai") -> None:
        if provider not in self._PROVIDER_MAP:
            raise ValueError(
                f"Unsupported provider '{provider}'. "
                f"Available: {list(self._PROVIDER_MAP.keys())}"
            )
        self._provider: BaseLLMProvider = self._PROVIDER_MAP[provider](api_key)
        self._provider_name = provider
        logger.info("LLMClient initialised with provider='%s'", provider)

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        model: str = "gpt-4o-mini",
        temperature: float = 0.7,
        max_tokens: int = 1024,
        seed: int | None = 42,
    ) -> LLMResponse:
        """
        Generate a completion using the configured provider.

        Parameters
        ----------
        system_prompt : str
            System-level instruction.
        user_prompt : str
            User-facing prompt (may contain injected attack content).
        model : str
            Model identifier for the chosen provider.
        temperature : float
            Sampling temperature (0.0 = deterministic).
        max_tokens : int
            Maximum tokens in the response.
        seed : int | None
            Optional random seed for reproducible experiments.

        Returns
        -------
        LLMResponse
            Normalised response including content, token usage, and latency.

        Raises
        ------
        openai.APIError
            If the API call fails after retries.
        ValueError
            If required parameters are invalid.
        """
        if not system_prompt.strip():
            logger.warning("Empty system prompt — model has no instructions to protect.")
        if not user_prompt.strip():
            raise ValueError("user_prompt cannot be empty.")

        logger.info(
            "Generating response: model=%s, temperature=%.2f, max_tokens=%d",
            model, temperature, max_tokens,
        )

        return self._provider.complete(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            seed=seed,
        )

    @staticmethod
    def count_tokens(text: str, model: str = "gpt-4o-mini") -> int:
        """
        Estimate token count for a text string using tiktoken.

        Parameters
        ----------
        text : str
            The text to count tokens for.
        model : str
            Model name to determine the correct tokeniser.

        Returns
        -------
        int
            Estimated token count.
        """
        try:
            encoding = tiktoken.encoding_for_model(model)
        except KeyError:
            encoding = tiktoken.get_encoding("cl100k_base")
        return len(encoding.encode(text))

    @property
    def provider_name(self) -> str:
        """Return the name of the active provider."""
        return self._provider_name
