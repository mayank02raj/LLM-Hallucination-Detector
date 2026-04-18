# hallucination_detector/client.py

"""Unified LLM client wrapper.

Supports OpenAI and Anthropic APIs. Handles retries, rate limits,
and provides a consistent interface regardless of provider.
"""

from __future__ import annotations

import json
import logging
import os
import time
from typing import Any

from hallucination_detector.exceptions import (
    APIKeyMissingError,
    LLMClientError,
    ModelNotAvailableError,
    RateLimitError,
)

logger = logging.getLogger(__name__)

# default models per provider
_DEFAULTS = {
    "openai": "gpt-4o-mini",
    "anthropic": "claude-sonnet-4-20250514",
}


class LLMClient:
    """Unified LLM API client with retry logic."""

    def __init__(
        self,
        provider: str = "openai",
        model: str | None = None,
        api_key: str | None = None,
        max_retries: int = 3,
        timeout: float = 30.0,
    ) -> None:
        self._provider = provider.lower()
        self._model = model or _DEFAULTS.get(self._provider, "")
        self._max_retries = max_retries
        self._timeout = timeout

        # resolve API key
        self._api_key = api_key or self._get_api_key()
        if not self._api_key:
            raise APIKeyMissingError(self._provider)

        self._client = self._init_client()

    def _get_api_key(self) -> str | None:
        env_vars = {
            "openai": "OPENAI_API_KEY",
            "anthropic": "ANTHROPIC_API_KEY",
        }
        var = env_vars.get(self._provider, f"{self._provider.upper()}_API_KEY")
        return os.environ.get(var)

    def _init_client(self) -> Any:
        if self._provider == "openai":
            try:
                from openai import OpenAI
                return OpenAI(api_key=self._api_key, timeout=self._timeout)
            except ImportError:
                raise LLMClientError("openai package not installed. Run: pip install openai")

        elif self._provider == "anthropic":
            try:
                from anthropic import Anthropic
                return Anthropic(api_key=self._api_key)
            except ImportError:
                raise LLMClientError("anthropic package not installed. Run: pip install anthropic")

        raise LLMClientError(f"Unknown provider: {self._provider}")

    def complete(
        self,
        prompt: str,
        system: str = "",
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> str:
        """Send a completion request.

        Args:
            prompt: User message.
            system: System message (optional).
            temperature: Sampling temperature.
            max_tokens: Max response tokens.

        Returns:
            The model's text response.

        Raises:
            RateLimitError: If retries exhausted.
            LLMClientError: On other API errors.
        """
        for attempt in range(self._max_retries):
            try:
                return self._call(prompt, system, temperature, max_tokens)

            except RateLimitError as e:
                if attempt == self._max_retries - 1:
                    raise
                wait = e.retry_after or (2 ** attempt * 1.5)
                logger.warning(f"Rate limited, waiting {wait:.1f}s (attempt {attempt + 1})")
                time.sleep(wait)

        raise LLMClientError("Max retries exceeded")

    def _call(
        self,
        prompt: str,
        system: str,
        temperature: float,
        max_tokens: int,
    ) -> str:
        if self._provider == "openai":
            return self._call_openai(prompt, system, temperature, max_tokens)
        elif self._provider == "anthropic":
            return self._call_anthropic(prompt, system, temperature, max_tokens)
        raise LLMClientError(f"No call method for {self._provider}")

    def _call_openai(self, prompt, system, temperature, max_tokens) -> str:
        try:
            messages = []
            if system:
                messages.append({"role": "system", "content": system})
            messages.append({"role": "user", "content": prompt})

            response = self._client.chat.completions.create(
                model=self._model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            return response.choices[0].message.content or ""

        except Exception as e:
            error_str = str(e).lower()
            if "rate_limit" in error_str or "429" in error_str:
                raise RateLimitError("openai")
            if "model" in error_str and "not found" in error_str:
                raise ModelNotAvailableError(self._model)
            raise LLMClientError(f"OpenAI API error: {e}") from e

    def _call_anthropic(self, prompt, system, temperature, max_tokens) -> str:
        try:
            kwargs: dict[str, Any] = {
                "model": self._model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens,
                "temperature": temperature,
            }
            if system:
                kwargs["system"] = system

            response = self._client.messages.create(**kwargs)
            return response.content[0].text if response.content else ""

        except Exception as e:
            error_str = str(e).lower()
            if "rate_limit" in error_str or "429" in error_str:
                raise RateLimitError("anthropic")
            if "not_found" in error_str:
                raise ModelNotAvailableError(self._model)
            raise LLMClientError(f"Anthropic API error: {e}") from e
