# hallucination_detector/exceptions.py

"""Exception hierarchy.

HallucinationDetectorError
├── GroundingError
├── ClaimExtractionError
├── JudgeBiasError
├── CalibrationError
├── LLMClientError
│   ├── APIKeyMissingError
│   ├── RateLimitError
│   └── ModelNotAvailableError
└── DataFormatError
"""

from __future__ import annotations


class HallucinationDetectorError(Exception):
    """Base exception."""


class GroundingError(HallucinationDetectorError):
    """Factual grounding check failed."""


class ClaimExtractionError(HallucinationDetectorError):
    """Could not extract claims from text."""


class JudgeBiasError(HallucinationDetectorError):
    """Judge bias analysis failed."""


class CalibrationError(HallucinationDetectorError):
    """Calibration computation failed."""


class LLMClientError(HallucinationDetectorError):
    """Error communicating with an LLM provider."""


class APIKeyMissingError(LLMClientError):
    def __init__(self, provider: str) -> None:
        self.provider = provider
        env_var = {
            "openai": "OPENAI_API_KEY",
            "anthropic": "ANTHROPIC_API_KEY",
        }.get(provider, f"{provider.upper()}_API_KEY")
        super().__init__(
            f"No API key found for {provider}. Set {env_var} environment variable."
        )


class RateLimitError(LLMClientError):
    def __init__(self, provider: str, retry_after: float | None = None) -> None:
        self.provider = provider
        self.retry_after = retry_after
        msg = f"Rate limited by {provider}"
        if retry_after:
            msg += f". Retry after {retry_after:.0f}s"
        super().__init__(msg)


class ModelNotAvailableError(LLMClientError):
    def __init__(self, model: str) -> None:
        self.model = model
        super().__init__(f"Model '{model}' is not available or does not exist.")


class DataFormatError(HallucinationDetectorError):
    """Input data is malformed."""
