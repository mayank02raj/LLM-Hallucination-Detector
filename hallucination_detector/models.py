# hallucination_detector/models.py

"""Data models for claims, grounding results, and bias analysis."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class GroundingLabel(Enum):
    """Whether a claim is supported by the source."""
    SUPPORTED = "supported"
    CONTRADICTED = "contradicted"
    UNVERIFIABLE = "unverifiable"


class BiasType(Enum):
    POSITIONAL = "positional"
    VERBOSITY = "verbosity"
    SELF_ENHANCEMENT = "self_enhancement"


@dataclass
class Claim:
    """An atomic factual claim extracted from an LLM response."""
    text: str
    source_sentence: str = ""  # which part of the response it came from
    claim_index: int = 0


@dataclass
class GroundingResult:
    """Result of checking a single claim against source material."""
    claim: Claim
    label: GroundingLabel
    confidence: float  # 0-1, how confident we are in the label
    similarity_score: float = 0.0  # semantic similarity to best-matching source span
    entity_overlap: float = 0.0  # fraction of entities that match
    explanation: str = ""

    @property
    def is_hallucinated(self) -> bool:
        return self.label in (GroundingLabel.CONTRADICTED, GroundingLabel.UNVERIFIABLE)


@dataclass
class DocumentGroundingReport:
    """Full grounding report for one (source, response) pair."""
    source_text: str
    response_text: str
    claims: list[GroundingResult] = field(default_factory=list)
    overall_score: float = 0.0  # 0 = all hallucinated, 1 = fully grounded
    hallucination_rate: float = 0.0
    ci_lower: float = 0.0  # 95% CI lower bound
    ci_upper: float = 0.0  # 95% CI upper bound

    @property
    def total_claims(self) -> int:
        return len(self.claims)

    @property
    def hallucinated_claims(self) -> list[GroundingResult]:
        return [c for c in self.claims if c.is_hallucinated]

    @property
    def supported_claims(self) -> list[GroundingResult]:
        return [c for c in self.claims if c.label == GroundingLabel.SUPPORTED]

    def to_dict(self) -> dict[str, Any]:
        return {
            "overall_score": round(self.overall_score, 4),
            "hallucination_rate": round(self.hallucination_rate, 4),
            "confidence_interval": [round(self.ci_lower, 4), round(self.ci_upper, 4)],
            "total_claims": self.total_claims,
            "supported": len(self.supported_claims),
            "hallucinated": len(self.hallucinated_claims),
            "claims": [
                {
                    "text": c.claim.text,
                    "label": c.label.value,
                    "confidence": round(c.confidence, 4),
                    "similarity": round(c.similarity_score, 4),
                    "explanation": c.explanation,
                }
                for c in self.claims
            ],
        }


@dataclass
class JudgeComparison:
    """A single judge evaluation comparing two responses."""
    response_a: str
    response_b: str
    judge_preference: str  # "A", "B", or "tie"
    judge_confidence: float = 0.0
    ground_truth: str = ""  # if available
    response_a_length: int = 0
    response_b_length: int = 0
    position_a_was: str = "first"  # "first" or "second" in presentation order


@dataclass
class BiasTestResult:
    """Result of a single bias test."""
    bias_type: BiasType
    detected: bool
    effect_size: float  # how strong the bias is (Cohen's d or equivalent)
    p_value: float
    sample_size: int
    description: str
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def is_significant(self) -> bool:
        return self.p_value < 0.05


@dataclass
class CalibrationBin:
    """A single bin in a calibration curve."""
    bin_lower: float
    bin_upper: float
    avg_confidence: float
    avg_accuracy: float
    count: int


@dataclass
class CalibrationReport:
    """Full calibration analysis of a judge."""
    bins: list[CalibrationBin] = field(default_factory=list)
    expected_calibration_error: float = 0.0  # ECE
    max_calibration_error: float = 0.0  # MCE
    total_samples: int = 0
    overconfidence_ratio: float = 0.0  # fraction of bins where confidence > accuracy

    def to_dict(self) -> dict[str, Any]:
        return {
            "ece": round(self.expected_calibration_error, 4),
            "mce": round(self.max_calibration_error, 4),
            "total_samples": self.total_samples,
            "overconfidence_ratio": round(self.overconfidence_ratio, 4),
            "bins": [
                {
                    "range": [round(b.bin_lower, 2), round(b.bin_upper, 2)],
                    "avg_confidence": round(b.avg_confidence, 4),
                    "avg_accuracy": round(b.avg_accuracy, 4),
                    "count": b.count,
                }
                for b in self.bins
            ],
        }
