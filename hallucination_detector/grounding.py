# hallucination_detector/grounding.py

"""Factual grounding checker.

Takes a source document and an LLM response, extracts claims from
the response, and checks each claim against the source for support.

The scoring combines three signals:
  1. Semantic similarity (embedding distance to closest source span)
  2. Entity/number overlap (did the LLM change any facts?)
  3. Numerical accuracy (did it get the numbers right?)

Each signal alone has blind spots. Together they're pretty reliable.
"""

from __future__ import annotations

import logging
import math
from typing import Sequence

import numpy as np

from hallucination_detector.claim_extractor import ClaimExtractor
from hallucination_detector.exceptions import GroundingError
from hallucination_detector.metrics import (
    batch_semantic_similarity,
    entity_overlap,
    numerical_accuracy,
)
from hallucination_detector.models import (
    Claim,
    DocumentGroundingReport,
    GroundingLabel,
    GroundingResult,
)

logger = logging.getLogger(__name__)

# thresholds tuned on a mix of FactScore and HaluEval data
# these are conservative - favor flagging over missing
_SIM_THRESHOLD_SUPPORTED = 0.75
_SIM_THRESHOLD_CONTRADICTED = 0.45
_ENTITY_THRESHOLD = 0.5
_NUMERICAL_THRESHOLD = 0.8

# bootstrap params
_BOOTSTRAP_ITERATIONS = 1000
_BOOTSTRAP_CI = 0.95


class GroundingChecker:
    """Checks LLM response claims against source documents."""

    def __init__(
        self,
        sim_threshold_supported: float = _SIM_THRESHOLD_SUPPORTED,
        sim_threshold_contradicted: float = _SIM_THRESHOLD_CONTRADICTED,
        claim_extractor: ClaimExtractor | None = None,
    ) -> None:
        self._sim_supported = sim_threshold_supported
        self._sim_contradicted = sim_threshold_contradicted
        self._extractor = claim_extractor or ClaimExtractor()

    def check(
        self,
        source: str,
        response: str,
    ) -> DocumentGroundingReport:
        """Check all claims in a response against a source document.

        Args:
            source: The ground truth / source document.
            response: The LLM-generated response to verify.

        Returns:
            DocumentGroundingReport with per-claim results and overall score.

        Raises:
            GroundingError: If the check fails.
        """
        if not source.strip():
            raise GroundingError("Source document is empty")
        if not response.strip():
            raise GroundingError("Response is empty")

        try:
            claims = self._extractor.extract(response)
            if not claims:
                return DocumentGroundingReport(
                    source_text=source,
                    response_text=response,
                    overall_score=1.0,  # no claims = nothing to hallucinate
                )

            # split source into sentences for matching
            source_spans = self._split_source(source)

            # batch compute similarity for efficiency
            claim_texts = [c.text for c in claims]
            sim_matrix = batch_semantic_similarity(claim_texts, source_spans)

            # score each claim
            results: list[GroundingResult] = []
            for i, claim in enumerate(claims):
                result = self._score_claim(claim, source, source_spans, sim_matrix[i])
                results.append(result)

            # compute overall scores
            supported_count = sum(1 for r in results if r.label == GroundingLabel.SUPPORTED)
            overall_score = supported_count / len(results) if results else 1.0
            hallucination_rate = 1.0 - overall_score

            ci_lower, ci_upper = self._bootstrap_ci(results)

            return DocumentGroundingReport(
                source_text=source,
                response_text=response,
                claims=results,
                overall_score=overall_score,
                hallucination_rate=hallucination_rate,
                ci_lower=ci_lower,
                ci_upper=ci_upper,
            )

        except GroundingError:
            raise
        except Exception as e:
            raise GroundingError(f"Grounding check failed: {e}") from e

    def check_batch(
        self,
        pairs: Sequence[tuple[str, str]],
    ) -> list[DocumentGroundingReport]:
        """Check multiple (source, response) pairs.

        Args:
            pairs: List of (source_text, response_text) tuples.

        Returns:
            List of DocumentGroundingReport, one per pair.
        """
        return [self.check(source, response) for source, response in pairs]

    def _split_source(self, source: str) -> list[str]:
        """Split source into spans for matching."""
        import re
        # split on sentence boundaries
        spans = re.split(r"(?<=[.!?])\s+", source)
        # filter out very short spans
        return [s.strip() for s in spans if len(s.strip()) > 10]

    def _score_claim(
        self,
        claim: Claim,
        full_source: str,
        source_spans: list[str],
        similarities: list[float],
    ) -> GroundingResult:
        """Score a single claim against the source."""
        # find best matching source span
        if similarities:
            best_idx = int(np.argmax(similarities))
            best_sim = similarities[best_idx]
            best_span = source_spans[best_idx] if best_idx < len(source_spans) else ""
        else:
            best_sim = 0.0
            best_span = ""

        # entity overlap between claim and source
        ent_overlap = entity_overlap(claim.text, full_source)

        # numerical accuracy
        num_accuracy = numerical_accuracy(claim.text, full_source)

        # combined scoring
        label, confidence, explanation = self._classify_claim(
            best_sim, ent_overlap, num_accuracy, claim.text, best_span,
        )

        return GroundingResult(
            claim=claim,
            label=label,
            confidence=confidence,
            similarity_score=best_sim,
            entity_overlap=ent_overlap,
            explanation=explanation,
        )

    def _classify_claim(
        self,
        similarity: float,
        ent_overlap: float,
        num_accuracy: float,
        claim_text: str,
        best_source_span: str,
    ) -> tuple[GroundingLabel, float, str]:
        """Classify a claim as supported, contradicted, or unverifiable.

        The logic here is intentionally conservative. We'd rather flag
        something as unverifiable than falsely label it as supported.
        """
        # high similarity + good entity/number match = supported
        if similarity >= self._sim_supported and ent_overlap >= _ENTITY_THRESHOLD and num_accuracy >= _NUMERICAL_THRESHOLD:
            confidence = min(similarity, ent_overlap, num_accuracy)
            return GroundingLabel.SUPPORTED, confidence, f"Claim is well-supported by: '{best_source_span[:80]}...'"

        # high similarity but numbers don't match = contradicted
        if similarity >= self._sim_contradicted and num_accuracy < _NUMERICAL_THRESHOLD:
            confidence = 1.0 - num_accuracy
            return GroundingLabel.CONTRADICTED, confidence, f"Similar topic found but numerical values differ from source."

        # high similarity but entities differ = contradicted
        if similarity >= self._sim_contradicted and ent_overlap < _ENTITY_THRESHOLD:
            confidence = 1.0 - ent_overlap
            return GroundingLabel.CONTRADICTED, confidence, f"Related content found but key entities differ from source."

        # low similarity to everything = unverifiable
        if similarity < self._sim_contradicted:
            confidence = 1.0 - similarity
            return GroundingLabel.UNVERIFIABLE, confidence, f"No matching content found in source document."

        # ambiguous zone
        avg_score = (similarity + ent_overlap + num_accuracy) / 3
        if avg_score >= 0.65:
            return GroundingLabel.SUPPORTED, avg_score, f"Partially supported (composite score: {avg_score:.2f})"
        else:
            return GroundingLabel.UNVERIFIABLE, 1.0 - avg_score, f"Insufficient evidence in source (composite: {avg_score:.2f})"

    def _bootstrap_ci(
        self,
        results: list[GroundingResult],
    ) -> tuple[float, float]:
        """Compute bootstrap confidence interval for hallucination rate."""
        if len(results) < 2:
            rate = sum(1 for r in results if r.is_hallucinated) / max(len(results), 1)
            return rate, rate

        is_hallucinated = np.array([1.0 if r.is_hallucinated else 0.0 for r in results])
        n = len(is_hallucinated)
        rng = np.random.default_rng(seed=42)

        bootstrap_rates: list[float] = []
        for _ in range(_BOOTSTRAP_ITERATIONS):
            sample = rng.choice(is_hallucinated, size=n, replace=True)
            bootstrap_rates.append(float(np.mean(sample)))

        alpha = (1 - _BOOTSTRAP_CI) / 2
        lower = float(np.quantile(bootstrap_rates, alpha))
        upper = float(np.quantile(bootstrap_rates, 1 - alpha))

        return lower, upper
