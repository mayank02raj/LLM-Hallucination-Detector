# hallucination_detector/calibration.py

"""Calibration analysis for LLM judges.

A well-calibrated judge's confidence scores should predict accuracy:
when it says "90% confident," it should be correct ~90% of the time.
Most LLMs are badly miscalibrated, usually overconfident.

We compute:
  - Expected Calibration Error (ECE): average gap between confidence and accuracy
  - Maximum Calibration Error (MCE): worst single-bin gap
  - Reliability diagrams: visual check of calibration quality
"""

from __future__ import annotations

import logging
from typing import Sequence

from hallucination_detector.exceptions import CalibrationError
from hallucination_detector.models import CalibrationBin, CalibrationReport

logger = logging.getLogger(__name__)


class CalibrationAnalyzer:
    """Computes calibration metrics for LLM judge confidence scores."""

    def __init__(self, n_bins: int = 10) -> None:
        if n_bins < 2:
            raise ValueError("Need at least 2 bins")
        self._n_bins = n_bins

    def analyze(
        self,
        confidences: Sequence[float],
        correctness: Sequence[bool],
    ) -> CalibrationReport:
        """Compute calibration metrics.

        Args:
            confidences: Model's confidence scores (0-1) for each prediction.
            correctness: Whether each prediction was actually correct.

        Returns:
            CalibrationReport with ECE, MCE, and per-bin stats.

        Raises:
            CalibrationError: If inputs are invalid.
        """
        if len(confidences) != len(correctness):
            raise CalibrationError(
                f"Length mismatch: {len(confidences)} confidences vs {len(correctness)} correctness labels"
            )

        if len(confidences) < self._n_bins:
            raise CalibrationError(
                f"Need at least {self._n_bins} samples for {self._n_bins} bins, got {len(confidences)}"
            )

        # validate ranges
        for i, c in enumerate(confidences):
            if not 0.0 <= c <= 1.0:
                raise CalibrationError(f"Confidence at index {i} is {c}, must be in [0, 1]")

        bins = self._compute_bins(list(confidences), list(correctness))
        ece = self._compute_ece(bins, len(confidences))
        mce = self._compute_mce(bins)

        overconfident_bins = sum(
            1 for b in bins if b.count > 0 and b.avg_confidence > b.avg_accuracy
        )
        nonempty_bins = sum(1 for b in bins if b.count > 0)
        overconfidence_ratio = overconfident_bins / max(nonempty_bins, 1)

        return CalibrationReport(
            bins=bins,
            expected_calibration_error=ece,
            max_calibration_error=mce,
            total_samples=len(confidences),
            overconfidence_ratio=overconfidence_ratio,
        )

    def _compute_bins(
        self,
        confidences: list[float],
        correctness: list[bool],
    ) -> list[CalibrationBin]:
        """Assign samples to equal-width bins and compute per-bin stats."""
        bin_width = 1.0 / self._n_bins
        bins: list[CalibrationBin] = []

        for b in range(self._n_bins):
            lower = b * bin_width
            upper = (b + 1) * bin_width

            # find samples in this bin
            # last bin includes upper bound
            if b == self._n_bins - 1:
                indices = [i for i, c in enumerate(confidences) if lower <= c <= upper]
            else:
                indices = [i for i, c in enumerate(confidences) if lower <= c < upper]

            if not indices:
                bins.append(CalibrationBin(
                    bin_lower=lower, bin_upper=upper,
                    avg_confidence=0.0, avg_accuracy=0.0, count=0,
                ))
                continue

            bin_confidences = [confidences[i] for i in indices]
            bin_correct = [1.0 if correctness[i] else 0.0 for i in indices]

            bins.append(CalibrationBin(
                bin_lower=lower,
                bin_upper=upper,
                avg_confidence=sum(bin_confidences) / len(bin_confidences),
                avg_accuracy=sum(bin_correct) / len(bin_correct),
                count=len(indices),
            ))

        return bins

    def _compute_ece(self, bins: list[CalibrationBin], total: int) -> float:
        """Expected Calibration Error: weighted average of per-bin gaps."""
        if total == 0:
            return 0.0

        ece = 0.0
        for b in bins:
            if b.count == 0:
                continue
            gap = abs(b.avg_accuracy - b.avg_confidence)
            ece += (b.count / total) * gap

        return ece

    def _compute_mce(self, bins: list[CalibrationBin]) -> float:
        """Maximum Calibration Error: worst single-bin gap."""
        gaps = [
            abs(b.avg_accuracy - b.avg_confidence)
            for b in bins if b.count > 0
        ]
        return max(gaps) if gaps else 0.0
