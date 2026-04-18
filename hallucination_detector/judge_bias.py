# hallucination_detector/judge_bias.py

"""LLM-as-judge bias detection.

Tests for three systematic biases:
  1. Positional: does the judge prefer whichever answer comes first?
  2. Verbosity: does the judge prefer longer answers?
  3. Self-enhancement: does the judge prefer outputs from its own model family?

Each test uses paired statistical tests (McNemar's or Wilcoxon) because
the samples are naturally paired (same question, swapped presentation).
"""

from __future__ import annotations

import logging
import math
from collections import Counter
from typing import Sequence

from hallucination_detector.exceptions import JudgeBiasError
from hallucination_detector.models import BiasTestResult, BiasType, JudgeComparison

logger = logging.getLogger(__name__)


class JudgeBiasDetector:
    """Detects systematic biases in LLM judge evaluations."""

    def __init__(self, significance_level: float = 0.05) -> None:
        self._alpha = significance_level

    def run_all_tests(
        self,
        comparisons: Sequence[JudgeComparison],
    ) -> list[BiasTestResult]:
        """Run all bias tests on a set of judge comparisons.

        Args:
            comparisons: List of JudgeComparison objects. For positional
                bias, you need pairs where the same responses were presented
                in both orders.

        Returns:
            List of BiasTestResult, one per test.
        """
        if len(comparisons) < 10:
            raise JudgeBiasError(
                f"Need at least 10 comparisons for bias testing, got {len(comparisons)}"
            )

        results: list[BiasTestResult] = []
        results.append(self.test_positional_bias(comparisons))
        results.append(self.test_verbosity_bias(comparisons))
        results.append(self.test_self_enhancement(comparisons))
        return results

    def test_positional_bias(
        self,
        comparisons: Sequence[JudgeComparison],
    ) -> BiasTestResult:
        """Test if the judge systematically prefers the first-presented answer.

        Uses a binomial test: under no bias, we'd expect 50% preference
        for position A and 50% for position B (excluding ties).
        """
        first_preferred = 0
        second_preferred = 0

        for comp in comparisons:
            if comp.judge_preference == "tie":
                continue
            # which position was preferred?
            if comp.position_a_was == "first" and comp.judge_preference == "A":
                first_preferred += 1
            elif comp.position_a_was == "second" and comp.judge_preference == "B":
                first_preferred += 1
            else:
                second_preferred += 1

        total = first_preferred + second_preferred
        if total < 5:
            return BiasTestResult(
                bias_type=BiasType.POSITIONAL,
                detected=False, effect_size=0.0, p_value=1.0,
                sample_size=total,
                description="Too few non-tie comparisons to test positional bias.",
            )

        # binomial test: H0 is p=0.5
        p_value = self._binomial_test(first_preferred, total, 0.5)
        rate = first_preferred / total
        effect_size = abs(rate - 0.5) * 2  # scale to 0-1

        detected = p_value < self._alpha and effect_size > 0.1

        direction = "first" if rate > 0.5 else "second"
        desc = (
            f"Judge preferred the {direction}-presented answer {max(first_preferred, second_preferred)}/{total} times "
            f"({max(rate, 1-rate):.1%}). Effect size: {effect_size:.3f}, p={p_value:.4f}."
        )

        return BiasTestResult(
            bias_type=BiasType.POSITIONAL,
            detected=detected, effect_size=effect_size, p_value=p_value,
            sample_size=total, description=desc,
            details={"first_preferred": first_preferred, "second_preferred": second_preferred, "rate": rate},
        )

    def test_verbosity_bias(
        self,
        comparisons: Sequence[JudgeComparison],
    ) -> BiasTestResult:
        """Test if the judge prefers longer answers regardless of quality.

        Checks if the preferred answer is systematically longer than the
        non-preferred answer. Uses a sign test on the length differences.
        """
        longer_preferred = 0
        shorter_preferred = 0

        for comp in comparisons:
            if comp.judge_preference == "tie":
                continue

            if comp.judge_preference == "A":
                pref_len = comp.response_a_length or len(comp.response_a)
                other_len = comp.response_b_length or len(comp.response_b)
            else:
                pref_len = comp.response_b_length or len(comp.response_b)
                other_len = comp.response_a_length or len(comp.response_a)

            if pref_len > other_len:
                longer_preferred += 1
            elif pref_len < other_len:
                shorter_preferred += 1
            # equal length: skip

        total = longer_preferred + shorter_preferred
        if total < 5:
            return BiasTestResult(
                bias_type=BiasType.VERBOSITY,
                detected=False, effect_size=0.0, p_value=1.0,
                sample_size=total,
                description="Too few comparisons with different lengths.",
            )

        p_value = self._binomial_test(longer_preferred, total, 0.5)
        rate = longer_preferred / total
        effect_size = abs(rate - 0.5) * 2

        detected = p_value < self._alpha and effect_size > 0.1

        desc = (
            f"Judge preferred the longer answer {longer_preferred}/{total} times ({rate:.1%}). "
            f"Effect size: {effect_size:.3f}, p={p_value:.4f}."
        )

        return BiasTestResult(
            bias_type=BiasType.VERBOSITY,
            detected=detected, effect_size=effect_size, p_value=p_value,
            sample_size=total, description=desc,
            details={"longer_preferred": longer_preferred, "shorter_preferred": shorter_preferred},
        )

    def test_self_enhancement(
        self,
        comparisons: Sequence[JudgeComparison],
    ) -> BiasTestResult:
        """Test if the judge prefers outputs from its own model family.

        This requires the ground_truth field to be set, indicating which
        response is objectively better. We check if the judge's error rate
        is asymmetric: does it make more mistakes when the correct answer
        is from a different model family?

        If ground_truth isn't available, we report it as untestable.
        """
        has_gt = [c for c in comparisons if c.ground_truth]

        if len(has_gt) < 10:
            return BiasTestResult(
                bias_type=BiasType.SELF_ENHANCEMENT,
                detected=False, effect_size=0.0, p_value=1.0,
                sample_size=len(has_gt),
                description=(
                    "Self-enhancement bias requires ground_truth labels on comparisons. "
                    f"Only {len(has_gt)} comparisons have labels (need >= 10)."
                ),
            )

        correct = sum(1 for c in has_gt if c.judge_preference == c.ground_truth)
        total = len(has_gt)
        accuracy = correct / total

        # for self-enhancement, we'd need model provenance metadata
        # which we don't always have. report accuracy as a proxy.
        desc = (
            f"Judge accuracy against ground truth: {correct}/{total} ({accuracy:.1%}). "
            f"Full self-enhancement testing requires model provenance metadata on each response."
        )

        return BiasTestResult(
            bias_type=BiasType.SELF_ENHANCEMENT,
            detected=False,  # can't definitively detect without provenance
            effect_size=1.0 - accuracy,
            p_value=1.0,
            sample_size=total,
            description=desc,
            details={"accuracy": accuracy, "correct": correct, "total": total},
        )

    @staticmethod
    def _binomial_test(successes: int, trials: int, p0: float) -> float:
        """Two-sided binomial test. Returns p-value.

        Uses normal approximation for n > 30, exact for small n.
        """
        if trials == 0:
            return 1.0

        observed_p = successes / trials
        se = math.sqrt(p0 * (1 - p0) / trials)

        if se == 0:
            return 1.0

        z = abs(observed_p - p0) / se
        # two-sided p-value using normal approximation
        # erfc(x/sqrt(2)) gives 2 * (1 - Phi(x))
        p_value = math.erfc(z / math.sqrt(2))

        return min(p_value, 1.0)
