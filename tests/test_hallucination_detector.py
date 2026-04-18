# tests/test_hallucination_detector.py

"""Tests for the hallucination detection toolkit."""

from __future__ import annotations

import math
import pytest

from hallucination_detector.calibration import CalibrationAnalyzer
from hallucination_detector.claim_extractor import ClaimExtractor
from hallucination_detector.exceptions import CalibrationError, GroundingError
from hallucination_detector.grounding import GroundingChecker
from hallucination_detector.judge_bias import JudgeBiasDetector
from hallucination_detector.metrics import (
    _jaccard_similarity,
    entity_overlap,
    numerical_accuracy,
)
from hallucination_detector.models import (
    BiasType,
    GroundingLabel,
    JudgeComparison,
)


# -- Claim Extractor --

class TestClaimExtractor:
    def test_simple_sentence(self):
        ext = ClaimExtractor()
        claims = ext.extract("The Eiffel Tower is 330 meters tall.")
        assert len(claims) >= 1
        assert any("330" in c.text for c in claims)

    def test_compound_sentence(self):
        ext = ClaimExtractor()
        claims = ext.extract(
            "The Eiffel Tower is 330 meters tall and was built in 1889."
        )
        # should split into at least 2 claims
        assert len(claims) >= 2

    def test_empty_input(self):
        ext = ClaimExtractor()
        assert ext.extract("") == []
        assert ext.extract("   ") == []

    def test_filters_opinions(self):
        ext = ClaimExtractor()
        claims = ext.extract("I think this is interesting.")
        # opinion should be filtered
        assert len(claims) == 0

    def test_filters_questions(self):
        ext = ClaimExtractor()
        claims = ext.extract("What is the height of the tower?")
        assert len(claims) == 0

    def test_multiple_sentences(self):
        text = (
            "Paris is the capital of France. "
            "The Seine river flows through the city. "
            "The Louvre houses the Mona Lisa."
        )
        ext = ClaimExtractor()
        claims = ext.extract(text)
        assert len(claims) >= 3

    def test_claim_has_source_sentence(self):
        ext = ClaimExtractor()
        claims = ext.extract("Mount Everest is 8849 meters tall.")
        assert claims[0].source_sentence != ""


# -- Metrics --

class TestMetrics:
    def test_jaccard_identical(self):
        assert _jaccard_similarity("hello world", "hello world") == 1.0

    def test_jaccard_disjoint(self):
        assert _jaccard_similarity("hello world", "foo bar") == 0.0

    def test_jaccard_partial(self):
        sim = _jaccard_similarity("the cat sat", "the cat ran")
        assert 0.3 < sim < 0.8

    def test_jaccard_empty(self):
        assert _jaccard_similarity("", "hello") == 0.0

    def test_entity_overlap_full(self):
        # all entities in text_a appear in text_b
        score = entity_overlap(
            "Built in 1889, the tower is 330 meters tall",
            "The Eiffel Tower was constructed in 1889 and stands 330 meters high",
        )
        assert score > 0.5

    def test_entity_overlap_mismatch(self):
        score = entity_overlap(
            "The tower is 350 meters tall",
            "The tower is 330 meters tall",
        )
        # 350 vs 330 should reduce overlap
        assert score < 1.0

    def test_entity_overlap_no_entities(self):
        # no entities = returns 1.0 (nothing to check)
        assert entity_overlap("is tall", "is short") == 1.0

    def test_numerical_accuracy_match(self):
        assert numerical_accuracy("height is 330 meters", "the tower is 330 meters") == 1.0

    def test_numerical_accuracy_mismatch(self):
        assert numerical_accuracy("height is 350 meters", "the tower is 330 meters") == 0.0

    def test_numerical_accuracy_no_numbers(self):
        assert numerical_accuracy("the tower is tall", "the tower is tall") == 1.0

    def test_numerical_accuracy_partial(self):
        score = numerical_accuracy("built in 1889, height 350m", "built in 1889, height 330m")
        assert 0.3 < score < 0.7  # 1889 matches, 350 doesn't


# -- Grounding Checker --

class TestGroundingChecker:
    def test_fully_supported(self):
        checker = GroundingChecker()
        report = checker.check(
            source="The Eiffel Tower is 330 meters tall and was built in 1889 in Paris.",
            response="The Eiffel Tower is 330 meters tall.",
        )
        assert report.overall_score > 0.5
        assert report.total_claims >= 1

    def test_contradicted_numbers(self):
        checker = GroundingChecker()
        report = checker.check(
            source="The Eiffel Tower is 330 meters tall and was built in 1889.",
            response="The Eiffel Tower is 500 meters tall and was built in 1920.",
        )
        # should detect the number mismatches
        assert report.hallucination_rate > 0

    def test_unverifiable_claim(self):
        checker = GroundingChecker()
        report = checker.check(
            source="The Eiffel Tower is in Paris.",
            response="The Eiffel Tower was designed by aliens from Mars.",
        )
        assert report.hallucination_rate > 0.5

    def test_empty_source_raises(self):
        checker = GroundingChecker()
        with pytest.raises(GroundingError):
            checker.check(source="", response="Something.")

    def test_empty_response_raises(self):
        checker = GroundingChecker()
        with pytest.raises(GroundingError):
            checker.check(source="Something.", response="")

    def test_confidence_interval(self):
        checker = GroundingChecker()
        report = checker.check(
            source="A is B. C is D. E is F. G is H. I is J.",
            response="A is B. C is D. E is wrong. G is wrong. I is wrong.",
        )
        assert report.ci_lower <= report.hallucination_rate <= report.ci_upper

    def test_batch_check(self):
        checker = GroundingChecker()
        pairs = [
            ("A is B.", "A is B."),
            ("X is Y.", "X is Z."),
        ]
        reports = checker.check_batch(pairs)
        assert len(reports) == 2

    def test_report_to_dict(self):
        checker = GroundingChecker()
        report = checker.check(
            source="Python was created by Guido van Rossum.",
            response="Python was created by Guido van Rossum.",
        )
        d = report.to_dict()
        assert "overall_score" in d
        assert "claims" in d


# -- Judge Bias --

class TestJudgeBias:
    def _make_comparisons(self, n: int, first_bias: float = 0.5) -> list[JudgeComparison]:
        """Generate synthetic comparisons with controllable positional bias."""
        import random
        rng = random.Random(42)
        comps = []
        for i in range(n):
            prefer_first = rng.random() < first_bias
            comps.append(JudgeComparison(
                response_a=f"Response A {i}",
                response_b=f"Response B {i} with extra words to make it longer",
                judge_preference="A" if prefer_first else "B",
                judge_confidence=rng.uniform(0.5, 1.0),
                position_a_was="first",
                response_a_length=20,
                response_b_length=50,
            ))
        return comps

    def test_no_bias_detected(self):
        comps = self._make_comparisons(100, first_bias=0.5)
        detector = JudgeBiasDetector()
        result = detector.test_positional_bias(comps)
        assert not result.detected

    def test_strong_positional_bias(self):
        comps = self._make_comparisons(100, first_bias=0.85)
        detector = JudgeBiasDetector()
        result = detector.test_positional_bias(comps)
        assert result.detected
        assert result.effect_size > 0.3

    def test_verbosity_bias(self):
        # make judge always prefer longer answer
        comps = []
        for i in range(50):
            comps.append(JudgeComparison(
                response_a="short",
                response_b="this is a much longer response with lots of detail",
                judge_preference="B",
                response_a_length=5,
                response_b_length=50,
                position_a_was="first",
            ))
        detector = JudgeBiasDetector()
        result = detector.test_verbosity_bias(comps)
        assert result.detected

    def test_too_few_comparisons(self):
        detector = JudgeBiasDetector()
        with pytest.raises(Exception):
            detector.run_all_tests([])

    def test_all_tests_return_three_results(self):
        comps = self._make_comparisons(50)
        detector = JudgeBiasDetector()
        results = detector.run_all_tests(comps)
        assert len(results) == 3
        assert {r.bias_type for r in results} == {BiasType.POSITIONAL, BiasType.VERBOSITY, BiasType.SELF_ENHANCEMENT}


# -- Calibration --

class TestCalibration:
    def test_perfect_calibration(self):
        # confidence matches accuracy exactly
        confidences = [0.1] * 10 + [0.5] * 10 + [0.9] * 10
        correctness = [False] * 9 + [True] * 1 + [False] * 5 + [True] * 5 + [True] * 9 + [False] * 1
        analyzer = CalibrationAnalyzer(n_bins=5)
        report = analyzer.analyze(confidences, correctness)
        assert report.expected_calibration_error < 0.15

    def test_overconfident_model(self):
        # always says 0.95 but is only right 50% of the time
        confidences = [0.95] * 100
        correctness = [True, False] * 50
        analyzer = CalibrationAnalyzer(n_bins=10)
        report = analyzer.analyze(confidences, correctness)
        assert report.expected_calibration_error > 0.3
        assert report.overconfidence_ratio > 0.5

    def test_length_mismatch_raises(self):
        analyzer = CalibrationAnalyzer()
        with pytest.raises(CalibrationError):
            analyzer.analyze([0.5, 0.6], [True])

    def test_invalid_confidence_raises(self):
        analyzer = CalibrationAnalyzer()
        with pytest.raises(CalibrationError):
            analyzer.analyze([1.5], [True])

    def test_report_to_dict(self):
        confidences = [0.3] * 20 + [0.7] * 20
        correctness = [True] * 10 + [False] * 10 + [True] * 15 + [False] * 5
        analyzer = CalibrationAnalyzer(n_bins=5)
        report = analyzer.analyze(confidences, correctness)
        d = report.to_dict()
        assert "ece" in d
        assert "bins" in d


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
