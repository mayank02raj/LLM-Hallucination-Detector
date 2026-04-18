# hallucination_detector/cli.py

"""Command-line interface."""

from __future__ import annotations

import argparse
import json
import logging
import sys

from hallucination_detector import __version__
from hallucination_detector.calibration import CalibrationAnalyzer
from hallucination_detector.grounding import GroundingChecker
from hallucination_detector.judge_bias import JudgeBiasDetector
from hallucination_detector.models import JudgeComparison

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="LLM Hallucination Detector")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--verbose", "-v", action="store_true")

    sub = parser.add_subparsers(dest="command", help="Available commands")

    # check command
    check_parser = sub.add_parser("check", help="Check response against source")
    check_parser.add_argument("--source", "-s", required=True, help="Source text or file path")
    check_parser.add_argument("--response", "-r", required=True, help="LLM response text or file path")
    check_parser.add_argument("--json", action="store_true", help="Output as JSON")

    # judge-bias command
    bias_parser = sub.add_parser("judge-bias", help="Run judge bias analysis")
    bias_parser.add_argument("--dataset", "-d", required=True, help="JSONL file with judge comparisons")

    # calibration command
    cal_parser = sub.add_parser("calibration", help="Analyze judge calibration")
    cal_parser.add_argument("--dataset", "-d", required=True, help="JSONL file with confidence + correctness")
    cal_parser.add_argument("--bins", type=int, default=10, help="Number of calibration bins")

    # dashboard command
    sub.add_parser("dashboard", help="Launch Streamlit dashboard")

    return parser


def _read_text(value: str) -> str:
    """Read text from a string or file path."""
    import os
    if os.path.isfile(value):
        with open(value) as f:
            return f.read()
    return value


def run(args: argparse.Namespace) -> int:
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    if args.command == "check":
        return _cmd_check(args)
    elif args.command == "judge-bias":
        return _cmd_judge_bias(args)
    elif args.command == "calibration":
        return _cmd_calibration(args)
    elif args.command == "dashboard":
        return _cmd_dashboard()
    else:
        build_parser().print_help()
        return 0


def _cmd_check(args) -> int:
    source = _read_text(args.source)
    response = _read_text(args.response)

    checker = GroundingChecker()
    report = checker.check(source, response)

    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(f"\n  Grounding Score: {report.overall_score:.1%}")
        print(f"  Hallucination Rate: {report.hallucination_rate:.1%} "
              f"(95% CI: [{report.ci_lower:.1%}, {report.ci_upper:.1%}])")
        print(f"  Claims: {report.total_claims} total, "
              f"{len(report.supported_claims)} supported, "
              f"{len(report.hallucinated_claims)} hallucinated\n")

        for r in report.claims:
            icon = "+" if not r.is_hallucinated else "x"
            print(f"  [{icon}] {r.claim.text}")
            print(f"      {r.label.value} (confidence: {r.confidence:.2f}) - {r.explanation}")
            print()

    return 0


def _cmd_judge_bias(args) -> int:
    comparisons = _load_comparisons(args.dataset)
    detector = JudgeBiasDetector()
    results = detector.run_all_tests(comparisons)

    print("\n  Judge Bias Analysis")
    print("  " + "=" * 50)
    for r in results:
        status = "DETECTED" if r.detected else "not detected"
        sig = f"p={r.p_value:.4f}" if r.p_value < 1.0 else "N/A"
        print(f"\n  {r.bias_type.value.upper()} BIAS: {status}")
        print(f"    {r.description}")
        print(f"    Effect size: {r.effect_size:.3f}, {sig}, n={r.sample_size}")

    return 0


def _cmd_calibration(args) -> int:
    data = _load_calibration_data(args.dataset)
    analyzer = CalibrationAnalyzer(n_bins=args.bins)
    report = analyzer.analyze(
        confidences=[d["confidence"] for d in data],
        correctness=[d["correct"] for d in data],
    )

    print(f"\n  Calibration Analysis (n={report.total_samples})")
    print("  " + "=" * 50)
    print(f"  ECE:  {report.expected_calibration_error:.4f}")
    print(f"  MCE:  {report.max_calibration_error:.4f}")
    print(f"  Overconfident bins: {report.overconfidence_ratio:.0%}\n")

    print("  Bin          | Confidence | Accuracy | Gap     | n")
    print("  " + "-" * 60)
    for b in report.bins:
        if b.count == 0:
            continue
        gap = abs(b.avg_confidence - b.avg_accuracy)
        direction = "+" if b.avg_confidence > b.avg_accuracy else "-"
        print(f"  [{b.bin_lower:.1f}, {b.bin_upper:.1f}) | "
              f"{b.avg_confidence:.3f}      | {b.avg_accuracy:.3f}    | "
              f"{direction}{gap:.3f}  | {b.count}")

    return 0


def _cmd_dashboard() -> int:
    try:
        import subprocess
        subprocess.run(["streamlit", "run", "hallucination_detector/dashboard.py"])
        return 0
    except FileNotFoundError:
        print("Streamlit not installed. Run: pip install streamlit")
        return 1


def _load_comparisons(path: str) -> list[JudgeComparison]:
    comparisons: list[JudgeComparison] = []
    with open(path) as f:
        for line in f:
            d = json.loads(line)
            comparisons.append(JudgeComparison(
                response_a=d.get("response_a", ""),
                response_b=d.get("response_b", ""),
                judge_preference=d.get("preference", "tie"),
                judge_confidence=d.get("confidence", 0.5),
                ground_truth=d.get("ground_truth", ""),
                response_a_length=d.get("response_a_length", len(d.get("response_a", ""))),
                response_b_length=d.get("response_b_length", len(d.get("response_b", ""))),
                position_a_was=d.get("position_a_was", "first"),
            ))
    return comparisons


def _load_calibration_data(path: str) -> list[dict]:
    data: list[dict] = []
    with open(path) as f:
        for line in f:
            data.append(json.loads(line))
    return data
