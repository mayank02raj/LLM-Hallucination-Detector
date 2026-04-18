# hallucination_detector/dashboard.py

"""Streamlit dashboard for interactive hallucination analysis.

Run with: streamlit run hallucination_detector/dashboard.py
"""

from __future__ import annotations

import json

import streamlit as st

from hallucination_detector.calibration import CalibrationAnalyzer
from hallucination_detector.grounding import GroundingChecker
from hallucination_detector.judge_bias import JudgeBiasDetector
from hallucination_detector.models import JudgeComparison

st.set_page_config(page_title="Hallucination Detector", layout="wide")
st.title("LLM Hallucination Detector")

tab_ground, tab_bias, tab_cal = st.tabs(["Grounding Check", "Judge Bias", "Calibration"])

# -- Grounding Check Tab --

with tab_ground:
    st.header("Factual Grounding Check")
    st.markdown("Paste a source document and an LLM response to check for hallucinations.")

    col1, col2 = st.columns(2)
    with col1:
        source = st.text_area("Source Document", height=200, placeholder="Paste ground truth here...")
    with col2:
        response = st.text_area("LLM Response", height=200, placeholder="Paste LLM output here...")

    if st.button("Check Grounding", type="primary"):
        if not source.strip() or not response.strip():
            st.error("Both fields are required.")
        else:
            with st.spinner("Analyzing claims..."):
                checker = GroundingChecker()
                report = checker.check(source, response)

            # summary metrics
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Grounding Score", f"{report.overall_score:.1%}")
            m2.metric("Hallucination Rate", f"{report.hallucination_rate:.1%}")
            m3.metric("Total Claims", report.total_claims)
            m4.metric("Hallucinated", len(report.hallucinated_claims))

            st.markdown(
                f"**95% CI for hallucination rate:** "
                f"[{report.ci_lower:.1%}, {report.ci_upper:.1%}]"
            )

            # per-claim breakdown
            st.subheader("Per-Claim Results")
            for r in report.claims:
                icon = "white_check_mark" if not r.is_hallucinated else "x"
                color = "green" if not r.is_hallucinated else "red"
                with st.expander(f":{icon}: {r.claim.text}", expanded=r.is_hallucinated):
                    st.markdown(f"**Label:** :{color}[{r.label.value}]")
                    st.markdown(f"**Confidence:** {r.confidence:.2f}")
                    st.markdown(f"**Similarity to source:** {r.similarity_score:.3f}")
                    st.markdown(f"**Explanation:** {r.explanation}")

# -- Judge Bias Tab --

with tab_bias:
    st.header("Judge Bias Analysis")
    st.markdown("Upload a JSONL file with judge comparisons to test for systematic biases.")

    uploaded = st.file_uploader("Upload comparisons JSONL", type=["jsonl", "json"])

    if uploaded is not None:
        lines = uploaded.read().decode("utf-8").strip().split("\n")
        comparisons = []
        for line in lines:
            d = json.loads(line)
            comparisons.append(JudgeComparison(
                response_a=d.get("response_a", ""),
                response_b=d.get("response_b", ""),
                judge_preference=d.get("preference", "tie"),
                judge_confidence=d.get("confidence", 0.5),
                ground_truth=d.get("ground_truth", ""),
                response_a_length=len(d.get("response_a", "")),
                response_b_length=len(d.get("response_b", "")),
                position_a_was=d.get("position_a_was", "first"),
            ))

        st.info(f"Loaded {len(comparisons)} comparisons")

        if st.button("Run Bias Tests", type="primary"):
            detector = JudgeBiasDetector()
            try:
                results = detector.run_all_tests(comparisons)
                for r in results:
                    status = "DETECTED" if r.detected else "Not detected"
                    icon = "warning" if r.detected else "white_check_mark"
                    with st.expander(f":{icon}: {r.bias_type.value.replace('_', ' ').title()} Bias -- {status}"):
                        st.markdown(r.description)
                        st.markdown(f"**Effect size:** {r.effect_size:.3f}")
                        st.markdown(f"**p-value:** {r.p_value:.4f}")
                        st.markdown(f"**Sample size:** {r.sample_size}")
            except Exception as e:
                st.error(str(e))

# -- Calibration Tab --

with tab_cal:
    st.header("Calibration Analysis")
    st.markdown("Upload a JSONL file with `confidence` and `correct` fields.")

    cal_uploaded = st.file_uploader("Upload calibration JSONL", type=["jsonl", "json"], key="cal")
    n_bins = st.slider("Number of bins", 5, 20, 10)

    if cal_uploaded is not None:
        lines = cal_uploaded.read().decode("utf-8").strip().split("\n")
        data = [json.loads(line) for line in lines]

        confidences = [d["confidence"] for d in data]
        correctness = [d["correct"] for d in data]

        st.info(f"Loaded {len(data)} samples")

        if st.button("Analyze Calibration", type="primary"):
            analyzer = CalibrationAnalyzer(n_bins=n_bins)
            try:
                report = analyzer.analyze(confidences, correctness)

                m1, m2, m3 = st.columns(3)
                m1.metric("ECE", f"{report.expected_calibration_error:.4f}")
                m2.metric("MCE", f"{report.max_calibration_error:.4f}")
                m3.metric("Overconfident Bins", f"{report.overconfidence_ratio:.0%}")

                # reliability diagram as a simple table
                st.subheader("Reliability Diagram")
                rows = []
                for b in report.bins:
                    if b.count == 0:
                        continue
                    gap = b.avg_confidence - b.avg_accuracy
                    rows.append({
                        "Bin": f"[{b.bin_lower:.1f}, {b.bin_upper:.1f})",
                        "Avg Confidence": round(b.avg_confidence, 3),
                        "Avg Accuracy": round(b.avg_accuracy, 3),
                        "Gap": round(gap, 3),
                        "Count": b.count,
                    })
                st.dataframe(rows, use_container_width=True)

            except Exception as e:
                st.error(str(e))
