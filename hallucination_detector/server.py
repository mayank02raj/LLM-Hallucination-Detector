# hallucination_detector/server.py

"""FastAPI server for real-time hallucination scoring.

Endpoints:
  POST /check       - Score a single (source, response) pair
  POST /check/batch - Score multiple pairs
  GET  /health      - Health check
"""

from __future__ import annotations

import logging
import time
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from hallucination_detector.grounding import GroundingChecker
from hallucination_detector.exceptions import GroundingError

logger = logging.getLogger(__name__)

app = FastAPI(
    title="Hallucination Detector API",
    version="1.0.0",
    description="Score LLM outputs for factual grounding against source documents.",
)

# singleton checker -- loaded once, reused across requests
_checker = GroundingChecker()


class CheckRequest(BaseModel):
    source: str = Field(..., min_length=1, description="Ground truth / source document")
    response: str = Field(..., min_length=1, description="LLM response to verify")


class BatchCheckRequest(BaseModel):
    pairs: list[CheckRequest] = Field(..., min_length=1, max_length=50)


class ClaimResult(BaseModel):
    text: str
    label: str
    confidence: float
    similarity: float
    explanation: str


class CheckResponse(BaseModel):
    overall_score: float
    hallucination_rate: float
    confidence_interval: list[float]
    total_claims: int
    supported: int
    hallucinated: int
    claims: list[ClaimResult]
    latency_ms: float


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/check", response_model=CheckResponse)
def check_single(req: CheckRequest) -> CheckResponse:
    """Check a single response against a source document."""
    start = time.perf_counter()

    try:
        report = _checker.check(source=req.source, response=req.response)
    except GroundingError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Check failed: {e}")
        raise HTTPException(status_code=500, detail="Internal error during grounding check")

    latency = (time.perf_counter() - start) * 1000

    return CheckResponse(
        overall_score=round(report.overall_score, 4),
        hallucination_rate=round(report.hallucination_rate, 4),
        confidence_interval=[round(report.ci_lower, 4), round(report.ci_upper, 4)],
        total_claims=report.total_claims,
        supported=len(report.supported_claims),
        hallucinated=len(report.hallucinated_claims),
        claims=[
            ClaimResult(
                text=c.claim.text,
                label=c.label.value,
                confidence=round(c.confidence, 4),
                similarity=round(c.similarity_score, 4),
                explanation=c.explanation,
            )
            for c in report.claims
        ],
        latency_ms=round(latency, 2),
    )


@app.post("/check/batch")
def check_batch(req: BatchCheckRequest) -> list[CheckResponse]:
    """Check multiple (source, response) pairs."""
    results: list[CheckResponse] = []
    for pair in req.pairs:
        results.append(check_single(pair))
    return results
