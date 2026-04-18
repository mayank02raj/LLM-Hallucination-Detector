# tests/test_server.py

"""Tests for the FastAPI server."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from hallucination_detector.server import app

client = TestClient(app)


class TestServer:
    def test_health(self):
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"

    def test_check_supported(self):
        resp = client.post("/check", json={
            "source": "The Eiffel Tower is 330 meters tall and was built in 1889.",
            "response": "The Eiffel Tower is 330 meters tall.",
        })
        assert resp.status_code == 200
        data = resp.json()
        assert "overall_score" in data
        assert "claims" in data
        assert data["total_claims"] >= 1
        assert data["latency_ms"] > 0

    def test_check_hallucinated(self):
        resp = client.post("/check", json={
            "source": "The Eiffel Tower is 330 meters tall.",
            "response": "The Eiffel Tower is 500 meters tall and was built on Mars.",
        })
        assert resp.status_code == 200
        data = resp.json()
        assert data["hallucinated"] > 0

    def test_check_empty_source_fails(self):
        resp = client.post("/check", json={
            "source": "",
            "response": "Something.",
        })
        assert resp.status_code == 422  # pydantic validation

    def test_check_empty_response_fails(self):
        resp = client.post("/check", json={
            "source": "Something.",
            "response": "",
        })
        assert resp.status_code == 422

    def test_batch_check(self):
        resp = client.post("/check/batch", json={
            "pairs": [
                {"source": "A is B.", "response": "A is B."},
                {"source": "X is Y.", "response": "X is Z."},
            ]
        })
        assert resp.status_code == 200
        data = resp.json()
        assert len(data) == 2
