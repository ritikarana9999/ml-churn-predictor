"""
Integration tests for the FastAPI prediction API.

Run:
    pytest tests/ -v
"""
import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch, MagicMock

from app.main import app

client = TestClient(app)

VALID_PAYLOAD = {
    "tenure": 24,
    "monthly_charges": 75.0,
    "total_charges": 1800.0,
    "num_products": 2,
    "support_tickets": 1,
    "avg_session_duration_mins": 22.0,
    "contract_type": "Month-to-month",
    "internet_service": "Fiber optic",
    "payment_method": "Electronic check",
}


# ── Health check ───────────────────────────────────────────────────────────────
class TestHealth:
    def test_health_returns_200(self):
        resp = client.get("/api/v1/health")
        assert resp.status_code == 200

    def test_health_response_schema(self):
        resp = client.get("/api/v1/health")
        data = resp.json()
        assert "status" in data
        assert "model_loaded" in data
        assert "model_version" in data
        assert "service" in data


# ── Predict endpoint ───────────────────────────────────────────────────────────
class TestPredict:
    def _mock_service(self, prediction=0, prob=0.15, confidence="High"):
        svc = MagicMock()
        svc.is_ready = True
        svc.version = "1.0.0"
        svc.predict.return_value = {
            "prediction": prediction,
            "churn_probability": prob,
            "confidence": confidence,
            "model_version": "1.0.0",
        }
        return svc

    def test_predict_valid_payload(self):
        with patch("app.api.routes.get_model_service") as mock_dep:
            mock_dep.return_value = self._mock_service()
            resp = client.post("/api/v1/predict", json=VALID_PAYLOAD)
        assert resp.status_code == 200
        data = resp.json()
        assert data["prediction"] in [0, 1]
        assert 0.0 <= data["churn_probability"] <= 1.0
        assert data["confidence"] in ["High", "Medium", "Low"]
        assert "churn_label" in data

    def test_predict_returns_churn(self):
        with patch("app.api.routes.get_model_service") as mock_dep:
            mock_dep.return_value = self._mock_service(prediction=1, prob=0.85)
            resp = client.post("/api/v1/predict", json=VALID_PAYLOAD)
        assert resp.status_code == 200
        assert resp.json()["prediction"] == 1
        assert resp.json()["churn_label"] == "Will Churn"

    def test_predict_missing_field_returns_422(self):
        bad_payload = VALID_PAYLOAD.copy()
        del bad_payload["tenure"]
        resp = client.post("/api/v1/predict", json=bad_payload)
        assert resp.status_code == 422

    def test_predict_invalid_contract_type_returns_422(self):
        bad_payload = {**VALID_PAYLOAD, "contract_type": "Weekly"}
        resp = client.post("/api/v1/predict", json=bad_payload)
        assert resp.status_code == 422

    def test_predict_negative_tenure_returns_422(self):
        bad_payload = {**VALID_PAYLOAD, "tenure": -5}
        resp = client.post("/api/v1/predict", json=bad_payload)
        assert resp.status_code == 422

    def test_predict_model_not_loaded_returns_503(self):
        with patch("app.api.routes.get_model_service") as mock_dep:
            svc = MagicMock()
            svc.is_ready = False
            mock_dep.return_value = svc
            resp = client.post("/api/v1/predict", json=VALID_PAYLOAD)
        assert resp.status_code == 503

    def test_root_redirects_to_docs(self):
        resp = client.get("/", follow_redirects=False)
        assert resp.status_code in [302, 307]
