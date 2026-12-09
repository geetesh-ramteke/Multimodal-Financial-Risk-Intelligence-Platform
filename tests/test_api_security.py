import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from src.api import main as api
from src.api.schemas import CreditRequest, FraudRequest, TextRequest
from src.db.database import _audit_summary


@pytest.fixture
def client():
    return TestClient(api.app)


def test_protected_endpoint_rejects_missing_api_key(client, monkeypatch):
    monkeypatch.setenv("API_KEY", "expected-secret")
    response = client.post("/extract", json={"text": "hello world"})
    assert response.status_code == 401


def test_protected_endpoint_rejects_wrong_api_key(client, monkeypatch):
    monkeypatch.setenv("API_KEY", "expected-secret")
    response = client.post(
        "/extract",
        json={"text": "hello world"},
        headers={"X-API-Key": "wrong-secret"},
    )
    assert response.status_code == 401


def test_protected_endpoint_fails_closed_when_key_is_unconfigured(client, monkeypatch):
    monkeypatch.delenv("API_KEY", raising=False)
    response = client.post(
        "/extract",
        json={"text": "hello world"},
        headers={"X-API-Key": "anything"},
    )
    assert response.status_code == 503


def test_valid_api_key_allows_extract(client, monkeypatch):
    monkeypatch.setenv("API_KEY", "expected-secret")
    monkeypatch.setattr(api, "analyze", lambda value: {"length": len(value)})
    response = client.post(
        "/extract",
        json={"text": "hello world"},
        headers={"X-API-Key": "expected-secret"},
    )
    assert response.status_code == 200
    assert response.json() == {"length": 11}


def test_health_probe_remains_public(client):
    assert client.get("/health").status_code == 200


def test_text_request_has_maximum_length():
    with pytest.raises(ValidationError):
        TextRequest(text="x" * 10001)


def test_fraud_request_rejects_oversized_description():
    with pytest.raises(ValidationError):
        FraudRequest(
            timestamp="2026-01-01T00:00:00",
            amount=10,
            merchant_category="retail",
            channel="online",
            device_type="desktop",
            is_foreign=0,
            balance_before=100,
            description="x" * 2001,
        )


def test_credit_request_rejects_non_finite_values():
    with pytest.raises(ValidationError):
        CreditRequest(
            age=30,
            annual_income=float("inf"),
            loan_amount=10000,
            term_months=36,
            credit_score=700,
            dti=0.3,
            employment_years=5,
            num_delinquencies=0,
            purpose="home",
        )


def test_audit_summary_never_persists_input_values_or_explanation():
    request = {
        "text": "account ending 1234",
        "loan_notes": "private customer details",
        "amount": 5000,
    }
    explanation = {"entities": {"account_refs": ["1234"]}, "raw_text": "private"}
    request_summary, explanation_summary = _audit_summary(request, explanation)

    assert request_summary == {
        "provided_fields": ["amount", "loan_notes", "text"]
    }
    assert explanation_summary == {"explanation_available": True}
    assert "1234" not in str(request_summary)
    assert "private" not in str(explanation_summary)
