import numpy as np
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression

from src.api.main import app
from src.api.router_service import CHEAP_MODEL, STRONG_MODEL, calibrate_prob

client = TestClient(app)


def test_health():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_route_english():
    resp = client.post(
        "/route",
        json={"prompt": "What is the capital of France?", "threshold": 0.52},
    )
    assert resp.status_code == 200
    body = resp.json()

    expected_keys = {
        "model",
        "tier",
        "prob_cheap",
        "raw_prob",
        "threshold",
        "out_of_distribution",
        "latency_ms",
    }
    assert set(body.keys()) == expected_keys
    assert body["out_of_distribution"] is False
    assert 0.0 <= body["prob_cheap"] <= 1.0
    assert 0.0 <= body["raw_prob"] <= 1.0
    assert body["threshold"] == 0.52
    assert body["latency_ms"] >= 0.0

    if body["prob_cheap"] >= body["threshold"]:
        assert body["tier"] == "cheap"
        assert body["model"] == CHEAP_MODEL
    else:
        assert body["tier"] == "strong"
        assert body["model"] == STRONG_MODEL


def test_route_non_english_ood_forces_strong():
    resp = client.post(
        "/route",
        json={
            "prompt": "\u4e00\u53e5\u8bdd\u89e3\u91ca\u4ec0\u4e48\u662f\u91cf\u5b50\u529b\u5b66\uff0c\u5e76\u4e3e\u4e00\u4e2a\u7b80\u5355\u4f8b\u5b50\u3002",
            "threshold": 0.0,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["out_of_distribution"] is True
    assert body["tier"] == "strong"
    assert body["model"] == STRONG_MODEL
    assert 0.0 <= body["prob_cheap"] <= 1.0
    assert 0.0 <= body["raw_prob"] <= 1.0


def test_route_threshold_bounds():
    for bad in (-0.1, 1.01):
        resp = client.post("/route", json={"prompt": "Hello world", "threshold": bad})
        assert resp.status_code == 422

    low = client.post("/route", json={"prompt": "Hello world", "threshold": 0.0})
    assert low.status_code == 200
    assert low.json()["threshold"] == 0.0
    assert low.json()["tier"] == "cheap"
    assert low.json()["model"] == CHEAP_MODEL

    high = client.post("/route", json={"prompt": "Hello world", "threshold": 1.0})
    assert high.status_code == 200
    high_body = high.json()
    assert high_body["threshold"] == 1.0
    if high_body["prob_cheap"] < 1.0:
        assert high_body["tier"] == "strong"
        assert high_body["model"] == STRONG_MODEL


def test_route_empty_prompt():
    resp = client.post("/route", json={"prompt": ""})
    assert resp.status_code == 422


def test_calibrate_prob_platt():
    raw = np.array([0.1, 0.25, 0.5, 0.75, 0.9])
    logits = np.log(raw / (1 - raw)).reshape(-1, 1)
    y = np.array([0, 0, 1, 1, 1])
    platt = LogisticRegression().fit(logits, y)

    p_in = 0.65
    expected_logit = np.log(p_in / (1 - p_in)).reshape(-1, 1)
    expected = float(platt.predict_proba(expected_logit)[0, 1])
    assert np.isclose(calibrate_prob(platt, p_in), expected)


def test_pareto():
    resp = client.get("/pareto")
    assert resp.status_code == 200
    rows = resp.json()
    assert isinstance(rows, list)
    assert len(rows) == 101
    expected_cols = {
        "threshold",
        "accuracy",
        "acc_retained_pct",
        "total_cost",
        "cost_saved_pct",
        "cheap_rate",
    }
    assert set(rows[0].keys()) == expected_cols
