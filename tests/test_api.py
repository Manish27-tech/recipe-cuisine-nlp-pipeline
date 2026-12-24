"""FastAPI cuisine endpoints."""

from __future__ import annotations

from src.config import CUISINE_CODES

RECIPE_TEXT = (
    "Warm olive oil and garlic in a pan, then saute mushrooms and onion. "
    "Add tomatoes and basil, then simmer the sauce until glossy. "
    "Finish with parsley and Parmesan cheese, and serve with crusty bread."
)


def test_health_reports_model(client):
    response = client.get("/api/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["model"] == "logistic_regression"


def test_cuisines_endpoint_lists_five_cuisines(client):
    payload = client.get("/api/cuisines").json()
    assert len(payload["cuisines"]) == 5
    assert payload["cuisines"]["italian"] == "Italian"
    assert payload["cuisines"]["japanese"] == "Japanese"


def test_model_endpoint_returns_metadata(client):
    payload = client.get("/api/model").json()
    for key in (
        "best_model",
        "metrics",
        "group_importance",
        "feature_importance",
        "examples",
        "cuisines",
    ):
        assert key in payload
    assert payload["metrics"]["accuracy"] > 0


def test_examples_endpoint_returns_reference_recipes(client):
    payload = client.get("/api/examples").json()
    assert len(payload["examples"]) >= 5
    assert all("profile" in example for example in payload["examples"])


def test_predict_endpoint_returns_cuisine(client):
    response = client.post("/api/predict", json={"text": RECIPE_TEXT})
    assert response.status_code == 200
    payload = response.json()
    assert payload["code"] in CUISINE_CODES
    assert payload["cuisine"]
    assert 0.0 <= payload["confidence"] <= 1.0
    assert isinstance(payload["probabilities"], dict)
    assert isinstance(payload["profile_flags"], list)
    assert isinstance(payload["top_tokens"], list)
    assert payload["recipe_stats"]["word_count"] > 0


def test_batch_endpoint_scores_multiple_recipes(client):
    response = client.post(
        "/api/predict/batch",
        json={
            "texts": [
                {"text": "Simmer tomatoes, garlic and basil with olive oil, then finish with Parmesan cheese."},
                {"text": "Bloom cumin and turmeric in ghee, then simmer lentils with tomatoes and cilantro."},
            ]
        },
    )
    assert response.status_code == 200
    assert len(response.json()["predictions"]) == 2


def test_predict_rejects_blank_text(client):
    assert client.post("/api/predict", json={"text": ""}).status_code == 422


def test_predict_rejects_missing_text(client):
    assert client.post("/api/predict", json={}).status_code == 422


def test_batch_rejects_empty_list(client):
    assert client.post("/api/predict/batch", json={"texts": []}).status_code == 422


def test_index_serves_interface(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "Recipe / Compass" in response.text
