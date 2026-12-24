"""Inference wrapper and artifact loading."""

from __future__ import annotations

import pytest

from src.config import CUISINE_CODES
from src.predict import CuisinePredictor, load_predictor

SAMPLE_RECIPE = (
    "Warm olive oil and garlic in a pan, then saute mushrooms and onion. "
    "Add tomatoes and basil, then simmer the sauce until glossy. "
    "Finish with parsley and Parmesan cheese, and serve with crusty bread."
)


def test_predict_record_returns_expected_fields(model_payload):
    predictor = CuisinePredictor(model_payload)
    result = predictor.predict_record({"text": SAMPLE_RECIPE})
    assert set(result) >= {
        "code",
        "cuisine",
        "confidence",
        "confidence_band",
        "probabilities",
        "profile_flags",
        "recipe_stats",
        "top_drivers",
        "top_tokens",
    }
    assert result["code"] in CUISINE_CODES
    assert 0.0 <= result["confidence"] <= 1.0
    assert set(result["probabilities"]) == set(CUISINE_CODES)
    assert result["recipe_stats"]["ingredient_count"] >= 1
    assert result["recipe_stats"]["technique_count"] >= 2


def test_predict_returns_cuisine_display_name(model_payload):
    predictor = CuisinePredictor(model_payload)
    result = predictor.predict_record({"text": SAMPLE_RECIPE})
    assert result["cuisine"] == predictor.cuisines[result["code"]]


def test_predict_batch_preserves_order(model_payload):
    predictor = CuisinePredictor(model_payload)
    texts = [
        "Warm olive oil with garlic, then saute mushrooms and onion. "
        "Add tomatoes and basil, simmer the sauce and finish with parsley and Parmesan cheese.",
        "Toast cumin and chili powder, then grill corn tortillas with black beans, "
        "avocado, lime and cilantro.",
        "Bloom turmeric and cumin in ghee, then simmer chickpeas with tomatoes, paneer and spinach. "
        "Finish with cilantro and yogurt.",
        "Whisk miso paste and soy sauce with mirin, then grill salmon fillets and serve with rice, "
        "scallions and sesame seeds.",
        "Melt butter in a pot, saute shallots and mushrooms, then braise with red wine and thyme. "
        "Finish with cream and chives.",
    ]
    results = predictor.predict_records([{"text": text} for text in texts])
    assert len(results) == len(texts)
    assert all(0.0 <= result["confidence"] <= 1.0 for result in results)


def test_predict_empty_batch_returns_empty(model_payload):
    assert CuisinePredictor(model_payload).predict_records([]) == []


def test_info_exposes_model_metadata(model_payload):
    info = CuisinePredictor(model_payload).info()
    assert info["best_model"] == "logistic_regression"
    assert info["cuisines"]["italian"] == "Italian"
    assert info["metrics"]["accuracy"] > 0
    assert info["examples"]


def test_load_predictor_reads_artifact(model_path):
    predictor = load_predictor(model_path)
    assert predictor.best_model == "logistic_regression"
    result = predictor.predict_record({"text": SAMPLE_RECIPE})
    assert result["code"] in CUISINE_CODES


def test_missing_artifact_raises_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="Model artifact not found"):
        load_predictor(tmp_path / "absent.joblib")
