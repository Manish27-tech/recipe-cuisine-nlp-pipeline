"""Recipe statistics, ingredient flags and confidence bands."""

from __future__ import annotations

from src.config import CONFIDENCE_BANDS
from src.text import compute_recipe_stats, confidence_band, profile_flags


def test_stats_count_ingredients_spices_and_techniques():
    stats = compute_recipe_stats(
        "Begin the creamy butter chicken by blooming turmeric and cumin in ghee. "
        "Stir in tomatoes and paneer, then simmer gently. "
        "Finish with cilantro and yogurt."
    )
    assert stats["word_count"] >= 20
    assert stats["sentence_count"] == 3
    assert stats["ingredient_count"] >= 5
    assert stats["spice_count"] >= 2
    assert stats["technique_count"] >= 1
    assert stats["garnish_count"] >= 2


def test_stats_count_techniques_and_aromatics():
    stats = compute_recipe_stats(
        "Warm olive oil and garlic in a pan, then saute mushrooms and onion. "
        "Add basil, oregano and thyme, then simmer the sauce. "
        "Finish with parsley and Parmesan cheese."
    )
    assert stats["ingredient_count"] >= 5
    assert stats["spice_count"] >= 3
    assert stats["technique_count"] >= 2
    assert stats["garnish_count"] >= 2


def test_stats_are_non_negative_for_plain_text():
    stats = compute_recipe_stats("The cat sat on the mat.")
    assert all(value >= 0 for value in stats.values())
    assert stats["word_count"] == 6
    assert stats["ingredient_count"] == 0
    assert stats["spice_count"] == 0
    assert stats["technique_count"] == 0
    assert stats["garnish_count"] == 0


def test_profile_flags_describe_recipe_signals():
    flags = profile_flags(
        "Warm olive oil and garlic in a pan, then saute mushrooms and onion. "
        "Add basil and oregano, then simmer the sauce. "
        "Finish with parsley and Parmesan cheese, and serve with crusty bread."
    )
    assert "ingredient list present" in flags
    assert "spice cues present" in flags
    assert "cooking technique described" in flags
    assert "garnish cues present" in flags


def test_profile_flags_warn_about_short_recipe():
    assert "short recipe" in profile_flags("The cat sat on the mat.")


def test_confidence_bands_map_boundaries():
    assert confidence_band(0.49, CONFIDENCE_BANDS) == "low"
    assert confidence_band(0.50, CONFIDENCE_BANDS) == "moderate"
    assert confidence_band(0.70, CONFIDENCE_BANDS) == "high"
    assert confidence_band(0.90, CONFIDENCE_BANDS) == "very high"
