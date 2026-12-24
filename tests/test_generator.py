"""Synthetic cuisine generator behaviour."""

from __future__ import annotations

from src.config import CUISINES, FEATURE_NAMES, TARGET
from src.generator import build_dataset, label_counts


def test_build_dataset_returns_requested_rows():
    rows = build_dataset(train_per_cuisine=20, test_per_cuisine=5, seed=3)
    assert len(rows) == 125
    assert sum(row["split"] == "train" for row in rows) == 100
    assert sum(row["split"] == "test" for row in rows) == 25


def test_build_dataset_is_deterministic():
    first = build_dataset(train_per_cuisine=15, test_per_cuisine=5, seed=11)
    second = build_dataset(train_per_cuisine=15, test_per_cuisine=5, seed=11)
    assert first == second


def test_different_seeds_produce_different_rows():
    first = build_dataset(train_per_cuisine=10, test_per_cuisine=4, seed=1)
    second = build_dataset(train_per_cuisine=10, test_per_cuisine=4, seed=2)
    assert first != second


def test_every_recipe_has_the_full_schema():
    rows = build_dataset(train_per_cuisine=8, test_per_cuisine=3, seed=5)
    expected = set(FEATURE_NAMES + [TARGET, "split", "recipe_id"])
    for row in rows:
        assert set(row) == expected
        assert row[TARGET] in CUISINES
        assert row["text"].strip()
        assert row["word_count"] >= 12
        assert row["sentence_count"] >= 2
        assert row["ingredient_count"] >= 0
        assert row["spice_count"] >= 0
        assert row["technique_count"] >= 0
        assert row["garnish_count"] >= 0


def test_recipe_ids_are_unique_after_shuffle():
    rows = build_dataset(train_per_cuisine=10, test_per_cuisine=4, seed=9)
    ids = [row["recipe_id"] for row in rows]
    assert len(ids) == len(set(ids))
    assert ids == [f"R{index:05d}" for index in range(len(rows))]


def test_label_counts_cover_every_cuisine():
    rows = build_dataset(train_per_cuisine=40, test_per_cuisine=10, seed=9)
    train_counts = label_counts(rows, "train")
    test_counts = label_counts(rows, "test")
    assert set(train_counts) == set(CUISINES.values())
    assert sum(train_counts.values()) == 200
    assert sum(test_counts.values()) == 50
    assert sum(label_counts(rows).values()) == 250
