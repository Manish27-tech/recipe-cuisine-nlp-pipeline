"""Project paths and recipe cuisine classification settings."""

from __future__ import annotations

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
REPORTS_DIR = ROOT_DIR / "reports"
DATA_DIR = ROOT_DIR / "data"
WEB_DIR = ROOT_DIR / "web"
MODEL_PATH = ARTIFACTS_DIR / "model.joblib"
METADATA_PATH = ARTIFACTS_DIR / "metadata.json"
DATASET_PATH = DATA_DIR / "recipes.csv"

RANDOM_STATE = 42
DEFAULT_CV_FOLDS = 3

TARGET = "cuisine"
TEXT_COLUMN = "text"
CUISINES = {
    "italian": "Italian",
    "mexican": "Mexican",
    "indian": "Indian",
    "japanese": "Japanese",
    "french": "French",
}
CUISINE_CODES = list(CUISINES)

STAT_FEATURES = [
    "word_count",
    "sentence_count",
    "ingredient_count",
    "spice_count",
    "technique_count",
    "garnish_count",
]
FEATURE_NAMES = [TEXT_COLUMN] + STAT_FEATURES
FEATURE_GROUPS = {
    "content": [TEXT_COLUMN],
    "ingredients": ["ingredient_count", "spice_count", "garnish_count"],
    "method": ["word_count", "sentence_count", "technique_count"],
}

CONFIDENCE_BANDS = (
    (0.50, "low"),
    (0.70, "moderate"),
    (0.90, "high"),
    (1.01, "very high"),
)
