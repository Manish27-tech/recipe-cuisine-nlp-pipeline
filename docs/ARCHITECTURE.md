# Architecture

## Purpose

`recipe-cuisine-nlp-pipeline` classifies a short recipe into one of five cuisines: Italian, Mexican, Indian, Japanese or French. It is a compact reference implementation of a text-classification system with deterministic synthetic data, reproducible training, holdout evaluation, explainability, an HTTP service and CI.

## Data flow

```text
cuisine-specific recipe templates
        │
        ▼
src/generator.py ──► data/recipes.csv
        │                  │
        │                  ▼
        │            src/data.py (schema + split validation)
        │                  │
        ▼                  ▼
src/text.py        src/features.py (TF-IDF + numeric signals)
        │                  │
        └──────────► src/train.py ──► artifacts/model.joblib
                           │            artifacts/metadata.json
                           ├──► reports/metrics.json
                           ├──► reports/confusion_matrix.png
                           ├──► reports/cuisine_support.png
                           └──► reports/group_importance.json
                                      │
                                      ▼
                               src/predict.py
                                      │
                    ┌─────────────────┴─────────────────┐
                    ▼                                   ▼
              src/api.py (FastAPI)                src/__main__.py (CLI)
                    │
                    ▼
                web/ (Recipe / Compass)
```

## Modules

| Module | Responsibility |
| --- | --- |
| `src/config.py` | Paths, cuisine registry, feature names, groups and confidence bands |
| `src/text.py` | Word/sentence counts, ingredient/spice/technique/garnish regexes, flags |
| `src/generator.py` | Deterministic synthetic five-cuisine recipe generation with 3% label noise |
| `src/data.py` | CSV loading, schema validation, split checks and dataset summary |
| `src/features.py` | Word TF-IDF (1–2 grams) plus scaled numeric ingredient and method signals |
| `src/models.py` | Four candidate estimators, stratified CV and model selection |
| `src/evaluate.py` | Multiclass metrics, confusion matrix and report figures |
| `src/explain.py` | Permutation importance, grouped importance and word cues |
| `src/train.py` | End-to-end training orchestration and artifact export |
| `src/predict.py` | Inference wrapper with probabilities, flags and evidence |
| `src/schemas.py` | Pydantic request/response models |
| `src/api.py` | FastAPI service and static UI hosting |
| `src/__main__.py` | `info`, `predict` and `serve` commands |

## Model pipeline

The scikit-learn `Pipeline` contains:

1. `ColumnTransformer`
   - `word`: `TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, max_features=6000)`
   - `num`: median imputation and standard scaling for six numeric signals
2. Classifier: logistic regression, calibrated linear SVM, SGD log-loss or multinomial Naive Bayes

Because preprocessing lives inside the pipeline, it is fitted separately within every cross-validation fold and once more on the full training split. The holdout split is never used for model selection.

## Inference

`CuisinePredictor` rebuilds the same six numeric signals from raw text, calls `predict_proba`, and returns:

- predicted cuisine code and display name
- confidence and confidence band
- full probability distribution
- recipe flags
- recipe statistics (word, sentence, ingredient, spice, technique and garnish counts)
- top permutation-importance drivers
- word-level cues for the predicted class

The API and CLI both use this wrapper, so contract tests exercise the same path as production requests.

## Determinism and leakage control

- Fixed generator seed and stable recipe IDs.
- Fixed stratified folds and estimator random states.
- Preprocessing fitted inside each CV fold.
- Holdout scored once after model selection.
- Committed dataset and model artifact allow offline reproduction.

## Extension points

- Replace the generator with a licensed corpus of recipes with regional and dietary metadata.
- Replace keyword counts with a culinary ontology or ingredient parser for quantities and substitutions.
- Add hierarchical classification (cuisine family then region) or multi-label tags such as vegetarian, vegan or contains dairy.
- Replace the linear classifier with a transformer while keeping the evaluation and serving interfaces.
- Add calibration, subgroup fairness, cross-region robustness and food-safety evaluation before any production use.
