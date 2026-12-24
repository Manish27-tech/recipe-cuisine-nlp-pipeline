# Recipe Cuisine NLP Pipeline

An end-to-end, CPU-friendly NLP pipeline that classifies short recipes into **five cuisines**: Italian, Mexican, Indian, Japanese and French. It combines word TF-IDF with ingredient and cooking-method signals (word count, sentence count, ingredient count, spice count, technique count and garnish count), compares four classifiers under stratified cross-validation, evaluates once on a holdout split, explains predictions with permutation importance and word-level evidence, and ships with a FastAPI service, browser UI, tests, CI and documentation.

This is a new portfolio project distinct from my earlier NLP work on news topics, movie sentiment, support intents, phishing email, toxic comments, language identification, resume role classification, medical specialty routing, legal contract clause classification, document type classification, support-ticket priority triage, job-posting seniority classification, emotion classification and readability-level classification. Here the task is **five-cuisine recipe classification** from recipe text plus ingredient and method signals.

> **Synthetic benchmark.** Recipes are generated from cuisine-specific templates with controlled label noise. Metrics validate pipeline mechanics, leakage control and reproducibility. They do not measure real-world cuisine recognition and must not be used for culinary, dietary, allergen or food-safety decisions.

## Highlights

- Five-cuisine recipe classification: `italian`, `mexican`, `indian`, `japanese`, `french`
- Word TF-IDF (1–2 grams, sublinear) plus six signals: word count, sentence count, ingredient count, spice count, technique count and garnish count
- Logistic regression, calibrated linear SVM, SGD log-loss and multinomial Naive Bayes
- 3-fold stratified CV scored on accuracy, balanced accuracy, macro/weighted F1, ROC AUC OVR and log loss
- Holdout evaluation with a 5×5 confusion matrix and per-cuisine quality chart
- Permutation importance by input and by group (`content`, `ingredients`, `method`)
- Per-prediction word cues with supports/opposes direction, recipe flags and confidence bands
- FastAPI JSON API, batch endpoint and dependency-free browser UI ("Recipe / Compass")
- Deterministic dataset builder, committed model artifact, 65 pytest tests and GitHub Actions CI
- MIT licensed

## Results (synthetic holdout, 600 recipes)

Model selection uses mean cross-validated macro F1. Logistic regression, calibrated linear SVM and multinomial Naive Bayes tied at 0.9696 CV macro F1; `logistic_regression` was selected as the first entry in the registry and offered strong calibration and direct word-level interpretability.

| Metric | Value |
| --- | --- |
| Accuracy | 0.9633 |
| Balanced accuracy | 0.9636 |
| Macro F1 | 0.9632 |
| Weighted F1 | 0.9634 |
| ROC AUC (OVR) | 0.9816 |
| Log loss | 0.2165 |

Cross-validation (3 folds, mean scores):

| Model | Accuracy | Macro F1 | ROC AUC | Log loss |
| --- | ---: | ---: | ---: | ---: |
| Logistic regression | 0.9696 | 0.9696 | 0.9806 | 0.2001 |
| Linear SVM (calibrated) | 0.9696 | 0.9696 | 0.9806 | 0.1856 |
| SGD log-loss | 0.9625 | 0.9625 | 0.9798 | 0.4444 |
| Multinomial NB (text only) | 0.9696 | 0.9696 | 0.9792 | 0.8011 |

Per-cuisine holdout results:

| Cuisine | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| Italian | 0.9333 | 0.9739 | 0.9532 | 115 |
| Mexican | 0.9500 | 0.9580 | 0.9540 | 119 |
| Indian | 0.9583 | 0.9746 | 0.9664 | 118 |
| Japanese | 0.9917 | 0.9520 | 0.9714 | 125 |
| French | 0.9833 | 0.9593 | 0.9712 | 123 |

Grouped permutation importance on the holdout split was **99.89% content**, **0.11% method** and **0.00% ingredients**. Cuisine-specific recipe text carries almost all predictive signal on this synthetic benchmark; the six numeric signals are still computed, validated and exposed in the API for use with real or noisier data.

## Dataset

Rebuild the committed CSV deterministically:

```bash
python scripts/build_dataset.py
```

- 3,000 recipes: 2,400 train / 600 test
- 480 train + 120 test recipes generated per cuisine before label noise
- Cuisine-specific banks of 5 dishes, 10 ingredients, 4–6 spices, 6–8 techniques, 5 garnishes and 3 places
- 3–4 sentences per recipe from a 6-sentence template bank, with optional shared serving tails
- 3% random label flips to another supported cuisine
- Final shuffle with stable `R00000`-style recipe IDs

Columns: `recipe_id`, `text`, `word_count`, `sentence_count`, `ingredient_count`, `spice_count`, `technique_count`, `garnish_count`, `cuisine`, `split`.

Only the training split is used for cross-validation and model selection. The holdout split is scored once with the selected estimator.

## Pipeline

1. **Generate** a balanced, deterministic recipe stream (`src/generator.py`).
2. **Validate** schema, supported cuisine codes, split integrity, cuisine coverage, feature completeness and non-empty text (`src/data.py`).
3. **Preprocess** text with word TF-IDF and median-impute, standardize numeric ingredient and method signals (`src/features.py`).
4. **Compare** four classifiers with 3-fold stratified CV (`src/models.py`).
5. **Select** the best mean macro F1 and refit on the full training split.
6. **Evaluate** once on holdout; export metrics, confusion matrix, per-class chart, CV comparison and corpus chart (`src/evaluate.py`).
7. **Explain** with permutation importance and linear word-level cues (`src/explain.py`).
8. **Serve** the artifact with FastAPI and the browser UI (`src/api.py`, `web/`).

## Quickstart

```bash
python -m pip install -r requirements.txt
python scripts/build_dataset.py
python -m src.train --cv-folds 3
python -m pytest
python -m ruff check src tests scripts
```

Serve the app:

```bash
python -m uvicorn src.api:app --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000>. The committed `artifacts/model.joblib` and `artifacts/metadata.json` let the API start without retraining.

CLI examples:

```bash
python scripts/predict_example.py
python scripts/predict_example.py --file examples/indian_example.json
python -m src predict --text "Warm olive oil and garlic, then saute mushrooms and onion. Add tomatoes and basil, simmer the sauce and finish with parsley and Parmesan cheese."
python -m src info
```

## API

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/api/health` | Liveness and model name |
| `GET` | `/api/cuisines` | Supported cuisine codes and names |
| `GET` | `/api/examples` | One reference holdout recipe per cuisine |
| `GET` | `/api/model` | Metadata, metrics, importances and examples |
| `POST` | `/api/predict` | Classify one recipe |
| `POST` | `/api/predict/batch` | Classify 1–16 recipes |
| `GET` | `/` | Browser interface |

```bash
curl -X POST http://127.0.0.1:8000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"text":"Warm olive oil and garlic, then saute mushrooms and onion. Add tomatoes and basil, simmer the sauce and finish with parsley and Parmesan cheese."}'
```

The live model returns the full probability distribution, flags, statistics, drivers and word cues.

## Project Structure

```text
.
├── .github/workflows/ci.yml    # lint, dataset rebuild, tests, train, readiness
├── artifacts/                  # committed model.joblib + metadata.json
├── data/recipes.csv            # committed synthetic dataset
├── docs/                       # architecture, model card, data card, API guide
├── examples/                   # Italian, Mexican and Indian recipe payloads
├── reports/                    # metrics, JSON summaries and generated figures
├── scripts/                    # dataset build, readiness, example scoring
├── src/                        # config, generator, features, models, train, API
├── tests/                      # 65-test pytest suite
├── web/                        # browser interface
├── Dockerfile
├── Makefile
├── pyproject.toml
└── requirements.txt
```

## Docker

```bash
docker build -t recipe-compass .
docker run --rm -p 8000:8000 recipe-compass
```

The image rebuilds the dataset, trains the reference pipeline and serves the API with a health check.

## Engineering Notes

- **Determinism:** fixed seed, fixed split, fixed random states for CV, estimators and permutation importance.
- **Leakage control:** TF-IDF, imputer and scaler live inside the scikit-learn pipeline and are fitted inside each CV fold.
- **Model selection:** cross-validated macro F1; ROC AUC and log loss are reported as secondary checks. Holdout is untouched until final evaluation.
- **Serialization:** one joblib payload stores the model, cuisine registry, metrics, importances, confidence bands and UI examples.
- **Tests:** 65 tests cover configuration, generator determinism, validation, features, model registry, metrics, explanations, inference, API contracts and training orchestration.
- **Lint and CI:** ruff (`E`, `F`, `I`, `B`) and GitHub Actions on Python 3.11.
- **Offline:** no network or external corpus is required.

## Limitations

- Template-generated recipes are repetitive and far cleaner than real recipes with varied syntax, idioms, shorthand and regional vocabulary.
- Cuisines are treated as mutually exclusive; real dishes often blend traditions, cross regional borders or use fusion techniques.
- Cuisine vocabulary is strongly separable by design, so results overstate accuracy compared with real-world cuisine classification.
- Random uniform label noise does not represent fusion, regional or borderline recipes.
- Ingredient, spice, technique and garnish counters are transparent English keyword heuristics, not exhaustive culinary ontologies.
- Five coarse cuisine labels only; no regional, dietary, allergen, nutrition, halal, kosher or food-safety analysis.
- **Not for culinary authentication, dietary or allergen advice, food-safety decisions, menu tagging claims or any high-stakes assessment.**

## Ethical Use

Cuisine labels can affect cultural representation, menu attribution, dietary guidance and consumer trust. This project is a synthetic benchmark and portfolio demonstration only. It has not been validated for production use, fairness, cultural accuracy or culinary bias. Any real-world deployment would require human oversight, representative licensed corpora across regions and cooking styles, culinary expert review, and dietary, allergen and legal review.

## License

MIT. See [LICENSE](LICENSE).
