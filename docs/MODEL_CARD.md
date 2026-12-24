# Model Card

## Model details

| Field | Value |
| --- | --- |
| Project | `recipe-cuisine-nlp-pipeline` |
| Task | Five-cuisine recipe classification |
| Selected model | Logistic regression (`logistic_regression`) |
| Version | 1.0.0 |
| Artifact | `artifacts/model.joblib` |
| Training date | 2026-12-24 (synthetic reference run) |
| License | MIT |

## Intended use

This model demonstrates an end-to-end NLP workflow: deterministic synthetic data generation, text plus ingredient and method feature engineering, model comparison, holdout evaluation, explainability, API serving and CI.

Suitable for portfolio review, classroom or prototype experiments with recipe text, and regression testing of preprocessing, evaluation and serving code.

**Not** suitable for culinary authentication, dietary or allergen advice, food-safety decisions, menu labeling claims, or any population or cuisine not represented by the synthetic generator.

## Inputs

- `text`: raw recipe instructions
- six derived numeric signals:
  - `word_count`
  - `sentence_count`
  - `ingredient_count` (ingredient keyword matches)
  - `spice_count` (spice and aromatic keyword matches)
  - `technique_count` (cooking-technique keyword matches)
  - `garnish_count` (garnish keyword matches)

The numeric signals are computed by `src/text.py` using transparent, curated English keyword regexes. They are not externally supplied.

## Outputs

- cuisine code: `italian`, `mexican`, `indian`, `japanese`, `french`
- display name
- probability distribution over five classes
- confidence and confidence band
- recipe flags, recipe statistics, grouped importance and word cues

## Training data

Synthetic only. The committed dataset has 3,000 recipes: 2,400 train and 600 test, balanced across five cuisines before 3% random label noise. See `docs/DATA_CARD.md`.

## Evaluation

Holdout split: 600 recipes, scored once after model selection.

| Metric | Value |
| --- | --- |
| Accuracy | 0.9633 |
| Balanced accuracy | 0.9636 |
| Macro F1 | 0.9632 |
| Weighted F1 | 0.9634 |
| ROC AUC (OVR) | 0.9816 |
| Log loss | 0.2165 |

Per class:

| Cuisine | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| Italian | 0.9333 | 0.9739 | 0.9532 | 115 |
| Mexican | 0.9500 | 0.9580 | 0.9540 | 119 |
| Indian | 0.9583 | 0.9746 | 0.9664 | 118 |
| Japanese | 0.9917 | 0.9520 | 0.9714 | 125 |
| French | 0.9833 | 0.9593 | 0.9712 | 123 |

Cross-validation (3 folds, mean scores):

| Model | Macro F1 | ROC AUC | Log loss |
| --- | ---: | ---: | ---: |
| Logistic regression | 0.9696 | 0.9806 | 0.2001 |
| Linear SVM (calibrated) | 0.9696 | 0.9806 | 0.1856 |
| SGD log-loss | 0.9625 | 0.9798 | 0.4444 |
| Multinomial NB (text only) | 0.9696 | 0.9792 | 0.8011 |

Grouped permutation importance: content 99.89%, method 0.11%, ingredients 0.00%. Recipe text dominates on this synthetic template benchmark; numeric signals are included for interpretability and future real-data experiments.

## Limitations

- Synthetic templates are repetitive and cleaner than real recipes.
- Cuisine vocabulary and dish names are strongly cuisine-specific; results overstate real-world separability.
- Random label noise does not model fusion, regional or borderline recipes.
- Ingredient, spice, technique and garnish counts are heuristic keyword regexes, not exhaustive culinary ontologies.
- No regional, dietary, allergen, nutrition, halal, kosher or food-safety analysis.
- No fairness, subgroup, calibration, drift or adversarial testing.
- English-only templates.

## Ethical considerations

Cuisine labels can shape cultural representation, menu attribution, dietary guidance and consumer trust. A production system would need human oversight, representative licensed corpora across regions and cooking styles, culinary expert review, fairness and cultural-bias audits, and dietary, allergen and legal review. This project must not be used for culinary authentication, dietary or allergen advice, food-safety decisions or other high-stakes uses.

## Reproduction

```bash
python scripts/build_dataset.py
python -m src.train --cv-folds 3
python -m pytest
```
