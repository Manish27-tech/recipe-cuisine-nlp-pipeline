# Data Card

## Dataset

| Field | Value |
| --- | --- |
| Name | Synthetic five-cuisine recipe corpus |
| File | `data/recipes.csv` |
| Rows | 3,000 |
| Train / test | 2,400 / 600 |
| Classes | 5 (`italian`, `mexican`, `indian`, `japanese`, `french`) |
| Label noise | 3% random flips to another supported cuisine |
| Language | English |
| Source | Template-based generator in `src/generator.py` |
| License | MIT (synthetic content) |

## Columns

| Column | Type | Description |
| --- | --- | --- |
| `recipe_id` | string | Stable `R00000`-style identifier after shuffle |
| `text` | string | Synthetic recipe instructions |
| `word_count` | int | Word-like tokens |
| `sentence_count` | int | Sentence-like segments |
| `ingredient_count` | int | Matches against a curated ingredient keyword regex |
| `spice_count` | int | Matches against a curated spice and aromatic regex |
| `technique_count` | int | Matches against a curated cooking-technique regex |
| `garnish_count` | int | Matches against a curated garnish keyword regex |
| `cuisine` | string | Target cuisine code |
| `split` | string | `train` or `test` |

## Generation process

1. For each cuisine, select 3–4 sentences from a cuisine-specific bank of six templates.
2. Fill dish, ingredient, spice, technique, garnish and place slots from cuisine-specific lists.
3. With 30% probability, append one shared serving tail.
4. Compute the six numeric signals from the final text.
5. With 3% probability, flip the label to a different supported cuisine.
6. Shuffle rows and assign stable recipe IDs.

The generator is seeded and deterministic. `python scripts/build_dataset.py` reproduces the committed CSV.

## Class balance

Before label noise, each cuisine contributes 480 train and 120 test recipes. After noise, the committed split has:

| Cuisine | Train | Test |
| --- | ---: | ---: |
| Italian | 485 | 115 |
| Mexican | 482 | 119 |
| Indian | 479 | 118 |
| Japanese | 475 | 125 |
| French | 479 | 123 |

## Feature rates (train)

| Signal | Rate with at least one match |
| --- | ---: |
| Ingredient match | 0.9942 |
| Spice or aromatic match | 0.7662 |
| Technique match | 0.9700 |
| Garnish match | 0.8475 |

Mean recipe length is 56.2 words and 3.8 sentences.

## Intended use

Use this dataset to exercise the pipeline end to end: generation, validation, preprocessing, cross-validation, holdout evaluation, explanation, API serving and CI.

Do not use it as evidence of real-world cuisine-recognition accuracy. Templates are intentionally separable, labels are synthetic, and the corpus does not represent real cookbooks, restaurant menus, family recipes, regional dialects, substitutions or multilingual text.

## Privacy and safety

- No real recipes, cookbooks, menus, authors, usernames or personal data.
- Dishes, places and identifiers are fabricated or generic.
- No scraping or external corpus.
- Not suitable for training a production culinary authentication, dietary, allergen or food-safety model.

## Known gaps

- No varied syntax, idioms, shorthand, quantities, temperatures or dialogue.
- No regional sub-cuisines, fusion dishes, dietary labels, allergens or multilingual coverage.
- No temporal drift, seasonality or product-brand variation.
- Ingredient, spice, technique and garnish regexes are incomplete English keyword lists.
- No demographic or cultural provenance attributes, so fairness cannot be assessed.

## Reproduction

```bash
python scripts/build_dataset.py
python -m pytest
python -m src.train --cv-folds 3
```

Row counts and readiness are verified by `scripts/check_ready.py` and the test suite.
