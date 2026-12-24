# API Guide

Base URL for local development: `http://127.0.0.1:8000`.

Interactive docs: `/docs` (Swagger UI) and `/redoc`.

## Health

```http
GET /api/health
```

```json
{"status": "ok", "model": "logistic_regression"}
```

Returns `503` if the model artifact cannot be loaded.

## Cuisines

```http
GET /api/cuisines
```

```json
{
  "cuisines": {
    "italian": "Italian",
    "mexican": "Mexican",
    "indian": "Indian",
    "japanese": "Japanese",
    "french": "French"
  }
}
```

## Examples

```http
GET /api/examples
```

Returns one holdout recipe per cuisine with its profile, label, prediction, probability, confidence band, flags and word cues. The browser UI uses these as one-click examples.

## Model metadata

```http
GET /api/model
```

Returns the selected model, holdout metrics, grouped and per-feature permutation importance, examples, cuisine registry and training timestamp.

## Predict one recipe

```http
POST /api/predict
Content-Type: application/json
```

```json
{
  "text": "Warm olive oil and garlic in a pan, then saute mushrooms and onion. Add tomatoes and basil, then simmer the sauce until glossy. Finish with parsley and Parmesan cheese, and serve with crusty bread."
}
```

Response fields (abridged):

```json
{
  "code": "italian",
  "cuisine": "Italian",
  "confidence": 0.9954,
  "confidence_band": "very high",
  "probabilities": {
    "italian": 0.9954,
    "french": 0.0015,
    "japanese": 0.0014,
    "indian": 0.001,
    "mexican": 0.0008
  },
  "profile_flags": [
    "ingredient list present",
    "spice cues present",
    "cooking technique described",
    "garnish cues present"
  ],
  "recipe_stats": {
    "word_count": 60,
    "sentence_count": 4,
    "ingredient_count": 3,
    "spice_count": 1,
    "technique_count": 2,
    "garnish_count": 1
  },
  "top_drivers": [
    {"feature": "text", "group": "content", "importance": 0.7566}
  ],
  "top_tokens": [
    {"token": "fresh mozzarella", "weight": 0.1138, "direction": "supports"}
  ]
}
```

`text` must contain 1–12,000 characters. Blank or missing text returns `422`.

## Batch prediction

```http
POST /api/predict/batch
Content-Type: application/json
```

```json
{
  "texts": [
    {"text": "Simmer tomatoes, garlic and basil with olive oil, then finish with Parmesan cheese."},
    {"text": "Bloom cumin and turmeric in ghee, then simmer lentils with tomatoes and cilantro."}
  ]
}
```

Response:

```json
{"predictions": [{"code": "italian", "cuisine": "Italian"}, {"code": "indian", "cuisine": "Indian"}]}
```

The response contains full prediction objects; the example is abridged. Batch size is 1–16.

## Browser UI

```http
GET /
```

Serves `web/index.html`, branded **Recipe / Compass**. Static assets are mounted at `/static`.

## Errors

| Status | Meaning |
| --- | --- |
| `422` | Validation error (blank text, empty batch, too many items) |
| `503` | Model artifact unavailable |
| `500` | Unexpected server error |

## CLI equivalents

```bash
python -m src predict --text "Warm olive oil and garlic, then saute mushrooms and onion. Add tomatoes and basil, simmer the sauce and finish with parsley and Parmesan cheese."
python -m src predict --file examples/italian_example.json
python -m src info
python -m src serve --host 127.0.0.1 --port 8000
```

## Notes

Predictions are generated from a synthetic benchmark model. They are directional evidence for pipeline demonstration, not culinary authentication, dietary advice, allergen detection or food-safety certification.
