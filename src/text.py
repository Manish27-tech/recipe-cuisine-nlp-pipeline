"""Recipe statistics and culinary flags shared by data and inference."""

from __future__ import annotations

import re

WORD_RE = re.compile(r"[A-Za-z0-9$%.,'!?-]+")
SENTENCE_RE = re.compile(r"[.!?]+")
INGREDIENT_RE = re.compile(
    r"\b(?:olive oil|tomato(?:es)?|mozzarella|parmesan|basil|pasta|risotto|rice|"
    r"onion(?:s)?|garlic|mushrooms?|butter|shallots?|cream|wine|baguette|thyme|"
    r"carrots?|spinach|paneer|chickpeas?|lentils?|coconut milk|yogurt|cilantro|"
    r"parsley|lime|lemon|avocado|tortillas?|black beans|corn|jalapeno(?:s)?|"
    r"poblano peppers?|pork shoulder|chicken|salmon fillets?|tofu|miso paste|"
    r"soy sauce|mirin|noodles?|scallions?|nori|cucumber|ghee|flatbread)\b",
    re.IGNORECASE,
)
SPICE_RE = re.compile(
    r"\b(?:turmeric|cumin|garam masala|coriander|cardamom|red chili powder|"
    r"chili powder|smoked paprika|paprika|oregano|cinnamon|basil|thyme|tarragon|"
    r"nutmeg|black pepper|herbes de provence|saffron|wasabi|ginger|"
    r"shichimi togarashi|sesame|yuzu|five-spice|curry)\b",
    re.IGNORECASE,
)
TECHNIQUE_RE = re.compile(
    r"\b(?:saute\w*|simmer\w*|brais\w*|grill\w*|roast\w*|fry|frying|fried|"
    r"steam\w*|whisk\w*|knead\w*|marinat\w*|blanch\w*|flambe\w*|sear\w*|"
    r"fold\w*|poach\w*|reduc\w*|temper\w*|bake\w*|bak(?:ed|ing)|boil\w*|"
    r"stir-fry\w*|carameliz\w*|deglaze\w*|toast\w*|bloom\w*)\b",
    re.IGNORECASE,
)
GARNISH_RE = re.compile(
    r"\b(?:cilantro|parsley|lime|lemon|sesame(?: seeds)?|basil|mint|scallions?|"
    r"cheese|cream|yogurt|microgreens|chives|zest|nori|pickled ginger|"
    r"cashews?|fried onions|radish|queso fresco|avocado)\b",
    re.IGNORECASE,
)


def compute_recipe_stats(text: str) -> dict:
    return {
        "word_count": len(WORD_RE.findall(text)),
        "sentence_count": len([part for part in SENTENCE_RE.split(text) if part.strip()]),
        "ingredient_count": len(INGREDIENT_RE.findall(text)),
        "spice_count": len(SPICE_RE.findall(text)),
        "technique_count": len(TECHNIQUE_RE.findall(text)),
        "garnish_count": len(GARNISH_RE.findall(text)),
    }


def profile_flags(text: str) -> list[str]:
    stats = compute_recipe_stats(text)
    flags = []
    if stats["ingredient_count"] >= 3:
        flags.append("ingredient list present")
    if stats["spice_count"] >= 1:
        flags.append("spice cues present")
    if stats["technique_count"] >= 1:
        flags.append("cooking technique described")
    if stats["garnish_count"] >= 1:
        flags.append("garnish cues present")
    if stats["word_count"] < 25:
        flags.append("short recipe")
    if stats["word_count"] > 75:
        flags.append("long recipe")
    return flags


def confidence_band(confidence: float, bands) -> str:
    for threshold, label in bands:
        if confidence < threshold:
            return label
    return bands[-1][1]
