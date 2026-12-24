"""Deterministic synthetic recipe corpus for five-cuisine classification."""

from __future__ import annotations

import random

from .config import CUISINES, TARGET, TEXT_COLUMN
from .text import compute_recipe_stats

BANKS = {
    "italian": {
        "dishes": [
            "cacio e pepe",
            "wood-fired margherita pizza",
            "creamy mushroom risotto",
            "slow-braised osso buco",
            "fresh tagliatelle al ragu",
        ],
        "ingredients": [
            "San Marzano tomatoes",
            "fresh mozzarella",
            "arborio rice",
            "basil leaves",
            "Parmesan cheese",
            "olive oil",
            "garlic",
            "porcini mushrooms",
        ],
        "spices": ["basil", "oregano", "thyme", "black pepper"],
        "techniques": ["simmer", "saute", "roast", "knead", "fold", "bake"],
        "garnishes": ["basil", "parsley", "Parmesan cheese", "olive oil"],
        "places": ["a rustic trattoria", "a Tuscan kitchen", "a family pizzeria"],
        "sentences": [
            "To begin the {dish}, warm olive oil and {ingredient} in a heavy pan over medium heat.",
            "Add {ingredient2} and a pinch of {spice}, then {technique} the mixture until fragrant and glossy.",
            "Finish the sauce with a splash of pasta water and {garnish} just before serving.",
            "The dish is traditionally prepared in {place} and served with crusty bread.",
            "Chefs recommend you {technique} the ingredients gently so the flavors stay bright and balanced.",
            "Plate the {dish} hot, topped with extra {garnish} and a drizzle of olive oil.",
        ],
    },
    "mexican": {
        "dishes": [
            "slow-cooked carnitas tacos",
            "roasted poblano enchiladas",
            "fresh guacamole",
            "chicken mole poblano",
            "grilled elote",
        ],
        "ingredients": [
            "corn tortillas",
            "avocado",
            "black beans",
            "tomatoes",
            "onion",
            "jalapenos",
            "lime",
            "cilantro",
            "pork shoulder",
            "poblano peppers",
        ],
        "spices": ["cumin", "chili powder", "smoked paprika", "oregano", "cinnamon"],
        "techniques": ["roast", "grill", "simmer", "marinate", "sear", "fry"],
        "garnishes": ["cilantro", "lime", "avocado", "queso fresco", "radish"],
        "places": ["a bustling taqueria", "an Oaxacan market", "a backyard grill"],
        "sentences": [
            "Start the {dish} by toasting {spice} with {ingredient} in a hot skillet until the kitchen smells smoky.",
            "Add {ingredient2} and {technique} everything slowly so the flavors deepen without burning.",
            "Warm the corn tortillas on the grill, spoon in the filling and finish with {garnish} and a squeeze of lime.",
            "This recipe draws on family traditions from {place}, where bright acidity balances the rich spices.",
            "Just before serving, {technique} the peppers and scatter {garnish} over the top.",
            "Offer lime wedges and extra {garnish} on the side so each guest can adjust the heat.",
        ],
    },
    "indian": {
        "dishes": [
            "creamy butter chicken",
            "fragrant vegetable biryani",
            "spiced chickpea curry",
            "palak paneer",
            "dal tadka",
        ],
        "ingredients": [
            "basmati rice",
            "red lentils",
            "chickpeas",
            "paneer",
            "tomatoes",
            "onion",
            "coconut milk",
            "spinach",
            "garlic",
            "ginger",
        ],
        "spices": ["turmeric", "cumin", "garam masala", "coriander", "cardamom", "red chili powder"],
        "techniques": ["simmer", "temper", "saute", "braise", "roast", "steam"],
        "garnishes": ["cilantro", "mint", "yogurt", "fried onions", "cashews"],
        "places": ["a family kitchen in Delhi", "a Mumbai spice market", "a Punjabi village"],
        "sentences": [
            "Begin the {dish} by blooming {spice} and {spice2} in ghee until the oil turns golden.",
            "Stir in {ingredient} and {ingredient2}, then {technique} the mixture over low heat.",
            "Add a splash of water and {technique} until the spices coat every piece evenly.",
            "Finish with {garnish} and serve alongside basmati rice or warm flatbread.",
            "This {dish} is often shared in {place}, where each household adds its own blend of spices.",
            "Temper whole spices in hot oil, pour them over the dish and crown with {garnish}.",
        ],
    },
    "japanese": {
        "dishes": [
            "miso-glazed salmon",
            "tonkotsu ramen",
            "chirashi sushi bowl",
            "chicken teriyaki",
            "matcha soba noodles",
        ],
        "ingredients": [
            "short-grain rice",
            "miso paste",
            "soy sauce",
            "mirin",
            "salmon fillets",
            "noodles",
            "scallions",
            "tofu",
            "nori",
            "cucumber",
        ],
        "spices": ["wasabi", "ginger", "shichimi togarashi", "sesame", "yuzu"],
        "techniques": ["steam", "grill", "simmer", "sear", "blanch", "fold"],
        "garnishes": ["scallions", "sesame seeds", "nori", "pickled ginger", "microgreens"],
        "places": ["a Tokyo izakaya", "a Kyoto kitchen", "a seaside sushi counter"],
        "sentences": [
            "Prepare the {dish} by whisking {ingredient} with {ingredient2} and a touch of {spice} until smooth.",
            "Brush the mixture over the fish and {technique} it until the edges caramelize.",
            "Meanwhile, {technique} the rice and season it lightly with rice vinegar and {spice}.",
            "Serve in {place} style, arranging {garnish} and pickled vegetables beside the main dish.",
            "The finished bowl should balance umami, salt and a clean hint of {spice}.",
            "Finish with {garnish} and a small spoonful of {ingredient} for freshness.",
        ],
    },
    "french": {
        "dishes": [
            "coq au vin",
            "creamy mushroom risotto",
            "ratatouille",
            "beef bourguignon",
            "sole meuniere",
        ],
        "ingredients": [
            "butter",
            "shallots",
            "mushrooms",
            "red wine",
            "thyme",
            "baguette",
            "cream",
            "onion",
            "carrots",
            "garlic",
        ],
        "spices": ["thyme", "tarragon", "nutmeg", "black pepper", "herbes de Provence", "saffron"],
        "techniques": ["braise", "saute", "poach", "roast", "whisk", "reduce", "flambe", "fold"],
        "garnishes": ["parsley", "chives", "lemon zest", "cream", "microgreens"],
        "places": ["a Parisian bistro", "a Provence farmhouse", "a Lyon kitchen"],
        "sentences": [
            "To prepare the {dish}, melt butter in a heavy pot and {technique} {ingredient} until soft and translucent.",
            "Add {ingredient2} and a bouquet garni of {spice}, then {technique} gently for a deep, silky sauce.",
            "Deglaze the pan with {ingredient}, scraping up the browned bits before the sauce begins to {technique}.",
            "Finish with a spoonful of cream and a scattering of {garnish} for a classic presentation.",
            "This dish is a staple of {place}, where cooks prize patience and careful seasoning.",
            "Taste the sauce, adjust with {spice} and serve immediately with warm bread.",
        ],
    },
}

TAILS = [
    "The finished dish is best enjoyed while hot.",
    "Adjust the seasoning to taste before serving.",
]
NOISE_RATE = 0.03


def _recipe(rng: random.Random, cuisine: str) -> str:
    bank = BANKS[cuisine]
    sentences = rng.sample(bank["sentences"], rng.randint(3, 4))
    ingredients = rng.sample(bank["ingredients"], 2)
    spices = rng.sample(bank["spices"], 2)
    values = {
        "dish": rng.choice(bank["dishes"]),
        "ingredient": ingredients[0],
        "ingredient2": ingredients[1],
        "spice": spices[0],
        "spice2": spices[1],
        "technique": rng.choice(bank["techniques"]),
        "garnish": rng.choice(bank["garnishes"]),
        "place": rng.choice(bank["places"]),
    }
    lines = [sentence.format(**values) for sentence in sentences]
    if rng.random() < 0.3:
        lines.append(rng.choice(TAILS))
    return " ".join(lines)


def _row(rng: random.Random, cuisine: str, index: int) -> dict:
    text = _recipe(rng, cuisine)
    label = cuisine
    if rng.random() < NOISE_RATE:
        label = rng.choice([candidate for candidate in CUISINES if candidate != cuisine])
    row = {"recipe_id": f"R{index:05d}", TEXT_COLUMN: text}
    row.update(compute_recipe_stats(text))
    row[TARGET] = label
    return row


def build_dataset(
    train_per_cuisine: int = 480,
    test_per_cuisine: int = 120,
    seed: int = 42,
) -> list[dict]:
    rng = random.Random(seed)
    rows: list[dict] = []
    for cuisine in CUISINES:
        for _ in range(train_per_cuisine):
            row = _row(rng, cuisine, len(rows))
            row["split"] = "train"
            rows.append(row)
        for _ in range(test_per_cuisine):
            row = _row(rng, cuisine, len(rows))
            row["split"] = "test"
            rows.append(row)
    rng.shuffle(rows)
    for index, row in enumerate(rows):
        row["recipe_id"] = f"R{index:05d}"
    return rows


def label_counts(rows: list[dict], split: str | None = None) -> dict[str, int]:
    selected = [row for row in rows if split is None or row["split"] == split]
    return {
        CUISINES[code]: sum(row[TARGET] == code for row in selected)
        for code in CUISINES
    }
