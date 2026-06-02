"""Prompt library for ComfyUI image generation.

Cycles through 3 categories — scenic, animals, daily life — to produce
diverse jigsaw puzzle source images.
"""

from __future__ import annotations

from typing import List, Tuple, Optional

import numpy as np


QUALITY_SUFFIX = (
    ", 8k, highly detailed, vibrant colors, professional photography, "
    "sharp focus, beautiful lighting, masterpiece"
)

NEGATIVE_PROMPT = (
    "blurry, low quality, text, watermark, signature, deformed, ugly, "
    "duplicate, morbid, mutilated, out of frame, poorly drawn, bad anatomy, "
    "grainy, low resolution, oversaturated, underexposed"
)

PROMPT_CATEGORIES = {
    "scenic": [
        "panoramic mountain landscape at golden hour, snow-capped peaks, alpine meadow with wildflowers, winding river, dramatic clouds",
        "tropical beach at sunset, palm trees silhouetted, crystal clear turquoise water, white sand, gentle waves",
        "ancient Japanese garden in autumn, red maple trees reflecting in a koi pond, stone lantern, morning mist",
        "dramatic Norwegian fjord landscape, steep cliffs, deep blue water, small fishing village, northern light",
        "lush tropical rainforest waterfall cascading into an emerald pool, moss-covered rocks, exotic birds",
        "Italian coastal village Cinque Terre, colorful houses on cliffs, Mediterranean sea, boats in harbor",
        "vast Sahara desert at dawn, golden sand dunes, camel caravan silhouette, starry sky fading",
        "enchanted redwood forest, towering ancient trees, shafts of golden sunlight, ferns and moss",
        "Swiss alpine lake reflection, snow mountains mirrored in perfectly still water, wildflower meadow",
        "lavender fields of Provence France, endless purple rows, old stone farmhouse, golden sunset light",
        "volcanic landscape of Iceland, black lava fields, steaming geothermal pools, aurora borealis",
        "cherry blossom lined canal in spring, pink petals floating on water, traditional wooden bridges",
        "dramatic thunderstorm over Great Plains, lightning bolts, vast wheat fields, dark purple clouds",
        "underwater coral reef scene, tropical fish, sea turtles, colorful coral formations, sunlight rays",
    ],
    "animals": [
        "majestic lion resting on African savanna rock, golden mane, warm sunset light, acacia trees background",
        "colorful macaw parrot perched on tropical branch, vibrant feathers, lush jungle background",
        "arctic fox in winter, pristine white fur, snowy landscape, blue ice crystals, soft winter light",
        "monarch butterfly migration, thousands of orange butterflies on wildflower field, soft bokeh",
        "red panda lounging in bamboo tree, fluffy tail wrapped around branch, misty mountain forest",
        "humpback whale breaching ocean surface, dramatic splash, sunset sky, mountain coastline",
        "Bengal tiger drinking from forest pool, reflection in water, dappled jungle sunlight",
        "group of flamingos on salt flat lake, pink reflections, distant mountains, pastel sky",
        "family of elephants crossing African river, baby elephant, water splashing, golden grasslands",
        "owl in ancient oak tree at twilight, piercing golden eyes, autumn leaves, mystical atmosphere",
        "seahorse pair among vibrant coral, bioluminescent water, tropical reef, small fish swimming",
        "snow leopard on Himalayan cliff ledge, spotted fur, misty mountain peaks, winter dawn",
        "peacock displaying full tail feathers, iridescent blues and greens, palace garden background",
        "pod of dolphins leaping through turquoise waves, tropical island behind, rainbows in spray",
    ],
    "daily_life": [
        "cozy kitchen with breakfast spread, fresh pastries, coffee, morning sunlight through window, herbs",
        "bustling European outdoor market, fresh fruits and vegetables, colorful stalls, cobblestone street",
        "artisan coffee shop interior, exposed brick, latte art, warm Edison bulbs, plants on shelves",
        "grandmother's garden in summer, blooming roses, watering can, white picket fence, butterflies",
        "traditional woodworking workshop, hand tools on wall, wood shavings, craftsman at work",
        "street festival in Mexico, papel picado banners, dancers in traditional costumes, marigolds",
        "cozy reading nook by rainy window, stacked books, warm blanket, steaming cup of tea, cat sleeping",
        "farmer's market flower stand, buckets of fresh tulips, sunflowers, peonies, rustic wood table",
        "Italian grandmother making pasta in rustic kitchen, flour dusted table, copper pots, herbs hanging",
        "vintage bicycle leaning against weathered blue door, potted geraniums, Mediterranean village street",
        "children flying colorful kites on windy hilltop, green grass, blue sky with puffy clouds",
        "Japanese tea ceremony setting, matcha bowl, bamboo whisk, cherry blossoms, tatami mat room",
        "rainy Paris cafe scene, couple under umbrella, wet cobblestones reflecting lights, Eiffel Tower distant",
        "autumn harvest scene, pumpkin patch, wooden crates of apples, red barn, golden trees",
    ],
}

CATEGORIES = list(PROMPT_CATEGORIES.keys())


def get_prompt(category: str, index: int) -> Tuple[str, str]:
    """Get a specific prompt by category and index.

    Returns (positive_prompt, negative_prompt).
    """
    prompts = PROMPT_CATEGORIES[category]
    prompt = prompts[index % len(prompts)]
    return prompt + QUALITY_SUFFIX, NEGATIVE_PROMPT


def get_random_prompt(
    rng: Optional[np.random.RandomState] = None,
) -> Tuple[str, str, str]:
    """Get a random prompt from a random category.

    Returns (positive_prompt, negative_prompt, category).
    """
    if rng is None:
        rng = np.random.RandomState()
    category = CATEGORIES[rng.randint(len(CATEGORIES))]
    prompts = PROMPT_CATEGORIES[category]
    prompt = prompts[rng.randint(len(prompts))]
    return prompt + QUALITY_SUFFIX, NEGATIVE_PROMPT, category


def get_prompt_sequence(
    n: int,
    seed: int = 42,
) -> List[Tuple[str, str, str]]:
    """Generate a sequence of n prompts cycling evenly through all categories.

    Returns list of (positive_prompt, negative_prompt, category).
    """
    rng = np.random.RandomState(seed)
    sequence = []

    # Shuffle prompts within each category
    shuffled = {}
    for cat in CATEGORIES:
        indices = list(range(len(PROMPT_CATEGORIES[cat])))
        rng.shuffle(indices)
        shuffled[cat] = indices

    # Cycle through categories, picking next unused prompt from each
    counters = {cat: 0 for cat in CATEGORIES}
    for i in range(n):
        cat = CATEGORIES[i % len(CATEGORIES)]
        idx = shuffled[cat][counters[cat] % len(shuffled[cat])]
        counters[cat] += 1
        prompt = PROMPT_CATEGORIES[cat][idx]
        sequence.append((prompt + QUALITY_SUFFIX, NEGATIVE_PROMPT, cat))

    return sequence
