"""Item types: what the object *is*, which is what local recycling rules depend on.

Recycling programs rarely say "plastic is recyclable". They say things like
"plastic bottles #1 and #2" (UIUC campus) or "food-soiled boxes, such as pizza
boxes, are not accepted" (Urbana). So SmartCycle recognizes item types, not only
materials. Each item type has one material, so material-only systems (the
baseline) can be scored on the same photos.

The text prompts are what CLIP compares each photo against (zero-shot): no
training photos of our own are needed. Several phrasings per class are averaged
("prompt ensembling", Radford et al. 2021), which is more robust than one prompt.
"""

ITEM_TYPES = [
    "plastic_bottle",     # water/soda/milk bottles and jugs (narrow neck)
    "plastic_container",  # tubs, jars, clamshells, rigid cups (not bottle-shaped)
    "plastic_film",       # bags, pouches, wrappers
    "glass_bottle_jar",
    "metal_can",
    "cardboard_box",      # corrugated shipping box
    "paperboard_box",     # thin food boxes: cereal, pasta, crackers
    "pizza_box",
    "paper_cup",          # paper hot/cold cups (plastic-lined)
    "egg_carton",         # molded paper pulp
    "food_waste",
]

ITEM_MATERIAL = {
    "plastic_bottle": "plastic",
    "plastic_container": "plastic",
    "plastic_film": "plastic",
    "glass_bottle_jar": "glass",
    "metal_can": "metal",
    "cardboard_box": "paper_cardboard",
    "paperboard_box": "paper_cardboard",
    "pizza_box": "paper_cardboard",
    "paper_cup": "paper_cardboard",
    "egg_carton": "paper_cardboard",
    "food_waste": "organic",
}

ITEM_NAMES = {
    "plastic_bottle": "plastic bottle",
    "plastic_container": "plastic tub, jar or cup",
    "plastic_film": "plastic bag, pouch or wrapper",
    "glass_bottle_jar": "glass bottle or jar",
    "metal_can": "metal can",
    "cardboard_box": "cardboard box",
    "paperboard_box": "paperboard food box",
    "pizza_box": "pizza box",
    "paper_cup": "paper cup",
    "egg_carton": "paper egg carton",
    "food_waste": "food scraps",
}

ITEM_PROMPTS = {
    "plastic_bottle": [
        "a photo of a plastic water bottle",
        "a photo of a plastic soda bottle",
        "a photo of a plastic milk jug",
        "a photo of a plastic drink bottle with a cap",
    ],
    "plastic_container": [
        "a photo of a plastic food tub",
        "a photo of a plastic jar with a lid",
        "a photo of a clear plastic cup",
        "a photo of a plastic takeout container",
    ],
    "plastic_film": [
        "a photo of a plastic bag",
        "a photo of a plastic snack pouch",
        "a photo of a crinkled plastic food wrapper",
        "a photo of a resealable plastic food bag",
    ],
    "glass_bottle_jar": [
        "a photo of a glass bottle",
        "a photo of a glass jar",
        "a photo of a glass beer bottle",
    ],
    "metal_can": [
        "a photo of an aluminum soda can",
        "a photo of a crushed aluminum can",
        "a photo of a metal food can",
    ],
    "cardboard_box": [
        "a photo of a brown corrugated cardboard shipping box",
        "a photo of an open cardboard box",
    ],
    "paperboard_box": [
        "a photo of a cereal box",
        "a photo of a pasta box",
        "a photo of a printed paperboard food box",
        "a photo of a flattened cracker box",
    ],
    "pizza_box": [
        "a photo of a pizza box",
        "a photo of an open pizza box with grease stains",
        "a photo of an empty pizza box",
    ],
    "paper_cup": [
        "a photo of a paper coffee cup",
        "a photo of a disposable paper cup with a plastic lid",
    ],
    "egg_carton": [
        "a photo of a paper egg carton",
        "a photo of a molded pulp egg carton",
    ],
    "food_waste": [
        "a photo of food scraps",
        "a photo of a banana peel",
        "a photo of leftover food",
        "a photo of fruit peels",
    ],
}

# Visible condition and removable parts are also recognized zero-shot. Only
# the classes that change a decision are used; labels come from src/labels.py.
CONDITION_PROMPTS = {
    "clean": [
        "a photo of a clean empty {}",
        "a photo of an empty, clean, rinsed {}",
    ],
    "liquid": [
        "a photo of a {} with liquid inside",
        "a photo of a {} partly filled with water",
        "a photo of a {} that still has a drink in it",
    ],
    "food_residue": [
        "a photo of a {} with leftover food inside",
        "a photo of a dirty {} with food residue",
    ],
    "grease": [
        "a photo of a {} with grease stains",
        "a photo of a greasy, oil-stained {}",
    ],
    "mixed_materials": [
        "a photo of a {} with plastic packaging inside",
        "a photo of a {} with a plastic window or plastic liner",
    ],
}

COMPONENT_PROMPTS = {
    "none": [
        "a photo of a {} without a lid",
        "a photo of an open {} with no cap",
    ],
    "lid": [
        "a photo of a {} with its lid on",
        "a photo of a {} with a cap screwed on",
    ],
    "straw": [
        "a photo of a {} with a straw in it",
    ],
}

# Item types where a lid/cap or straw is physically possible. For the rest the
# component is "none" and CLIP isn't asked (it would only add noise).
HAS_COMPONENTS = {"plastic_bottle", "plastic_container", "glass_bottle_jar", "paper_cup"}
# Item types where liquid can sit inside (others can't hold a drink).
HOLDS_LIQUID = {"plastic_bottle", "plastic_container", "glass_bottle_jar", "metal_can", "paper_cup"}
# Paper items where grease matters.
GREASE_MATTERS = {"pizza_box", "cardboard_box", "paperboard_box"}
# Boxes that can hold plastic film/liners/windows that must be pulled out.
CAN_HOLD_FILM = {"cardboard_box", "paperboard_box"}
