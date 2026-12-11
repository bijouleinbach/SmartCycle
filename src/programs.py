"""Recycling program profiles: the deterministic rule layer (no AI).

Each program maps (item type, visible condition, removable component) to a
Decision: which bin, plus any preparation steps. Every rule records the
official wording it comes from, so a recommendation can always be explained
and checked. Adding a city means adding one more Program; the vision model
never needs retraining.

Sources were read on 2026-12-03. Neither page shows a publication date.
- Urbana U-Cycle (curbside): https://www.urbanail.gov/public-works/page/acceptable-recyclables
- UIUC campus bins (Facilities & Services): https://fs.illinois.edu/waste-management-recycling/
- Where a program says nothing about emptying/rinsing, we fall back to the U.S.
  EPA's general advice to keep food and liquids out of recycling:
  https://www.epa.gov/circulareconomy/frequent-questions-about-national-recycling-strategy
"""

from dataclasses import dataclass, field

from src.items import ITEM_TYPES

# Bins
RECYCLING = "recycling"                      # Urbana single-stream cart
BOTTLES_CANS = "bottles_cans_bin"            # UIUC "Bins for Bottles & Cans"
CARDBOARD_DUMPSTER = "cardboard_dumpster"    # UIUC "cardboard only" dumpsters
TRASH = "trash"
COMPOST = "compost"                          # only used by the material-only baseline
CHECK = "check_with_provider"                # the program's guidance doesn't cover this case
RECYCLE_BINS = {RECYCLING, BOTTLES_CANS, CARDBOARD_DUMPSTER}

# Preparation steps (order is the order the user should do them)
EMPTY, RINSE, REMOVE_STRAW, REMOVE_LID, REMOVE_FILM, FLATTEN = (
    "empty", "rinse", "remove_straw", "remove_lid", "remove_film", "flatten")

STEP_TEXT = {
    EMPTY: "Empty out any liquid.",
    RINSE: "Scrape out the food and give it a quick rinse.",
    REMOVE_STRAW: "Take the straw out and put it in the trash.",
    REMOVE_LID: "Take the lid or cap off.",
    REMOVE_FILM: "Pull out any plastic film, liners or windows.",
    FLATTEN: "Flatten the box.",
}

EPA = ("U.S. EPA: keep food and liquids out of recycling",
       "https://www.epa.gov/circulareconomy/frequent-questions-about-national-recycling-strategy")


@dataclass(frozen=True)
class Decision:
    bin: str
    steps: tuple = ()
    reason: str = ""
    source: str = ""

    @property
    def ready(self) -> bool:
        """True when nothing needs a re-scan. Flattening is an instruction shown with the
        final bin; it can't be checked in a photo, so it never blocks a box from being final."""
        return not [s for s in self.steps if s != FLATTEN]

    def key(self):
        """What evaluation compares: the outcome and the cleaning steps.

        Outcome is recycle / trash / compost / check-with-provider. Which named
        recycling bin (e.g. UIUC's "bottles & cans" vs. "cardboard dumpster")
        isn't scored, and neither is "flatten the box", which applies to every
        box and can't be seen in a photo.
        """
        outcome = "recycle" if self.bin in RECYCLE_BINS else self.bin
        return (outcome, tuple(sorted(s for s in self.steps if s != FLATTEN)))

    def text(self) -> str:
        lines = [STEP_TEXT[s] for s in self.steps]
        lines.append(f"Then: {self.bin.replace('_', ' ')}." if self.steps else f"Put it in: {self.bin.replace('_', ' ')}.")
        return " ".join(lines)


@dataclass(frozen=True)
class ItemRule:
    bin: str                 # where a clean, prepared item goes
    soiled: str              # food residue / grease: "rinse", "reject" (-> trash) or "unknown" (-> check)
    always: tuple = ()       # steps that always apply (e.g. flatten boxes)
    quote: str = ""          # the program's own words


@dataclass
class Program:
    key: str
    name: str
    url: str
    rules: dict
    keep_lids: bool          # True: program says leave caps/lids on
    soiled_fallback: tuple = EPA
    notes: list = field(default_factory=list)

    def decide(self, item: str, condition: str = "clean", component: str = "none") -> Decision:
        rule = self.rules[item]
        source = f"{self.name}: \"{rule.quote}\" ({self.url})"
        if rule.bin in (TRASH, CHECK):
            return Decision(rule.bin, (), _reason(self, item, rule), source)

        steps = list(rule.always)
        if condition == "liquid":
            steps.insert(0, EMPTY)
        elif condition in ("food_residue", "grease"):
            if rule.soiled == "reject":
                return Decision(TRASH, (), f"{self.name} does not accept a food-soiled {item.replace('_', ' ')}.", source)
            if rule.soiled == "unknown":
                return Decision(CHECK, (), f"{self.name}'s guidance doesn't say whether a food-soiled one is accepted.", source)
            steps.insert(0, RINSE)
        elif condition == "mixed_materials":
            steps.insert(0, REMOVE_FILM)

        if component == "straw":
            steps.insert(0, REMOVE_STRAW)
        elif component == "lid" and not self.keep_lids:
            steps.insert(0, REMOVE_LID)
        return Decision(rule.bin, tuple(steps), _reason(self, item, rule), source)


def _reason(program, item, rule):
    name = item.replace("_", " ")
    if rule.bin == TRASH:
        return f"{program.name} does not accept a {name}."
    if rule.bin == CHECK:
        return f"{program.name}'s published guidance doesn't cover a {name}; check with the provider."
    return f"{program.name} accepts a {name} in the {rule.bin.replace('_', ' ')}."


URBANA = Program(
    key="urbana",
    name="Urbana U-Cycle (curbside)",
    url="https://www.urbanail.gov/public-works/page/acceptable-recyclables",
    keep_lids=True,  # "Leave caps/lids on bottles and jars."
    rules={
        "plastic_bottle": ItemRule(RECYCLING, "rinse", quote="Any color plastic food or beverage container ... Rinse all containers. Leave caps/lids on bottles and jars."),
        "plastic_container": ItemRule(RECYCLING, "rinse", quote="Resins 1-7 accepted, e.g. 5 PP 'Yogurt cups ... deli trays', 6 'Rigid #6 plastics only, such as ... disposable cups' (No Styrofoam). Rinse all containers."),
        "plastic_film": ItemRule(TRASH, "reject", quote="Not accepted: Plastic bags; Plastic film, such as Ziploc bags, bread bags; Food packaging wrappers, such as chip bags."),
        "glass_bottle_jar": ItemRule(RECYCLING, "rinse", quote="All colors of glass bottles and jars. Rinse all containers. Leave caps/lids on."),
        "metal_can": ItemRule(RECYCLING, "rinse", quote="Clean aluminum cans and foil; Steel cans."),
        "cardboard_box": ItemRule(RECYCLING, "reject", always=(FLATTEN,), quote="Cardboard. Flatten all boxes. Remove food box liners or plastic film. Not accepted: food-soiled boxes."),
        "paperboard_box": ItemRule(RECYCLING, "reject", always=(FLATTEN,), quote="Waxed paperboard (cereal and frozen food boxes) OK. Remove food box liners or plastic film. Flatten all boxes."),
        "pizza_box": ItemRule(RECYCLING, "reject", always=(FLATTEN,), quote="Not accepted: Food-soiled boxes, such as pizza boxes, take-out containers."),
        "paper_cup": ItemRule(TRASH, "reject", quote="Not accepted: Single-use paper products, such as paper towels, napkins, tissue paper, cups/plates."),
        "egg_carton": ItemRule(CHECK, "unknown", quote="Not accepted: Styrofoam (foam) products, such as egg cartons. Paper/pulp egg cartons are not mentioned."),
        "food_waste": ItemRule(TRASH, "reject", quote="Not accepted: Food waste/organics."),
    },
    notes=["Straws aren't mentioned; plastic cutlery is not accepted, so we treat straws as trash."],
)

UIUC = Program(
    key="uiuc",
    name="UIUC campus bins",
    url="https://fs.illinois.edu/waste-management-recycling/",
    keep_lids=True,  # not stated; we don't invent a removal step
    rules={
        "plastic_bottle": ItemRule(BOTTLES_CANS, "rinse", quote="Bins for Bottles & Cans. Acceptable: Plastic bottles (#1 & #2), Aluminum."),
        "plastic_container": ItemRule(TRASH, "reject", quote="Bins for Bottles & Cans. Unacceptable: Non-bottle shaped plastics."),
        "plastic_film": ItemRule(TRASH, "reject", quote="Only plastic bottles #1 & #2 are accepted; Candy Wrappers are listed as unacceptable."),
        "glass_bottle_jar": ItemRule(TRASH, "reject", quote="Bins for Bottles & Cans. Unacceptable: Non-bottle shaped plastics, Steel, Tin, Glass."),
        "metal_can": ItemRule(BOTTLES_CANS, "rinse", quote="Bins for Bottles & Cans. Acceptable: Aluminum. (Steel and tin are unacceptable.)"),
        "cardboard_box": ItemRule(CARDBOARD_DUMPSTER, "unknown", quote="Cardboard is unacceptable in paper bins; it goes in 'cardboard only' dumpsters at select locations."),
        "paperboard_box": ItemRule(CHECK, "unknown", quote="Paper bins accept office paper, newspaper, magazines, envelopes, junk mail, books, folders. Paperboard food boxes are not listed."),
        "pizza_box": ItemRule(CARDBOARD_DUMPSTER, "unknown", quote="Cardboard goes in 'cardboard only' dumpsters. Food-soiled cardboard is not mentioned."),
        "paper_cup": ItemRule(TRASH, "reject", quote="Bins for Paper. Unacceptable: ... Coffee Cups."),
        "egg_carton": ItemRule(CHECK, "unknown", quote="Egg cartons are not mentioned."),
        "food_waste": ItemRule(TRASH, "reject", quote="No campus food-scrap bin is described; composting requires contacting Environmental Compliance."),
    },
    notes=[
        "Bottle resin numbers (#1/#2) aren't visible in a photo; we assume common drink bottles and jugs are #1/#2.",
        "We assume metal drink cans are aluminum (steel and tin are not accepted).",
        "Rinsing/emptying isn't stated by UIUC; we apply EPA guidance (keep food and liquids out).",
    ],
)

PROGRAMS = {p.key: p for p in (URBANA, UIUC)}

for _p in PROGRAMS.values():
    assert set(_p.rules) == set(ITEM_TYPES), f"{_p.key} rules must cover every item type"


def material_only_decision(material: str) -> Decision:
    """Baseline: what material-only guidance says (the same answer in every city).

    'Plastic, paper, glass and metal go in recycling; food goes in compost.'
    No preparation steps and no notion of local rules.
    """
    if material == "organic":
        return Decision(COMPOST, (), "Food and organics go in compost.", "generic guidance")
    return Decision(RECYCLING, (), f"{material.replace('_', ' ')} is recyclable.", "generic guidance")


CONDITIONS_FOR_GT = ["clean", "liquid", "food_residue", "grease", "mixed_materials"]


def ground_truth(program: Program, item: str, condition: str, component: str):
    """The correct decision for a labeled photo, or None if it can't be determined.

    If the photo's condition is unknown (e.g. you can't see inside an opaque
    bottle), the decision is still known when it's the same for every possible
    condition (e.g. a paper cup is trash in Urbana no matter what).
    """
    component = component or "none"
    if condition:
        return program.decide(item, condition, component)
    options = {program.decide(item, c, component).key() for c in CONDITIONS_FOR_GT}
    if len(options) == 1:
        return program.decide(item, "clean", component)
    return None
