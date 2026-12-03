"""Rule-layer tests: each one pins a sentence from an official program page."""

from src import programs as P
from src.items import ITEM_TYPES


def test_every_program_covers_every_item_type():
    for prog in P.PROGRAMS.values():
        assert set(prog.rules) == set(ITEM_TYPES)


def test_same_item_different_programs():
    # Urbana: "All colors of glass bottles and jars." UIUC: "Unacceptable: ... Glass."
    assert P.URBANA.decide("glass_bottle_jar").bin == P.RECYCLING
    assert P.UIUC.decide("glass_bottle_jar").bin == P.TRASH
    # UIUC: "Unacceptable: Non-bottle shaped plastics". Urbana accepts resins 1-7.
    assert P.URBANA.decide("plastic_container").bin == P.RECYCLING
    assert P.UIUC.decide("plastic_container").bin == P.TRASH


def test_urbana_food_soiled_pizza_box_is_trash():
    assert P.URBANA.decide("pizza_box", "grease").bin == P.TRASH
    assert P.URBANA.decide("pizza_box", "clean").bin == P.RECYCLING


def test_uiuc_soiled_pizza_box_is_not_covered():
    assert P.UIUC.decide("pizza_box", "grease").bin == P.CHECK


def test_liquid_means_empty_first():
    d = P.URBANA.decide("plastic_bottle", "liquid", "lid")
    assert d.bin == P.RECYCLING and d.steps == (P.EMPTY,)
    assert not d.ready


def test_urbana_keeps_caps_on():
    # "Leave caps/lids on bottles and jars."
    assert P.REMOVE_LID not in P.URBANA.decide("plastic_bottle", "clean", "lid").steps


def test_straw_removed():
    assert P.URBANA.decide("plastic_container", "clean", "straw").steps[0] == P.REMOVE_STRAW


def test_paper_cup_trash_in_both():
    for prog in P.PROGRAMS.values():
        assert prog.decide("paper_cup", "liquid", "lid").bin == P.TRASH


def test_material_only_baseline_ignores_location():
    assert P.material_only_decision("glass").bin == P.RECYCLING
    assert P.material_only_decision("organic").bin == P.COMPOST


def test_ground_truth_unknown_condition():
    # A paper cup is trash no matter what's inside, so the answer is known...
    assert P.ground_truth(P.URBANA, "paper_cup", "", "lid").bin == P.TRASH
    # ...but for an opaque bottle we can't tell whether it still needs emptying.
    assert P.ground_truth(P.URBANA, "plastic_bottle", "", "lid") is None


def test_scoring_ignores_bin_names_and_flatten():
    a = P.Decision(P.BOTTLES_CANS, ())
    b = P.Decision(P.RECYCLING, ())
    assert a.key() == b.key()
    assert P.Decision(P.RECYCLING, (P.FLATTEN,)).key() == b.key()
