# Glossary

- **Program:** one recycling authority's rules, e.g. Urbana U-Cycle curbside or
  UIUC campus bins. A `Program` in `src/programs.py`.
- **Item type:** one of 11 classes in `src/items.py`: plastic_bottle,
  plastic_container, plastic_film, glass_bottle_jar, metal_can, cardboard_box,
  paperboard_box, pizza_box, paper_cup, egg_carton, food_waste.
- **Condition:** clean, liquid, food_residue, grease, mixed_materials (e.g. plastic
  film inside a box).
- **Component:** none, lid, straw.
- **Decision:** the bin plus prep steps (EMPTY, RINSE, REMOVE_STRAW, REMOVE_LID,
  REMOVE_FILM, FLATTEN), the reason, and the quoted source.
- **Outcome:** recycle / trash / compost / check (ask your provider). Bins with
  different names in different programs ("recycling cart" vs. "bottles & cans bin")
  count as the same outcome.
- **Correct decision:** same outcome and same prep steps as the ground truth.
  FLATTEN is ignored because it never changes where the item goes.
- **Ground truth:** what the official rule says for the labeled item type,
  condition and component. If the condition isn't labeled, the photo only counts
  when the answer is the same for every possible condition.
- **Contamination:** the system says recycle, but the right answer is trash or
  check. This is the costly error, because it spoils recycling loads.
- **Lost recyclable:** the system says trash, but the item is recyclable.
- **Unnecessary prep:** right bin, but extra or missing steps.
- **Material-only baseline:** what most apps do: "plastic → recycle". This uses
  `material_only_decision`.
- **Zero-shot:** CLIP compares the photo with text descriptions ("a photo of a pizza
  box with grease stains"). It's not trained on our classes.
- **Linear probe:** logistic regression trained on CLIP image embeddings (PSU train).
- **Ask when unsure:** if the top probability is < 0.8 and the possible answers
  lead to different decisions, ask the user: item first, then condition (at most 2
  questions; the app never asks about lid/straw).
- **Re-scan:** after the user prepares the item, a new photo is checked before the
  final bin.
