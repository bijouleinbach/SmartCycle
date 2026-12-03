# History and decisions

## The original proposal (Assignment 1)
The user picks a recycling program. The system recognizes:
- item type
- material cues
- visible food or liquid
- removable parts (lid, sleeve)

A separate rule layer gives prep steps, a disposal instruction and an
explanation, and the system asks the user when it's unsure. We planned to start with
bottles, cans, jars and paper/cardboard under one program, then add a second.

The evaluation was to be:
- against official program rules
- against material-only guidance
- with vs. without re-scan
- plus condition recognition, clarification requests and response time

We also promised a 300–500 image pilot dataset of our own (≥60 items, two
independent labelers). That didn't happen; see below.

## Professor's feedback on the proposal
1. **Ground the motivation in the real world** with literature evidence: people sort
   wrong because they don't understand the rules, and the rules vary by place.
   Avoid circular logic ("no one does a second scan, so a second scan is novel").
   Suggested novelty: **combining computer vision with local recycling guidelines**.
2. **The related work should critique technical limitations** tied to that gap,
   not things like "a commercial system doesn't publish its dataset". The re-scan
   step only matters once you show why verification after prep is needed.
3. **Think about dataset availability and ground truth early.**

## What changed, and why (decided Dec 3, 2026)
- **We didn't collect our own dataset.** By December we had 27 photos of 17 items.
  The project was rebuilt so it **doesn't depend on our photos**:
  - Recognition is CLIP zero-shot, so it needs no training data of ours.
  - The baselines and linear probe train on public data: PSU recycling dataset
    (11,500 images) and TrashNet (2,390).
  - Our 27 photos are a **real-phone test set and case study only**.
  - The course explicitly allows open datasets (Week 4). Tell the professor the
    data plan changed and why.
- **Novelty is "CV + local rules"**, following the feedback. The main experiment is
  SmartCycle vs. material-only guidance, scored separately under two real programs
  with different rules. Ground truth = item labels + the official program rule.
  Highlight items where programs disagree: plastic tubs, glass jars, paperboard,
  greasy pizza boxes.
- **Re-scan is a demo + case study, not a main claim.** We have one real before/after
  pair, and it exposed a weakness (see `STATUS.md`).
- **Switched from material classes to 11 item types.** Material alone can't tell a
  plastic bottle (campus bin takes it) from a plastic tub (campus bin doesn't).
- **Switched to the larger CLIP model** (ViT-L/14). ViT-B/32 results are kept in
  `reports/experiment_ViT-B-32/` as a comparison.
- **Photos are grouped by phone, not by person** (`data/iphone13`,
  `data/iphone15pro`, `data/iphone16promax`, `data/iphone18promax`). Phone is
  the variable that matters for a camera sensor.
- **Two programs:** Urbana U-Cycle curbside (urbanail.gov) and UIUC campus bins.
  EPA guidance is the fallback for emptying and rinsing. If a program's
  guidance doesn't cover a case, the answer is "check with your provider", not a
  guess.

## Correction to `docs/ITERATION_PLAN.md`
That plan says sensing and actuation are both "bonus". That's wrong: **sensing +
modeling are required, only actuation is the bonus.** Its three-baseline plan has
also been replaced by the systems in `src/experiment.py`.
