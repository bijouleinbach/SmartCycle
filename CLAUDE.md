# SmartCycle: context for Claude Code

This file is loaded automatically by Claude Code. It orients you; the details are
in `docs/context/`. Read those before making plans or changing the evaluation.

## What this is
Group 4's final project for SE 498 *AI-Driven Intelligent Systems: From Sensing to
Discovery* (UIUC, Fall 2026, Prof. Yiwen Dong). Team: Tian, Bijou, Aparajita.

SmartCycle: the user picks where they are (a recycling program), takes a phone
photo of an item, and gets the bin **under that program's official rules**, plus
prep steps (empty, rinse, remove straw/film). If the item isn't ready, the user
prepares it and re-scans.

- **AI:** CLIP zero-shot (OpenCLIP ViT-L/14) recognizes item type (11), visible
  condition, lid/straw. `src/clip_model.py`, prompts in `src/items.py`.
- **Rules (no AI):** `src/programs.py`, Urbana U-Cycle curbside and UIUC campus bins,
  each rule quoting its official source.
- **Ask when unsure:** if top probability < 0.8 *and* the answer would change the
  decision, ask the user about the item, then the condition (at most 2 questions;
  never about lid/straw; at 0.8 the average is 0.19 Urbana / 0.06 UIUC). `src/smartcycle.py`.
  Note: `src/experiment.py` can also simulate a lid/straw question (never fires on our
  photos; 7 and 4 of 2,300 PSU photos).
- **Evaluation:** `python -m src.experiment` → `reports/experiment/results.md` + figures.

## Read next
| File | What's in it |
| --- | --- |
| `docs/context/COURSE.md` | Course requirements, deadlines, grading, what the deliverables need, lecture notes that matter |
| `docs/context/HISTORY_AND_DECISIONS.md` | Original proposal, professor's feedback, how the plan changed and why |
| `docs/context/STATUS.md` | What's built, current results, known weaknesses, open to-dos, who owns what |
| `docs/context/GLOSSARY.md` | Terms used in the code and report (ground truth, contamination, etc.) |
| `README.md` | How to install, run, reproduce results |
| `docs/ITERATION_PLAN.md` | Sep 29 plan (older; `docs/context/` supersedes it where they differ) |

## Rules for working in this repo
- **Never commit course materials** (lecture slides, guideline PDFs, the graded
  proposal). They're copyrighted ("redistribution without prior written permission
  is prohibited") and this repo is **public**. Keep them in `course/`, which is
  gitignored. Summaries in `docs/context/` are fine.
- **The project must not depend on our own photos.** Recognition is zero-shot /
  trained on public data (PSU, TrashNet). Our 27 photos are a test set only.
  Don't train on them unless you hold them out properly and say so.
- **Keep AI and rules separate.** Recognition never encodes a city's rules; rules
  never look at pixels.
- **Every number in the report must come from `src/experiment.py`**, so the repo
  reproduces it. Graders deduct points if the GitHub repo can't reproduce results.
- Everything final goes on `main`.
- Run tests with `pytest` (they use the MobileNet path and need no model download).
- The venv was made with `uv`; if `.venv/bin/pip` is missing, use
  `uv pip install --python .venv/bin/python <pkg>`.
- iPhone photos are HEIC: convert first (`sips -s format jpeg in.HEIC --out out.jpg`
  on macOS), then `python -m scripts.add_photos <folder>`.
