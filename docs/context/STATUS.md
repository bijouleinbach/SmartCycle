# Status (as of Dec 3, 2026)

## What's built
| Part | Where | Notes |
| --- | --- | --- |
| Recognition | `src/clip_model.py`, `src/items.py` | CLIP zero-shot, prompt ensembling. Model chosen with env `SMARTCYCLE_CLIP` (default `ViT-L-14:laion2b_s32b_b82k`). Embeddings cached in `cache/`. |
| Rules | `src/programs.py` | `URBANA`, `UIUC`. `Program.decide(item, condition, component)` → `Decision(bin, steps, reason, source)`. |
| Loop | `src/smartcycle.py` | Scan → ask if unsure and it matters → decision → re-scan. Max 3 attempts, then trash. CLI: `python -m src.smartcycle --program urbana photo.jpg` |
| Evaluation | `src/experiment.py` | All systems, both programs, figures. Output: `reports/experiment/` |
| Web app | `app/server.py`, `app/static/index.html` | `python -m app.server` → http://localhost:8000. Program picker, QR hand-off to phone. `SMARTCYCLE_MODEL=mobilenet` uses the old baseline. |
| Baseline | `src/model.py` | MobileNetV2 trained on TrashNet (material only). Checkpoint `checkpoints/smartcycle.pt` (not committed; `python -m src.model` rebuilds it). |
| Data scripts | `scripts/download_psu.py`, `scripts/download_trashnet.py`, `scripts/add_photos.py` | |
| Tests | `tests/` | `pytest`, 32 tests, no model download needed |
| Older prototype | `src/rules.py`, `src/pipeline.py`, `src/eval.py`, `src/features.py` | Material-only MVP and Assignment 2 features. Still works, not the main system. |

## Data
- **PSU recycling dataset:** 9,200 train / 2,300 test, 128×128 px, 5 classes mapped
  to paperboard box, glass bottle/jar, metal can, plastic bottle. Single items on
  plain backgrounds, assumed clean. Singh et al., arXiv:2110.15108.
- **TrashNet:** 2,390 images, material only. Used to train the MobileNet baseline.
- **Our photos:** 27 photos of 17 items, `data/<phone>/labeled/labels.csv`.
  Columns: `filename,item_type,material,condition,component,stage,pair_id`.
  Claude labeled them first; **the group still needs to check the labels.** The
  only before/after pair is the sport bottle (`iphone16promax`: IMG_0581/0582
  before, IMG_0578 after).

## Headline results (ViT-L/14, `reports/experiment/results.md`)
"Correct" means the right outcome (recycle / trash / compost / ask provider) **and** the
right prep steps.

| System | Urbana (n=16) | UIUC campus (n=18) |
| --- | --- | --- |
| Material-only (MobileNet) | 25% | 6% |
| Item type + local rules | 56% | 72% |
| SmartCycle (item + condition) | 62% | 94% |
| **SmartCycle + asks when unsure** | **75%** (6% contamination) | **94%** (0% contamination) |
| Perfect recognition, other city's rules | 56% | 50% |

Other results:
- **Recognition:**
  - Item type, zero-shot: 100% on our photos, 89% on PSU test.
  - Linear probe: 99% train, 99% test, 86% on our photos.
  - MobileNet material baseline: 95% on TrashNet test, but only 62% on PSU and 41% on our photos (it doesn't transfer).
- **Programs disagree** on 44% of our photos with a known answer under both, and on 5 of 11 item types.
- **Questions asked:** 0.19 per photo (Urbana), 0.06 per photo (UIUC). The threshold sweep is in `ask_tradeoff.png`.
- **Speed:** about 0.055 s per photo (CLIP pre-processing, encoding and classification + rules, after the image is loaded; mean on Apple MPS; varies a little between runs).

## Known weaknesses (say these honestly in the report)
- **Condition recognition is weak: 46% (n=13).** CLIP often sees clear plastic as
  "has liquid". This is why asking the user is part of the design.
- **Re-scan case study fails with ViT-L/14.** The emptied sport bottle still reads
  "liquid 94%" (91% before), confidently, so it never asks. ViT-B/32 dropped to 78% and
  asked. Fix: always confirm condition on a re-scan, or train a condition classifier
  on labeled before/after photos (future work).
- Small test set: 16–18 photos per program.
- PSU images are assumed clean with no straw, so PSU only tests item recognition plus rules.
- The rules assume bottles are #1/#2 and cans are aluminum (resin codes aren't visible in photos).
- The rules were read on Dec 3, 2026, and programs change.

## Open to-dos
- [ ] **Everyone:** check the labels in `data/*/labeled/labels.csv`.
- [ ] More photos, especially **before/after pairs** (same item as found, then
      after emptying/rinsing; same `pair_id`, `stage` before/after). Rerun
      `python -m src.experiment` afterwards. All numbers and figures update.
- [ ] Tell the professor the data plan changed (public datasets + our photos as test set).
- [ ] Final presentation (Dec 8): the deck draft exists. Bijou owns it; ask her for the link.
- [ ] Final report (Dec 12): an outline exists. Bijou owns it; ask for the link. Write it in the ACM LaTeX template on Overleaf, including an authorship statement.
- [ ] Optional: add the Assignment 2 hand-crafted features (`src/features.py`) as one more
      simple baseline.
- [ ] Teammate branches not yet merged into `main`:
      - `aparajita-data-analysis`: Part II feature-analysis script + labels
      - `tian-mobile-demo`: React Native app with simulated results, not connected to the model
      Decide what to merge.

## Reproducing everything
See `README.md` → Quick start. Short version:
```bash
pip install -r requirements.txt
python -m scripts.download_trashnet && python -m scripts.download_psu
python -m src.model          # MobileNet baseline
python -m src.experiment     # all numbers + figures (downloads CLIP ~1.7 GB once)
SMARTCYCLE_CLIP=ViT-B-32:laion2b_s34b_b79k python -m src.experiment   # smaller-model comparison
```
