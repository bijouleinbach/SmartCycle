# SmartCycle
AI-powered recycling contamination detection and disposal guidance system.

Pick where you are, take a photo of an item, and SmartCycle tells you which bin
it goes in **under that location's official rules**, or what to do first (empty
it, rinse it, pull out the plastic film). After you prepare the item, you
re-scan it and SmartCycle reassesses the new photo before giving the final bin
(it does not compare the two photos directly, and its condition check is the
weakest part of the system):

```
Capture image ──▶ AI model + rules ──▶ Ready? ──yes──▶ Final bin
   ▲                                     │
   │                                     no
   │                                     ▼
   └────── re-scan (new photo) ◀── Prep instruction
```

Project context for teammates: [`CLAUDE.md`](CLAUDE.md) and [`docs/context/`](docs/context/). The older Sep 29 plan is in [`docs/ITERATION_PLAN.md`](docs/ITERATION_PLAN.md).

## How it works

1. **Recognition (AI):** CLIP, a vision-language foundation model (OpenCLIP
   ViT-L/14, LAION-2B), compares the photo with text descriptions to recognize
   the **item type** (11 types, e.g. plastic bottle, plastic tub, pizza box,
   paper cup), its **visible condition** (clean, liquid, food residue, grease,
   plastic inside a box) and **removable parts** (lid, straw). It's zero-shot:
   CLIP is never trained on our photos, so all of them are used for evaluation.
2. **Rules (no AI):** `src/programs.py` holds two real programs, **Urbana
   U-Cycle curbside** and **UIUC campus bins**. Each rule quotes the program's
   own page. Adding a city means adding a profile, not retraining.
3. **Ask, don't guess:** if CLIP's item confidence is below 0.8, the app asks
   what the item is. It asks about the condition only if that confidence is
   below 0.8 *and* the condition changes the answer. It never asks about the
   lid or straw (at most two questions per scan).
4. **Re-scan:** after the user prepares the item, the new photo goes through
   the whole pipeline again. If it's still not ready on the third scan, the app
   says trash (a design choice to avoid contamination, not a program rule).

Results (`python -m src.experiment` → `reports/experiment/results.md`): on our
phone photos (16 eligible for Urbana, 18 for UIUC), and assuming the user
answers the app's questions correctly, SmartCycle gives the right outcome (recycle /
trash / check with provider) and steps
75% (Urbana) / 94% (UIUC campus) of the time vs. 25% / 6% for material-only
guidance. The smaller
ViT-B/32 model is kept as a comparison in `reports/experiment_ViT-B-32/`.

## Quick start

Requires Python 3.11+ (tested on 3.13, macOS).

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m scripts.download_trashnet   # 2,390 public photos (~43 MB) -> data/trashnet/
python -m scripts.download_psu        # 11,500 public photos (~174 MB) -> data/psu/
python -m src.model                   # train the MobileNet baseline: TrashNet only, 5 epochs (~5 min on an M-series Mac)
python -m src.eval                    # its TrashNet test accuracy -> reports/metrics.json (95%, n=358)
python -m src.experiment              # all results + figures -> reports/experiment/ (~2 min first run)
python -m app.server                  # start the web app (downloads CLIP, ~1.7 GB, on first run)
```

Then open **http://localhost:8000**.

- **On a laptop:** scan the QR code with your phone's camera app. Your phone opens the same scan session, so the photo you take on the phone shows up on the laptop. You can also upload a photo from the computer instead.
- **On a phone:** open the address the server prints (e.g. `http://10.0.0.5:8000`) and tap **Take photo**.

Phone and laptop must be on the **same Wi-Fi** while the server runs on a laptop. Some campus networks block devices from reaching each other. If the QR code doesn't load on your phone, try a phone hotspot.

## What's here

| Path | What it does | Owner (plan) |
| --- | --- | --- |
| `src/items.py` | Item types and the text prompts CLIP compares photos against | — |
| `src/clip_model.py` | **AI model**: CLIP zero-shot recognition of item type, condition, lid/straw | — |
| `src/programs.py` | **Rule layer**: Urbana U-Cycle and UIUC campus rules, each quoting its official source | — |
| `src/smartcycle.py` | The loop with CLIP + a selected program, asking the user when unsure | — |
| `src/experiment.py` | Every number and figure for the report: systems vs. baselines, per program | — |
| `scripts/download_psu.py` | Fetches the PSU recycling dataset into our CSV format | — |
| `src/labels.py` | Label schema: material / condition / removable component | Bijou |
| `src/data.py` | Loads every `data/<source>/labeled/labels.csv`, splits train/val/test (keeps before/after pairs together, can hold out one person) | Aparajita |
| `src/model.py` | **Baseline model**: MobileNetV2 (ImageNet-pretrained) + one head per label axis. Training CLI + `Predictor` | Bijou |
| `src/rules.py` | Original placeholder rules for the material-only prototype (`SMARTCYCLE_MODEL=mobilenet`) | Tian |
| `src/pipeline.py` | The detect → prep → re-scan → verify loop (`Session`), plus a terminal version | Tian |
| `src/eval.py` | Accuracy, confusion matrices, accuracy by person, Baseline 1 vs Baseline 2 vs SmartCycle | Aparajita |
| `app/` | Web app (FastAPI + one HTML page): QR hand-off from laptop to phone, upload, live results | — |
| `scripts/download_trashnet.py` | Fetches TrashNet into our CSV format | — |
| `scripts/add_photos.py` | Shrinks your raw phone photos and creates a label spreadsheet for them | — |
| `tests/` | `pytest` tests for the rules, split, loop and web app (no model or data needed) | — |

The AI model and the rule engine are deliberately separate modules, so the report can describe and justify the model on its own (Assignment 3), and changing recycling rules never requires retraining.

## Current status

See [`docs/context/STATUS.md`](docs/context/STATUS.md) for what's built, the
results, known weaknesses and open to-dos. New teammates (and their Claude Code)
should start with [`CLAUDE.md`](CLAUDE.md) and [`docs/context/`](docs/context/).

The older material-only prototype (MobileNet + placeholder rules in
`src/rules.py`) still runs with `SMARTCYCLE_MODEL=mobilenet`; it's the baseline,
not the main system.

## Adding our own photos

1. Put your photos in `data/<your name>/raw/`. That folder is ignored by git, because originals are too big.
2. Run `python -m scripts.add_photos <your name>`. It writes resized copies plus `labels.csv` to `data/<your name>/labeled/`.
3. Fill in `labels.csv` in Excel/Sheets/Numbers. Allowed values (from `src/labels.py`):

| Column | Values |
| --- | --- |
| `material` | plastic, paper_cardboard, glass, metal, organic |
| `condition` | clean, food_residue, grease, liquid, mixed_materials |
| `component` | none, lid, sleeve_label, straw |
| `stage` | before (as found), after (after preparing it) |
| `pair_id` | same value for the before and after photo of one item, e.g. `yogurt1` |

Leave a cell blank if you're unsure; that photo is just skipped for that column.

4. That's it for the main system: CLIP is zero-shot, so new labeled photos are only used for evaluation (`python -m src.experiment` reads every `data/iphone*` folder). The MobileNet baseline trains on TrashNet only; `python -m src.model --sources all` trains it on every labeled folder instead, but then those photos are no longer unseen test data.

Before/after pairs are what let us evaluate the re-scan step, which is the part that distinguishes SmartCycle from the baselines. Shoot both whenever you can.

## Evaluation

The numbers in the final report come from `python -m src.experiment` (`reports/experiment/results.md`); the ViT-B/32 comparison is in `reports/experiment_ViT-B-32/`. The MobileNet baseline's own test accuracy comes from:

```bash
python -m src.eval                          # TrashNet test split (n=358)
```

This writes `reports/metrics.json` and `reports/confusion_<axis>.png`. Its decision metrics show `n/a` because TrashNet has no condition labels.

## Final report

The paper itself is not in this repo yet. `report/figures/` holds every figure it uses. To rebuild the figures and numbers from scratch:

```bash
python -m src.experiment              # all numbers in the paper -> reports/experiment/results.md
python -m scripts.report_plots        # Figures 4-5 of the paper (accuracy bars, question trade-off) -> report/figures/
python -m scripts.report_diagrams     # Figures 2-3 (pipeline and CLIP diagrams) -> report/figures/
python -m scripts.assignment3_plots   # larger versions of these plots (and more) for Assignment 3 -> reports/assignment3/
```

The trained MobileNet baseline used in the paper is included as `checkpoints/smartcycle.pt`, so `python -m src.eval` and the experiment give the reported numbers without retraining (retraining with `python -m src.model` gives very close but not bit-identical results). Figure 1 is a screenshot of the web app (`python -m app.server`).

## Other ways to run it

```bash
python -m src.pipeline before.jpg after.jpg   # the loop in the terminal; extra photos are re-scans
pytest                                        # run tests
PORT=9000 python -m app.server                # different port
PUBLIC_URL=https://your-host python -m app.server   # when deployed online, so the QR code uses that address
```

## Our photos

`data/iphone13`, `data/iphone15pro`, `data/iphone16promax`, `data/iphone18promax`:
27 photos of 17 items, grouped by phone. Used only for evaluation, never for training. Labels
(item type, condition, lid/straw) are in each folder's `labels.csv`.

## Data credits
- PSU recycling dataset: S. Singh, M. Luo, Y. Li, *Generalized Anomaly Detection*, arXiv:2110.15108. https://web.cecs.pdx.edu/~singh/rcyc-web/
- CLIP: A. Radford et al., *Learning Transferable Visual Models From Natural Language Supervision*, ICML 2021. OpenCLIP weights: Cherti et al., 2023; LAION-5B: Schuhmann et al., 2022.
- TrashNet: G. Thung and M. Yang, *Classification of Trash for Recyclability Status*, 2016. https://github.com/garythung/trashnet
