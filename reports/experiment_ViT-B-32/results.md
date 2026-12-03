# SmartCycle results

Data: 27 of our phone photos (test only), PSU 9200 train / 2300 test, TrashNet 2390. Model: OpenCLIP ViT-B-32 laion2b_s34b_b79k.

## Recognition

| Task | Model | PSU test | Our photos |
|---|---|---|---|
| Item type (11 classes) | CLIP zero-shot | 78% | 93% |
| Item type (4 PSU classes) | CLIP + logistic regression (train 99%) | 98% | 86% (n=14) |
| Material | MobileNetV2 trained on TrashNet (TrashNet test 95%) | 62% | 41% |
| Material | CLIP zero-shot (TrashNet 78%) | 80% | 93% |
| Condition (given item) | CLIP zero-shot | n/a | 46% (n=13) |
| Lid/straw (given item) | CLIP zero-shot | n/a | 33% (n=18) |

## Recommendations (right outcome: recycle/trash/ask provider, AND right cleaning steps)

### Our phone photos

| System | Urbana U-Cycle (curbside) | UIUC campus bins |
|---|---|---|
| Material-only (MobileNet) | 25% (n=16; contamination 75%, lost recyclables 0%) | 6% (n=18; contamination 94%, lost recyclables 0%) |
| Material-only (perfect material) | 25% (n=16; contamination 69%, lost recyclables 0%) | 6% (n=18; contamination 89%, lost recyclables 0%) |
| Item type + local rules | 56% (n=16; contamination 44%, lost recyclables 0%) | 67% (n=18; contamination 33%, lost recyclables 0%) |
| SmartCycle (item + condition) | 62% (n=16; contamination 12%, lost recyclables 0%) | 89% (n=18; contamination 6%, lost recyclables 0%) |
| SmartCycle + asks when unsure | 69% (n=16; contamination 12%, lost recyclables 0%) | 94% (n=18; contamination 6%, lost recyclables 0%) |
| Perfect recognition, other city's rules | 56% (n=16; contamination 0%, lost recyclables 31%) | 50% (n=18; contamination 39%, lost recyclables 0%) |

Questions asked per photo (threshold 0.8): Urbana U-Cycle (curbside) 0.19, UIUC campus bins 0.17

### PSU test set (items assumed clean, no straw)

| System | Urbana U-Cycle (curbside) | UIUC campus bins |
|---|---|---|
| Material-only (MobileNet) | 100% (n=2300; contamination 0%, lost recyclables 0%) | 60% (n=2300; contamination 40%, lost recyclables 0%) |
| Material-only (perfect material) | 100% (n=2300; contamination 0%, lost recyclables 0%) | 60% (n=2300; contamination 40%, lost recyclables 0%) |
| Item type + local rules | 89% (n=2300; contamination 0%, lost recyclables 11%) | 80% (n=2300; contamination 3%, lost recyclables 11%) |
| SmartCycle (item + condition) | 7% (n=2300; contamination 0%, lost recyclables 21%) | 36% (n=2300; contamination 3%, lost recyclables 11%) |
| SmartCycle + asks when unsure | 65% (n=2300; contamination 0%, lost recyclables 7%) | 74% (n=2300; contamination 1%, lost recyclables 3%) |
| Perfect recognition, other city's rules | 60% (n=2300; contamination 0%, lost recyclables 20%) | 60% (n=2300; contamination 40%, lost recyclables 0%) |

Questions asked per photo (threshold 0.8): Urbana U-Cycle (curbside) 0.97, UIUC campus bins 0.69

## Do the two programs disagree?

On 16 of our photos with a known answer under both programs, the correct outcome differs for 44%. Item types whose clean-item answer differs: plastic_container, glass_bottle_jar, paperboard_box.

## Response time

SmartCycle (CLIP + rules) 0.058 s/photo on mps; MobileNet 0.056 s.

## Re-scan case study (sport bottle)

- before (IMG_0581.jpg), Urbana U-Cycle (curbside): CLIP sees plastic_bottle, condition [clean 12%, liquid 88%, food_residue 0%] → Empty out any liquid. Then: recycling.
- before (IMG_0581.jpg), UIUC campus bins: CLIP sees plastic_bottle, condition [clean 12%, liquid 88%, food_residue 0%] → Empty out any liquid. Then: bottles cans bin.
- after (IMG_0578.jpg), Urbana U-Cycle (curbside): CLIP sees plastic_bottle, condition [clean 21%, liquid 78%, food_residue 1%] → unsure, asks the user → Put it in: recycling.
- after (IMG_0578.jpg), UIUC campus bins: CLIP sees plastic_bottle, condition [clean 21%, liquid 78%, food_residue 1%] → unsure, asks the user → Put it in: bottles cans bin.
