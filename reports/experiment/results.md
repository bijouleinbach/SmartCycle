# SmartCycle results

Data: 27 of our phone photos (test only), PSU 9200 train / 2300 test, TrashNet 2390. Model: OpenCLIP ViT-L-14 laion2b_s32b_b82k.

## Recognition

| Task | Model | PSU test | Our photos |
|---|---|---|---|
| Item type (11 classes) | CLIP zero-shot | 89% | 100% |
| Item type (4 PSU classes) | CLIP + logistic regression (train 99%) | 99% | 86% (n=14) |
| Material | MobileNetV2 trained on TrashNet (TrashNet test 95%) | 62% | 41% |
| Material | CLIP zero-shot (TrashNet 82%) | 89% | 100% |
| Condition (given item) | CLIP zero-shot | n/a | 46% (n=13) |
| Lid/straw (given item) | CLIP zero-shot | n/a | 83% (n=18) |

## Recommendations (right outcome: recycle/trash/ask provider, AND right cleaning steps)

### Our phone photos

| System | Urbana U-Cycle (curbside) | UIUC campus bins |
|---|---|---|
| Material-only (MobileNet) | 25% (n=16; contamination 75%, lost recyclables 0%) | 6% (n=18; contamination 94%, lost recyclables 0%) |
| Material-only (perfect material) | 25% (n=16; contamination 69%, lost recyclables 0%) | 6% (n=18; contamination 89%, lost recyclables 0%) |
| Item type + local rules | 56% (n=16; contamination 44%, lost recyclables 0%) | 72% (n=18; contamination 28%, lost recyclables 0%) |
| SmartCycle (item + condition) | 62% (n=16; contamination 12%, lost recyclables 0%) | 94% (n=18; contamination 0%, lost recyclables 0%) |
| SmartCycle + asks when unsure | 75% (n=16; contamination 6%, lost recyclables 0%) | 94% (n=18; contamination 0%, lost recyclables 0%) |
| Perfect recognition, other city's rules | 56% (n=16; contamination 0%, lost recyclables 31%) | 50% (n=18; contamination 39%, lost recyclables 0%) |

Questions asked per photo (threshold 0.8): Urbana U-Cycle (curbside) 0.19, UIUC campus bins 0.06

### PSU test set (items assumed clean, no straw)

| System | Urbana U-Cycle (curbside) | UIUC campus bins |
|---|---|---|
| Material-only (MobileNet) | 100% (n=2300; contamination 0%, lost recyclables 0%) | 60% (n=2300; contamination 40%, lost recyclables 0%) |
| Material-only (perfect material) | 100% (n=2300; contamination 0%, lost recyclables 0%) | 60% (n=2300; contamination 40%, lost recyclables 0%) |
| Item type + local rules | 95% (n=2300; contamination 0%, lost recyclables 4%) | 89% (n=2300; contamination 2%, lost recyclables 6%) |
| SmartCycle (item + condition) | 13% (n=2300; contamination 0%, lost recyclables 22%) | 48% (n=2300; contamination 2%, lost recyclables 6%) |
| SmartCycle + asks when unsure | 83% (n=2300; contamination 0%, lost recyclables 6%) | 88% (n=2300; contamination 1%, lost recyclables 2%) |
| Perfect recognition, other city's rules | 60% (n=2300; contamination 0%, lost recyclables 20%) | 60% (n=2300; contamination 40%, lost recyclables 0%) |

Questions asked per photo (threshold 0.8): Urbana U-Cycle (curbside) 1.06, UIUC campus bins 0.74

## Do the two programs disagree?

On 16 of our photos with a known answer under both programs, the correct outcome differs for 44%. Item types whose clean-item answer differs: plastic_container, glass_bottle_jar, paperboard_box.

## Response time

SmartCycle (CLIP + rules) 0.044 s/photo on mps; MobileNet 0.008 s.

## Re-scan case study (sport bottle)

- before (IMG_0581.jpg), Urbana U-Cycle (curbside): CLIP sees plastic_bottle, condition [clean 8%, liquid 91%, food_residue 1%] → Empty out any liquid. Then: recycling.
- before (IMG_0581.jpg), UIUC campus bins: CLIP sees plastic_bottle, condition [clean 8%, liquid 91%, food_residue 1%] → Empty out any liquid. Then: bottles cans bin.
- after (IMG_0578.jpg), Urbana U-Cycle (curbside): CLIP sees plastic_bottle, condition [clean 5%, liquid 94%, food_residue 1%] → Empty out any liquid. Then: recycling.
- after (IMG_0578.jpg), UIUC campus bins: CLIP sees plastic_bottle, condition [clean 5%, liquid 94%, food_residue 1%] → Empty out any liquid. Then: bottles cans bin.
