# Course requirements and notes

SE 498 *AI-Driven Intelligent Systems: From Sensing to Discovery*, UIUC, Fall 2026,
Prof. Yiwen Dong. Group 4: Tian, Bijou, Aparajita.

The original PDFs are not in this repo (copyrighted, and the repo is public). Ask
Bijou for them, and keep any local copy in `course/` (gitignored). This file is a
summary.

## Deadlines
| Date | What |
| --- | --- |
| **Thu Dec 3, 2026** | In-person project discussion. Bring a final presentation draft and a report outline draft. |
| **Tue Dec 8, 2026** | Final presentation, in person. 15 min + 5 min Q&A. |
| **Sat Dec 12, 2026** | Final report due. |

## What the project has to be (Project Guidelines)
- Theme: "From Sensing to AI-Driven Discovery". The system needs sensing + AI.
  **AI is mandatory.** Per the Week 1 slides, sensing + modeling are required and
  **actuation is the bonus**. Our sensor is the phone camera.
- Using **existing/open datasets instead of collecting our own is explicitly
  allowed** (Week 4: "no sensor is needed"), but we must be able to explain how
  each dataset was collected.
- Emphasize **what is new**. The report intro must "EMPHASIZE your innovation".
- **The GitHub repo must reproduce the project.** Points are deducted otherwise.

## Final presentation (15 min + 5 min Q&A, peer-reviewed by classmates)
Seven required parts, in order:
1. Motivation
2. Goal
3. Related work
4. System overview
5. Unique challenges and solutions
6. Evaluation and results
7. Conclusions and future work

Classmates score it with the "Final Presentation Peer Review" form, which covers
the same seven parts plus delivery.

## Final report
Max **6 pages including references**, **ACM double-column LaTeX** (Overleaf).
Sections:
- Abstract
- Introduction (emphasize the innovation)
- Related work: pros **and** limitations of each
- System: overview, challenges, the AI model (type, architecture, how it's trained
  and tested), other issues (privacy, usability, cost, effects of mistakes)
- Evaluation: "how much data do you use/collect", specific and quantitative, with
  labeled figures and tables
- Conclusions
- Authorship statement (who did what)

## Lecture notes that matter for the project
- **Week 1, Project Formulation:** five questions: motivation with evidence, a goal
  that matches the motivation, existing systems, what you'll do differently,
  benefits. The literature review should be a table of existing work in mutually
  exclusive categories, with pros and cons. AI-assisted research is fine, but *you*
  verify sources.
- **Week 4, Sensor choice and app development:** open datasets are allowed in place of
  your own data collection (explain how they were collected). Sensing questions:
  how often, where and when, environment, sensitivity, range, cost.
- **Week 8, AI/ML practice:** data prep → model → train → test. Label availability
  decides the learning type. **Always compare with a simple baseline.** Hold out a
  test set or cross-validate. Report train vs. test (bias/variance, overfitting).
  "Simplest model wins." **"'AI did it' is not a justification"**: justify the
  problem definition, model choice and evaluation.
- **Lecture 10, Classification:** KNN/prototypes, logistic regression, perceptron,
  SVM + kernels. Our CLIP zero-shot classifier is a nearest-prototype classifier
  (text embeddings as prototypes). The linear probe is logistic regression on
  CLIP embeddings.
- **Lecture 11 (recap only):** Neural-Symbolic AI and Context-Aware AI. A vision
  model plus an explicit rule engine plus a selected location fits both.
- **Lecture 12, Multimodal sensing and learning:** early/intermediate/late fusion,
  joint vs. coordinated representations. One challenge is **lack of labels, solved
  by cross-modal alignment (CLIP, Radford 2021)**. SmartCycle = image + program rule
  text, late (decision-level) fusion. CLIP itself is a coordinated image–text
  representation.
- **Lecture 13, LLMs and foundation models:** foundation models are task-agnostic,
  trained on broad data, adapted by fine-tuning (SFT, LoRA/adapters). CLIP =
  contrastive image–text pretraining. The team-discussion slide asks how foundation
  models can help your project; zero-shot / linear-probe CLIP is the answer.
- **Assignment 2 (Lectures 5–7):** hand-crafted image features. `src/features.py`
  has them, but they aren't used in the final system. They could be added as one
  more simple baseline (features → logistic regression/SVM).
