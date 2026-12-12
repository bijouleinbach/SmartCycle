"""Draw the two diagrams in the final report: the pipeline (Figure 2) and CLIP recognition (Figure 3).

Plain-language labels only; the technical numbers (224x224 input, 768-dim vectors,
scale of 100, 0.8 threshold) are explained in the paper's text and captions.

Run:  python -m scripts.report_diagrams      -> report/figures/pipeline.png, recognition.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parent.parent / "report" / "figures"
BLUE, BRICK, OCHRE, DARK = "#2a6f97", "#a8461f", "#8a6d1d", "#12312b"
LQ, RQ, ARR = "“", "”", "→"


def box(ax, x, y, w, h, title, sub, color, fill="white", tc="black", fs=(11, 9.5)):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fill, ec=color, lw=2.2))
    if sub:
        n = sub.count("\n") + 1
        ax.text(x + w / 2, y + h - 0.2, title, ha="center", va="center", fontsize=fs[0], weight="bold", color=tc)
        ax.text(x + w / 2, y + (h - 0.36) / 2, sub, ha="center", va="center", fontsize=fs[1],
                color=tc if tc != "black" else "#222", linespacing=1.2)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=fs[0], weight="bold", color=tc)


def arrow(ax, a, b, ls="-"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=14, lw=1.8, color=DARK, linestyle=ls))


# ---------- Figure 2: pipeline ----------
fig, ax = plt.subplots(figsize=(10.5, 2.65))
ax.set_xlim(0, 10.5); ax.set_ylim(-0.06, 2.65); ax.axis("off")
W, H, Y, GAP = 1.33, 1.15, 1.1, 1.47
steps = [("1. Pick", "Urbana or\nUIUC rules", OCHRE),
         ("2. Photo", "phone\ncamera", DARK),
         ("3. Process", "rotate, resize,\nremove GPS", DARK),
         ("4. Identify", "item type,\ncondition,\nlid or straw", BLUE),
         ("5. Ask?", "user confirms\nif AI is unsure", OCHRE),
         ("6. Rules", "bin, steps,\nofficial quote", BRICK),
         ("7. Ready?", "all preparation\ncomplete?", BRICK)]
xs = [0.05 + i * GAP for i in range(7)]
for x, (t, s, c) in zip(xs, steps):
    box(ax, x, Y, W, H, t, s, c, fs=(10.5, 9))
for i in range(6):
    arrow(ax, (xs[i] + W + 0.01, Y + H / 2), (xs[i + 1] - 0.01, Y + H / 2))
ax.text(xs[3] + W / 2, Y + H + 0.15, "AI (CLIP)", ha="center", fontsize=11, color=BLUE, weight="bold")
ax.text((xs[5] + xs[6] + W) / 2, Y + H + 0.15, "Rules (no AI)", ha="center", fontsize=11, color=BRICK, weight="bold")
# yes: down to the final answer (right side). no: dashed loop from the left side back to the photo.
yx = xs[6] + W - 0.32
arrow(ax, (yx, Y - 0.03), (yx, 0.6))
ax.text(yx + 0.08, 0.8, "yes", fontsize=10, color=DARK)
box(ax, xs[6] + 0.42, 0.02, W - 0.37, 0.55, "Final bin", "", DARK, fill=DARK, tc="white", fs=(10, 9))
lx = xs[6] + 0.22
ax.plot([lx, lx, xs[1] + W / 2], [Y - 0.03, 0.28, 0.28], color=DARK, lw=1.8, ls="--")
arrow(ax, (xs[1] + W / 2, 0.28), (xs[1] + W / 2, Y - 0.03), ls="--")
ax.text(lx - 0.08, 0.8, "no", fontsize=10, color=DARK, ha="right")
ax.text((xs[1] + W / 2 + lx) / 2, 0.4, "Not ready: prepare the item and take a new photo (trash after 3 scans)",
        ha="center", fontsize=10, color=DARK, style="italic")
fig.savefig(OUT / "pipeline.png", dpi=250, bbox_inches="tight"); plt.close(fig)

# ---------- Figure 3: recognition, using the cup in Figure 1 as the example ----------
fig, ax = plt.subplots(figsize=(4.8, 3.75))
ax.set_xlim(0, 4.8); ax.set_ylim(0, 3.75); ax.axis("off")
w, L, R = 2.15, 0.1, 2.55
box(ax, L, 2.85, w, 0.85, "Photo", "the cup in\nFigure 1", DARK)
box(ax, R, 2.85, w, 0.85, "Class descriptions", f"e.g. {LQ}a photo of a [item]\nwith liquid inside{RQ}", DARK)
box(ax, L, 1.95, w, 0.62, "Image encoder", f"photo {ARR} vector", BLUE)
box(ax, R, 1.95, w, 0.62, "Text encoder", "one vector per class", BLUE)
box(ax, 0.6, 0.72, 3.6, 0.88, "Score each class", f"highest-scoring class: {LQ}liquid{RQ}\nits score, 92%, is the confidence", BLUE)
for x in (L + w / 2, R + w / 2):
    arrow(ax, (x, 2.83), (x, 2.59))
arrow(ax, (L + w / 2, 1.93), (1.75, 1.62)); arrow(ax, (R + w / 2, 1.93), (3.05, 1.62))
ax.text(2.4, 0.35, f"Done three times: item type {ARR} condition {ARR} lid/straw", ha="center", fontsize=9.5, color=DARK)
ax.text(2.4, 0.08, "CLIP is used as is; we never train it.", ha="center", fontsize=9.5, color="#444", style="italic")
fig.savefig(OUT / "recognition.png", dpi=250, bbox_inches="tight"); plt.close(fig)
print("ok")
