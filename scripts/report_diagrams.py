"""Draw the two diagrams in the final report: the pipeline (Figure 2) and CLIP recognition (Figure 3).

Run:  python -m scripts.report_diagrams      -> report/figures/pipeline.png, recognition.png
"""
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
OUT = str(Path(__file__).resolve().parent.parent / "report" / "figures") + "/"
BLUE, BRICK, OCHRE, DARK = "#2a6f97", "#a8461f", "#8a6d1d", "#12312b"

def box(ax, x, y, w, h, title, sub, color, fill="white", tc="black", fs=(10.5, 8.5)):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fill, ec=color, lw=2))
    ax.text(x + w/2, y + h*0.68, title, ha="center", va="center", fontsize=fs[0], weight="bold", color=tc)
    ax.text(x + w/2, y + h*0.30 - (0.03 if sub.count("\\n") else 0), sub, ha="center", va="center", fontsize=fs[1], color=tc if tc != "black" else "#333", linespacing=1.15)

def arrow(ax, a, b, label=None, off=(0, 0.08), style="-|>", ls="-", rad=0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=13, lw=1.6, color=DARK, linestyle=ls,
                                 connectionstyle=f"arc3,rad={rad}"))
    if label:
        ax.text((a[0]+b[0])/2 + off[0], (a[1]+b[1])/2 + off[1], label, ha="center", fontsize=8.5, color=DARK)

# ---------- Figure 1: pipeline ----------
fig, ax = plt.subplots(figsize=(13, 3.3)); ax.set_xlim(0, 13); ax.set_ylim(0, 3.3); ax.axis("off")
W, H, Y = 1.6, 1.15, 1.55
steps = [("1. Pick program", "Urbana curbside\nor UIUC campus", OCHRE),
         ("2. Take photo", "phone camera\n(the sensor)", DARK),
         ("3. Pre-process", "fix rotation, drop GPS,\ncrop to 224x224", DARK),
         ("4. Recognize", "CLIP ViT-L/14:\nitem, condition,\nlid/straw + confidence", BLUE),
         ("5. Ask if unsure", "item: if conf. < 0.8\ncondition: if < 0.8\nand it matters", OCHRE),
         ("6. Apply rules", "rule table:\nbin + prep steps\n+ official quote", BRICK),
         ("7. Ready?", "any prep steps\nleft?", BRICK)]
xs = [0.1 + i*1.85 for i in range(7)]
for x, (t, s_, c) in zip(xs, steps): box(ax, x, Y, W, H, t, s_, c, fs=(9.5, 7.8))
for i in range(6): arrow(ax, (xs[i]+W+0.03, Y+H/2), (xs[i+1]-0.03, Y+H/2))
box(ax, 11.95, 0.12, 0.95, 0.8, "Final bin", "+ reason", DARK, fill=DARK, tc="white")
arrow(ax, (12.42, Y-0.03), (12.42, 0.95), "yes", off=(0.2, 0))
ax.plot([11.5, 11.5, xs[1]+W/2], [Y-0.03, 0.45, 0.45], color=DARK, lw=1.6, ls="--")
arrow(ax, (xs[1]+W/2, 0.45), (xs[1]+W/2, Y-0.03), ls="--")
ax.text(11.62, 1.1, "no", fontsize=8.5, color=DARK)
ax.text(7.25, 0.6, "Not ready: user preps the item (empty, rinse, remove film/straw) and re-scans; not ready on scan 3 -> trash",
        ha="center", fontsize=8.5, color=DARK, style="italic")
ax.text(xs[3]+W/2, Y+H+0.2, "AI", ha="center", fontsize=10, color=BLUE, weight="bold")
ax.text((xs[5]+xs[6]+W)/2, Y+H+0.2, "Rules", ha="center", fontsize=10, color=BRICK, weight="bold")
fig.savefig(OUT + "pipeline.png", dpi=250, bbox_inches="tight"); plt.close(fig)

# ---------- Figure 2: recognition ----------
fig, ax = plt.subplots(figsize=(5.2, 4.3)); ax.set_xlim(0, 5.2); ax.set_ylim(0, 4.3); ax.axis("off")
w, h = 2.25, 0.62
box(ax, 0.1, 3.55, w, h, "Photo (224x224x3)", "after pre-processing", DARK)
box(ax, 2.85, 3.55, w, h, "Text prompts", "1-4 per class, written by us", DARK)
box(ax, 0.1, 2.6, w, h, "Image encoder", "ViT-L/14 (frozen)", BLUE)
box(ax, 2.85, 2.6, w, h, "Text encoder", "12 layers; average per class", BLUE)
box(ax, 0.1, 1.65, w, h, "Image embedding", "768 numbers, length 1", BLUE)
box(ax, 2.85, 1.65, w, h, "Class embeddings", "768 numbers each, length 1", BLUE)
box(ax, 0.35, 0.62, 4.5, 0.7, "Cosine similarity x 100, then softmax", "probabilities; top class = prediction,\nits probability = confidence", BLUE)
for x in (0.1 + w/2, 2.85 + w/2):
    arrow(ax, (x, 3.53), (x, 3.24)); arrow(ax, (x, 2.58), (x, 2.29))
arrow(ax, (0.1 + w/2, 1.63), (1.9, 1.34)); arrow(ax, (2.85 + w/2, 1.63), (3.3, 1.34))
ax.text(2.6, 0.28, "Image encoded once; matched 3 times: item (11) -> condition (1-4) -> lid/straw (3)", ha="center", fontsize=8.5, color=DARK)
ax.text(2.6, 0.04, "Text side is computed once at start-up; CLIP weights are never changed.", ha="center", fontsize=8.5, color="#444", style="italic")
fig.savefig(OUT + "recognition.png", dpi=250, bbox_inches="tight"); plt.close(fig)
print("ok")
