"""Draw Figures 4-6 of the final report at the size they are printed (7 pt text).

Reads reports/experiment/results.json (from `python -m src.experiment`) and the saved
MobileNet checkpoint, so run that first.

Run:  python -m scripts.report_plots     -> report/figures/{train_test,condition_confusion,ask_tradeoff}.png
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "report" / "figures"
RES = json.loads((ROOT / "reports" / "experiment" / "results.json").read_text())
plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5,
                     "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "axes.spines.top": False,
                     "axes.spines.right": False})
BLUE, LIGHT, BRICK, ORANGE = "#2a6f97", "#8fb3c9", "#a8461f", "#e07a5f"


def train_test():
    from scripts.assignment3_plots import mobilenet_train_accuracy
    r = RES["recognition"]
    groups = [
        ("Logistic reg. on CLIP\n(trained on PSU)", [("train", r["item_linear_probe"]["psu_train"]),
                                                    ("test", r["item_linear_probe"]["psu_test"]),
                                                    ("ours", r["item_linear_probe"]["own_photos_in_scope"])]),
        ("MobileNetV2\n(trained on TrashNet)", [("train", mobilenet_train_accuracy()),
                                               ("test", r["material_mobilenet"]["trashnet_test_from_reports_metrics"]),
                                               ("PSU", r["material_mobilenet"]["psu_test"]),
                                               ("ours", r["material_mobilenet"]["own_photos"])]),
        ("CLIP zero-shot\n(no training)", [("PSU", r["item_zero_shot"]["psu_test"]),
                                           ("ours", r["item_zero_shot"]["own_photos"])]),
    ]
    fig, ax = plt.subplots(figsize=(3.3, 1.65))
    x, ticks, labels = 0, [], []
    for g, bars in groups:
        start = x
        for name, v in bars:
            col = BLUE if name.startswith("train") else (BRICK if name.startswith("our") else LIGHT)
            ax.bar(x, v * 100, color=col, width=0.8)
            pct = v * 100
            ax.text(x, pct + 2, f"{pct:.1f}" if 99 <= pct < 100 else f"{pct:.0f}", ha="center", fontsize=6)
            ticks.append(x); labels.append(name); x += 1
        ax.text((start + x - 1) / 2, 118, g, ha="center", fontsize=6.5, linespacing=1.0)
        x += 0.7
    ax.set_xticks(ticks, labels, fontsize=6.5)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 132); ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Accuracy (%)")
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "train_test.png", dpi=300); plt.close(fig)


def condition_confusion():
    pairs = RES["recognition"]["condition_zero_shot"]["pairs"]
    labs = ["clean", "liquid", "food_residue", "grease", "mixed_materials"]
    M = np.zeros((5, 5), int)
    for k, v in pairs.items():
        t, p = k.split("->"); M[labs.index(t), labs.index(p)] += v
    fig, ax = plt.subplots(figsize=(2.15, 1.95))
    ax.imshow(M, cmap="Blues", vmin=0, vmax=max(5, M.max()))
    for i in range(5):
        for j in range(5):
            ax.text(j, i, M[i, j], ha="center", va="center", fontsize=7,
                    color="white" if M[i, j] >= 3 else ("black" if M[i, j] else "#bbb"))
    nice = ["clean", "liquid", "food", "grease", "mixed"]
    ax.set_xticks(range(5), nice, rotation=35, ha="right"); ax.set_yticks(range(5), nice)
    ax.set_xlabel("Predicted by CLIP"); ax.set_ylabel("Our label")
    for s in ax.spines.values(): s.set_visible(False)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "condition_confusion.png", dpi=300); plt.close(fig)


def ask_tradeoff():
    curve = RES["ask_tradeoff"]
    fig, ax = plt.subplots(figsize=(3.2, 1.6))
    for prog, name, col in [("urbana", "Urbana (n=16)", BLUE), ("uiuc", "UIUC (n=18)", ORANGE)]:
        q = [c[prog]["questions_per_photo"] for c in curve]
        a = [c[prog]["decision_accuracy"] * 100 for c in curve]
        ax.plot(q, a, "o-", color=col, label=name, ms=3, lw=1.2)
        for c, xx, yy in zip(curve, q, a):
            if abs(c["threshold"] - 0.8) < 1e-9:
                ax.plot(xx, yy, "o", ms=7, mfc="none", mec="black", mew=0.9)
    u = [c for c in curve if abs(c["threshold"] - 0.8) < 1e-9][0]["urbana"]
    ax.annotate("0.8 (ours)", (u["questions_per_photo"], u["decision_accuracy"] * 100), xytext=(12, -9),
                textcoords="offset points", fontsize=6.5)
    ax.text(0.0, 59, "never ask", fontsize=6, ha="left")
    ax.text(1.7, 97, "always ask", fontsize=6, ha="right", va="top")
    ax.set_xlabel("Questions per photo (average; at most 2)")
    ax.set_ylabel("Correct bin and steps (%)")
    ax.set_ylim(55, 104)
    ax.legend(loc="lower right", frameon=False)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "ask_tradeoff.png", dpi=300); plt.close(fig)


if __name__ == "__main__":
    train_test(); condition_confusion(); ask_tradeoff(); print("ok")
