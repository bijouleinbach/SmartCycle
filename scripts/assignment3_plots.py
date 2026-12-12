"""Extra plots for Assignment 3, Part II (decision boundary, error distributions, variability).

Run after `python -m src.experiment` (reuses its cached CLIP embeddings and results.json):
    python -m scripts.assignment3_plots
Writes reports/assignment3/*.png and numbers.json. File numbers match the figure
numbers in the Part II write-up.
`--light` redraws only the figures that don't need CLIP (4, 6 and the extras).
Figures 1-6 are the ones in the final Part II write-up; extra_* were in earlier drafts.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression

from src.clip_model import load_recognizer
from src.experiment import load_data

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "reports" / "assignment3"
RES = json.loads((ROOT / "reports" / "experiment" / "results.json").read_text())
CLASSES = ["glass_bottle_jar", "metal_can", "paperboard_box", "plastic_bottle"]
NAMES = {"glass_bottle_jar": "glass bottle", "metal_can": "metal can", "paperboard_box": "paperboard box",
         "plastic_bottle": "plastic bottle"}
COL = {"glass_bottle_jar": "#2a6f97", "metal_can": "#a8461f", "paperboard_box": "#8a6d1d", "plastic_bottle": "#5b8c5a"}


def decision_boundary(V, psu_train, psu_test, own, nums):
    pca = PCA(n_components=2, random_state=0).fit(V["psu_train"])
    Ztr, Zte, Zown = pca.transform(V["psu_train"]), pca.transform(V["psu_test"]), pca.transform(V["own"])
    clf = LogisticRegression(max_iter=3000).fit(Ztr, psu_train.item_type)
    nums["probe_2d"] = {"train": float(clf.score(Ztr, psu_train.item_type)),
                        "test": float(clf.score(Zte, psu_test.item_type)),
                        "explained_variance": [float(v) for v in pca.explained_variance_ratio_]}
    lo, hi = np.vstack([Ztr, Zown]).min(0) - 0.05, np.vstack([Ztr, Zown]).max(0) + 0.05
    gx, gy = np.meshgrid(np.linspace(lo[0], hi[0], 400), np.linspace(lo[1], hi[1], 400))
    region = clf.predict(np.c_[gx.ravel(), gy.ravel()]).reshape(gx.shape)
    idx = {c: i for i, c in enumerate(CLASSES)}
    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.contourf(gx, gy, np.vectorize(idx.get)(region), levels=np.arange(-0.5, 4.5), alpha=0.18,
                colors=[COL[c] for c in CLASSES])
    rng = np.random.default_rng(0)
    pick = rng.choice(len(Zte), 800, replace=False)
    for c in CLASSES:
        m = (psu_test.item_type.values[pick] == c)
        ax.scatter(Zte[pick][m, 0], Zte[pick][m, 1], s=8, color=COL[c], alpha=0.6, label=f"PSU test: {NAMES[c]}")
    ins = own.item_type.isin(CLASSES).values
    for c in CLASSES:
        m = ins & (own.item_type.values == c)
        if m.any():
            ax.scatter(Zown[m, 0], Zown[m, 1], s=160, marker="*", color=COL[c], edgecolor="black", linewidth=1,
                       label=f"Our photo: {NAMES[c]}")
    ax.set_xlabel(f"Principal component 1 (unitless, {pca.explained_variance_ratio_[0]:.0%} of variance)", fontsize=11)
    ax.set_ylabel(f"Principal component 2 (unitless, {pca.explained_variance_ratio_[1]:.0%} of variance)", fontsize=11)
    ax.set_title("Logistic regression decision regions on 2 principal components of CLIP features\n"
                 f"Accuracy: train {nums['probe_2d']['train']:.0%}, PSU test {nums['probe_2d']['test']:.0%}"
                 " (all 768 features: 99% / 99%)", fontsize=11)
    ax.legend(fontsize=8.5, loc="best", framealpha=0.9)
    fig.tight_layout()
    fig.savefig(OUT / "fig1_decision_boundary.png", dpi=170)
    plt.close(fig)


def similarity_features(rec, V, psu_test, nums):
    """The zero-shot 'features': cosine similarity of each photo to each class prompt vector."""
    names, T = rec.item_text
    names = list(names)
    S = V["psu_test"] @ T.T
    i_bottle, i_can = names.index("plastic_bottle"), names.index("metal_can")
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for c in CLASSES:
        m = psu_test.item_type.values == c
        ax.scatter(S[m, i_bottle], S[m, i_can], s=6, alpha=0.4, color=COL[c], label=f"true: {NAMES[c]}")
    lim = [min(S[:, i_bottle].min(), S[:, i_can].min()), max(S[:, i_bottle].max(), S[:, i_can].max())]
    ax.plot(lim, lim, "k--", lw=1, label="equal similarity (boundary between the two)")
    ax.set_xlabel('Cosine similarity to "plastic bottle" prompts (unitless, -1 to 1)')
    ax.set_ylabel('Cosine similarity to "metal can" prompts (unitless, -1 to 1)')
    ax.set_title("Zero-shot features: similarity to two class prompts, PSU test (n=2,300)", fontsize=10)
    ax.legend(fontsize=7, markerscale=2)
    fig.tight_layout()
    fig.savefig(OUT / "extra_zero_shot_similarity.png", dpi=170)
    plt.close(fig)


def confidence_hist(rec, V, psu_test, own, nums):
    names, P = rec.item_probs(V["psu_test"])
    pred = np.array(names)[P.argmax(1)]
    conf = P.max(1)
    ok = pred == psu_test.item_type.values
    nums["zero_shot_psu"] = {"accuracy": float(ok.mean()),
                             "mean_conf_correct": float(conf[ok].mean()), "mean_conf_wrong": float(conf[~ok].mean()),
                             "wrong_with_conf_ge_0.8": float((conf[~ok] >= 0.8).mean())}
    fig, ax = plt.subplots(figsize=(7, 4.5))
    bins = np.linspace(0, 1, 21)
    ax.hist(conf[ok], bins=bins, alpha=0.7, color="#2a6f97", label=f"correct (n={ok.sum()})")
    ax.hist(conf[~ok], bins=bins, alpha=0.8, color="#a8461f", label=f"wrong (n={(~ok).sum()})")
    ax.axvline(0.8, color="black", ls="--", lw=1, label="ask threshold 0.8")
    ax.set_yscale("log")
    ax.set_xlabel("CLIP top-class probability (0 to 1)")
    ax.set_ylabel("Number of photos (log scale)")
    ax.set_title("Zero-shot item type confidence, PSU test", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "extra_confidence_hist.png", dpi=170)
    plt.close(fig)
    # per PSU sub-class (soda vs crushed can etc.)
    sub = psu_test.filename.str.extract(r"test_\d+_(.+)\.jpg")[0].values
    by = {s: float(ok[sub == s].mean()) for s in sorted(set(sub))}
    n = {s: int((sub == s).sum()) for s in by}
    nums["zero_shot_psu_by_subclass"] = {s: {"accuracy": by[s], "n": n[s]} for s in by}
    confusions = {}
    for s in by:
        m = (sub == s) & ~ok
        vals, cnt = np.unique(pred[m], return_counts=True)
        confusions[s] = {str(v): int(c) for v, c in zip(vals, cnt)}
    nums["zero_shot_psu_wrong_as"] = confusions
    fig, ax = plt.subplots(figsize=(7, 4))
    labels = [s.replace("_", " ") for s in by]
    ax.bar(labels, [by[s] * 100 for s in by], color="#2a6f97")
    for i, s in enumerate(by):
        ax.text(i, by[s] * 100 + 1.5, f"{by[s]:.0%}\nn={n[s]}", ha="center", fontsize=8)
    ax.set_ylim(0, 115)
    ax.set_ylabel("Item-type accuracy (%)")
    ax.set_xlabel("PSU object sub-class")
    ax.set_title("Zero-shot accuracy by object type and shape, PSU test", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "fig5_accuracy_by_subclass.png", dpi=170)
    plt.close(fig)


def condition_confusion():
    pairs = RES["recognition"]["condition_zero_shot"]["pairs"]
    labs = ["clean", "liquid", "food_residue", "grease", "mixed_materials"]
    M = np.zeros((len(labs), len(labs)), int)
    for k, v in pairs.items():
        t, p = k.split("->")
        M[labs.index(t), labs.index(p)] += v
    fig, ax = plt.subplots(figsize=(5.8, 4.8))
    ax.imshow(M, cmap="Blues")
    for i in range(len(labs)):
        for j in range(len(labs)):
            ax.text(j, i, M[i, j], ha="center", va="center", color="white" if M[i, j] > 2 else "black")
    nice = [l.replace("_", " ") for l in labs]
    ax.set_xticks(range(len(labs)), nice, rotation=30, ha="right")
    ax.set_yticks(range(len(labs)), nice)
    ax.set_xlabel("Predicted condition")
    ax.set_ylabel("True condition (our label)")
    ax.set_title(f"Condition confusion, our photos (n={M.sum()}, counts)", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "fig3_condition_confusion.png", dpi=170)
    plt.close(fig)


def train_test():
    r = RES["recognition"]
    hist = torch.load(ROOT / "checkpoints" / "smartcycle.pt", map_location="cpu", weights_only=False)["history"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ep = [h["epoch"] for h in hist]
    a = axes[0]
    a.plot(ep, [h["train_loss"] for h in hist], "o-", color="#a8461f", label="train loss")
    a.set_xlabel("Epoch")
    a.set_ylabel("Cross-entropy loss (nats)")
    b = a.twinx()
    b.plot(ep, [h["val_acc"]["material"] * 100 for h in hist], "s-", color="#2a6f97", label="validation accuracy")
    b.set_ylabel("Validation accuracy (%)")
    a.set_title("MobileNetV2 on TrashNet: training curve", fontsize=10)
    a.legend(loc="upper center", fontsize=8)
    b.legend(loc="center right", fontsize=8)
    groups = {
        "CLIP + logistic reg.\n(item type)": [("train (PSU)", r["item_linear_probe"]["psu_train"]),
                                              ("test (PSU)", r["item_linear_probe"]["psu_test"]),
                                              ("our photos", r["item_linear_probe"]["own_photos_in_scope"])],
        "MobileNetV2\n(material)": [("train (TrashNet)", mobilenet_train_accuracy()),
                                    ("test (TrashNet)", r["material_mobilenet"]["trashnet_test_from_reports_metrics"]),
                                    ("PSU", r["material_mobilenet"]["psu_test"]),
                                    ("our photos", r["material_mobilenet"]["own_photos"])],
        "CLIP zero-shot\n(item type)": [("PSU", r["item_zero_shot"]["psu_test"]),
                                        ("our photos", r["item_zero_shot"]["own_photos"])],
    }
    a = axes[1]
    x = 0
    ticks, tl = [], []
    for g, bars in groups.items():
        for name, v in bars:
            a.bar(x, v * 100, color="#2a6f97" if "train" in name or "valid" in name else
                  ("#a8461f" if "our" in name else "#8fb3c9"))
            a.text(x, v * 100 + 1, f"{v:.1%}" if 0.99 < v < 1 else f"{v:.0%}", ha="center", fontsize=8)
            ticks.append(x)
            tl.append(name)
            x += 1
        a.text(x - len(bars) / 2 - 0.5, 112, g, ha="center", fontsize=8)
        x += 0.8
    a.set_xticks(ticks, tl, rotation=40, ha="right", fontsize=8)
    a.set_ylim(0, 125)
    a.set_ylabel("Accuracy (%)")
    a.set_title("Train vs. test vs. real phone photos", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "extra_train_test.png", dpi=170)
    plt.close(fig)


def mobilenet_train_accuracy():
    """Accuracy of the saved MobileNetV2 on its own TrashNet training split (same split as training)."""
    from torch.utils.data import DataLoader
    from src import model as M
    from src.data import SmartCycleDataset, eval_transform, load_index, split
    df = load_index()
    parts = split(df[df.source == "trashnet"].reset_index(drop=True), seed=0)
    dev = M.pick_device()
    m = M.MultiHeadClassifier(pretrained=False).to(dev)
    m.load_state_dict(torch.load(M.CHECKPOINT, map_location=dev, weights_only=False)["state_dict"])
    acc = M.accuracy(m, DataLoader(SmartCycleDataset(parts["train"], eval_transform()), batch_size=64), dev)["material"]
    print(f"MobileNetV2 TrashNet train accuracy: {acc:.3f} (n={len(parts['train'])})")
    return acc


def by_phone():
    rows = RES["per_photo"]
    bp = RES["by_phone"]
    phones = sorted(bp)
    nice = {"iphone13": "iPhone 13", "iphone15pro": "iPhone 15 Pro", "iphone16promax": "iPhone 16 Pro Max",
            "iphone18promax": "iPhone 18 Pro Max"}
    fig, ax = plt.subplots(figsize=(7, 3.6))
    x = np.arange(len(phones))
    series = [("Item type", "item_accuracy", "#2a6f97", None),
              ("Recommendation, Urbana", "decision_urbana", "#8fb3c9", "urbana"),
              ("Recommendation, UIUC", "decision_uiuc", "#e07a5f", "uiuc")]
    for j, (lab, key, col, prog) in enumerate(series):
        for i, ph in enumerate(phones):
            v = bp[ph][key]
            xx = x[i] + (j - 1) * 0.27
            if v is None:
                ax.text(xx, 2, "N/A", ha="center", fontsize=8, color="#555")
                continue
            ax.bar(xx, v * 100, 0.27, color=col, label=lab if i == 0 or bp[phones[0]][key] is None and i == 1 else None)
            n = bp[ph]["n"] if prog is None else sum(r["source"] == ph for r in rows[prog])
            ax.text(xx, v * 100 + 1.5, f"{v:.0%}\nn={n}", ha="center", fontsize=6.5)
    ax.set_xticks(x, [nice.get(p, p) for p in phones], fontsize=8)
    ax.set_xlabel("Phone model")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 112)
    ax.legend(fontsize=7, loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.2))
    fig.tight_layout()
    fig.savefig(OUT / "fig4_by_phone.png", dpi=170)
    plt.close(fig)


def decisions_simple():
    systems = [("material_only", "Material only\n(MobileNetV2)"), ("smartcycle", "SmartCycle,\nno questions"),
               ("smartcycle_ask", "SmartCycle,\nasks when unsure")]
    fig, ax = plt.subplots(figsize=(6, 3.6))
    axes = [ax]
    for ax, ds, title in zip(axes, ["own_photos"], ["Our phone photos"]):
        x = np.arange(len(systems))
        for j, (prog, name, col) in enumerate([("urbana", "Urbana", "#2a6f97"), ("uiuc", "UIUC campus", "#e07a5f")]):
            d = RES["decisions"][ds][prog]
            vals = [d[s]["decision_accuracy"] * 100 for s, _ in systems]
            bars = ax.bar(x + (j - 0.5) * 0.38, vals, 0.38, color=col, label=name)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.0f}", ha="center", fontsize=7.5)
        n = RES["decisions"][ds]["urbana"]["smartcycle"]["n"]
        n2 = RES["decisions"][ds]["uiuc"]["smartcycle"]["n"]
        ax.set_title(f"{title} (n={n} Urbana, {n2} UIUC)" if n != n2 else f"{title} (n={n:,})", fontsize=9)
        ax.set_xticks(x, [l for _, l in systems], fontsize=8)
        ax.set_ylim(0, 115)
    axes[0].set_ylabel("Correct recommendation (%)")
    axes[0].legend(fontsize=7.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "fig6_decision_accuracy.png", dpi=170)
    plt.close(fig)


def tradeoff():
    curve = RES["ask_tradeoff"]
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    for prog, name, col in [("urbana", "Urbana", "#2a6f97"), ("uiuc", "UIUC campus", "#e07a5f")]:
        q = [c[prog]["questions_per_photo"] for c in curve]
        a = [c[prog]["decision_accuracy"] * 100 for c in curve]
        ax.plot(q, a, "o-", color=col, label=name)
        for c, xx, yy in zip(curve, q, a):
            if c["threshold"] in (0.0, 0.8, 1.01):
                if prog == "uiuc" and c["threshold"] == 0.0:
                    continue          # same point as Urbana's label row; avoid overlap
                lab = "never ask" if c["threshold"] == 0 else ("always ask" if c["threshold"] > 1 else "threshold 0.8 (ours)")
                off = (4, 6) if prog == "uiuc" else (4, -11)
                ax.annotate(lab, (xx, yy), textcoords="offset points", xytext=off, fontsize=7)
    ax.set_xlabel("Questions asked per photo (average; at most 2 per photo)")
    ax.set_ylabel("Correct recommendation (%)")
    ax.set_ylim(55, 105)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "extra_ask_tradeoff.png", dpi=170)
    plt.close(fig)


def psu_confusion(rec, V, psu_test, nums):
    from sklearn.metrics import confusion_matrix
    from src.items import ITEM_TYPES
    names, P = rec.item_probs(V["psu_test"])
    pred = np.array(names)[P.argmax(1)]
    true = psu_test.item_type.values
    shown = [l for l in ITEM_TYPES if l in set(true) | set(pred)]
    cm = confusion_matrix(true, pred, labels=shown)
    nums["psu_confusion"] = {"errors": int(cm.sum() - np.trace(cm)), "n": int(cm.sum()),
                             "omitted_classes": [l for l in ITEM_TYPES if l not in shown]}
    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    ax.imshow(cm, cmap="Blues")
    for i in range(len(shown)):
        for j in range(len(shown)):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=9,
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
    short = [l.replace("_", " ") for l in shown]
    ax.set_xticks(range(len(shown)), short, rotation=45, ha="right", fontsize=9)
    ax.set_yticks(range(len(shown)), short, fontsize=9)
    ax.set_xlabel("Predicted item type", fontsize=10)
    ax.set_ylabel("True item type", fontsize=10)
    ax.set_title(f"Zero-shot CLIP item type, PSU test (n={cm.sum():,}, photo counts)", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "fig2_confusion_items_psu.png", dpi=170)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rec = load_recognizer()
    own, psu_train, psu_test, _ = load_data()
    V = {name: rec.embed_paths(list(d.path)) for name, d in
         [("own", own), ("psu_train", psu_train), ("psu_test", psu_test)]}
    nums = {}
    decision_boundary(V, psu_train, psu_test, own, nums)
    similarity_features(rec, V, psu_test, nums)
    confidence_hist(rec, V, psu_test, own, nums)
    condition_confusion()
    psu_confusion(rec, V, psu_test, nums)
    train_test()
    by_phone()
    decisions_simple()
    tradeoff()
    (OUT / "numbers.json").write_text(json.dumps(nums, indent=2))
    print(json.dumps(nums, indent=2))


if __name__ == "__main__":
    import sys
    if "--light" in sys.argv:   # only the figures that don't need CLIP
        OUT.mkdir(parents=True, exist_ok=True)
        train_test(); by_phone(); decisions_simple(); tradeoff()
    else:
        main()
