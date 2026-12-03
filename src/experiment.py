"""SmartCycle evaluation: every number and figure in the final report/presentation.

Run:  python -m src.experiment        (first run ~2 min: embeds ~14k images; later runs use cache/)

Data
- PSU recycling dataset (public): 9,200 train / 2,300 test, 5 classes mapped to item types.
- TrashNet (public): 2,390 photos, material labels only (used for the MobileNet baseline).
- Our phone photos: 27 photos of 17 items from 4 phones (data/iphone*). Used for
  TESTING ONLY. Nothing is trained or tuned on them.

Systems compared (per recycling program)
- material_only:        MobileNet (trained on TrashNet) -> material -> generic advice
- material_only_oracle: the TRUE material -> generic advice (best case for material-only)
- item_only:            CLIP item type -> program rules, assuming clean and no lid/straw
- smartcycle:           CLIP item type + condition + component -> program rules
- smartcycle_ask:       smartcycle, but asks the user whenever CLIP is unsure (< threshold)
- wrong_program:        TRUE labels, but the OTHER program's rules (what a one-size-fits-all
                        system that got recognition perfectly right would still get wrong)

Ground truth = the selected program's official rule applied to our labels (src/programs.py).

Writes reports/experiment/: results.json, results.md and figures (PNG).
"""

import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix

from src import programs as P
from src.clip_model import MODEL_NAME, PRETRAINED, ClipRecognizer, conditions_for, load_recognizer
from src.data import load_index, open_image
from src.items import HAS_COMPONENTS, ITEM_MATERIAL, ITEM_TYPES

_DEFAULT_MODEL = MODEL_NAME == "ViT-L-14"
OUT = Path(__file__).resolve().parent.parent / "reports" / ("experiment" if _DEFAULT_MODEL else f"experiment_{MODEL_NAME}")
ASK_THRESHOLD = 0.8          # ask the user when CLIP's top probability is below this
THRESHOLDS = [0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.01]
RECYCLE_BINS = P.RECYCLE_BINS
FIX_STEPS = {P.EMPTY, P.RINSE, P.REMOVE_STRAW, P.REMOVE_FILM}
SYSTEMS = ["material_only", "material_only_oracle", "item_only", "smartcycle", "smartcycle_ask", "wrong_program"]
SYSTEM_LABELS = {
    "material_only": "Material-only\n(MobileNet)",
    "material_only_oracle": "Material-only\n(perfect\nmaterial)",
    "item_only": "Item type\n+ local rules",
    "smartcycle": "SmartCycle\n(item +\ncondition)",
    "smartcycle_ask": "SmartCycle\n+ asks when\nunsure",
    "wrong_program": "Perfect\nrecognition,\nother city's\nrules",
}
COLORS = {"urbana": "#2a6f97", "uiuc": "#e07a5f"}


# ---------------------------------------------------------------- helpers
def acc(pred, true):
    pred, true = np.asarray(pred), np.asarray(true)
    return float((pred == true).mean()) if len(true) else None


def outcome(d: P.Decision) -> str:
    """Coarse outcome used for 'do the programs disagree?' and error types."""
    if d.bin in RECYCLE_BINS:
        return "recycle_after_prep" if d.steps and set(d.steps) & FIX_STEPS else "recycle"
    return d.bin


def error_type(pred: P.Decision, gt: P.Decision):
    """None if correct, otherwise what kind of mistake it is."""
    if pred.key() == gt.key():
        return None
    if pred.bin in RECYCLE_BINS:
        if gt.bin not in RECYCLE_BINS:
            return "contamination"          # sends a non-accepted item to recycling
        elif (set(gt.steps) - set(pred.steps)) & FIX_STEPS:
            return "contamination"          # accepted item, but still full/dirty
    if pred.bin in (P.TRASH, P.COMPOST) and gt.bin in RECYCLE_BINS:
        return "lost_recyclable"
    if pred.key()[0] == gt.key()[0] and set(pred.steps) > set(gt.steps):
        return "unnecessary_prep"
    return "other"


def other_program(key):
    return P.UIUC if key == "urbana" else P.URBANA


# ---------------------------------------------------------------- data
def load_data():
    df = load_index()
    own = df[df.source.str.startswith("iphone")].reset_index(drop=True)
    psu = df[df.source == "psu"]
    psu_train = psu[psu.filename.str.startswith("train/")].reset_index(drop=True)
    psu_test = psu[psu.filename.str.startswith("test/")].reset_index(drop=True)
    trashnet = df[df.source == "trashnet"].reset_index(drop=True)
    return own, psu_train, psu_test, trashnet


def mobilenet_materials(df):
    from src.model import load_predictor

    pred = load_predictor()
    if pred is None:
        return None, None
    mats, secs = [], []
    for p in df.path:
        img = open_image(p)
        t = time.perf_counter()
        mats.append(pred.predict(img)["material"]["label"])
        secs.append(time.perf_counter() - t)
    return mats, float(np.mean(secs))


# ---------------------------------------------------------------- systems
def run_systems(rec: ClipRecognizer, vecs, df, program: P.Program, mobilenet_mats, threshold=ASK_THRESHOLD,
                assume_clean=False):
    """Return per-photo rows: ground truth + every system's decision."""
    rows = []
    for i, r in df.iterrows():
        cond_label = r.condition if not assume_clean else (r.condition or "clean")
        comp_label = r.component or ("none" if assume_clean else "")
        gt = P.ground_truth(program, r.item_type, cond_label, comp_label or "none")
        if gt is None:
            continue
        pred = rec.predict_vec(vecs[i])
        item_conf = max(pred["item_probs"].values())
        cond_conf = pred["condition_probs"][pred["condition"]]

        # smartcycle_ask: ask about the item if unsure; then ask about the condition
        # if unsure AND the condition changes the decision for that item.
        questions = 0
        item = pred["item_type"]
        if item_conf < threshold:
            questions += 1
            item = r.item_type
        p2 = rec.predict_vec(vecs[i], item=item)
        cond, comp = p2["condition"], p2["component"]
        cond_conf = p2["condition_probs"][cond]
        outcomes = {program.decide(item, c, comp).key() for c in conditions_for(item)}
        if len(outcomes) > 1 and cond_conf < threshold:
            questions += 1
            cond = cond_label or "clean"
            if cond not in conditions_for(item):
                cond = "clean"
        if item in HAS_COMPONENTS and comp != (comp_label or "none"):
            # a wrong lid/straw guess only matters if it changes the decision
            if program.decide(item, cond, comp).key() != program.decide(item, cond, comp_label or "none").key() \
                    and p2["component_probs"][comp] < threshold:
                questions += 1
                comp = comp_label or "none"

        true_material = ITEM_MATERIAL[r.item_type]
        decisions = {
            "material_only": P.material_only_decision(mobilenet_mats[i]) if mobilenet_mats else None,
            "material_only_oracle": P.material_only_decision(true_material),
            "item_only": program.decide(pred["item_type"], "clean", "none"),
            "smartcycle": program.decide(pred["item_type"], pred["condition"], pred["component"]),
            "smartcycle_ask": program.decide(item, cond, comp),
            "wrong_program": P.ground_truth(other_program(program.key), r.item_type, cond_label, comp_label or "none")
                             or other_program(program.key).decide(r.item_type, "clean", comp_label or "none"),
        }
        rows.append({
            "filename": r.filename, "source": r.source, "item_type": r.item_type,
            "pred_item": pred["item_type"], "item_conf": item_conf,
            "pred_condition": pred["condition"], "cond_conf": cond_conf,
            "questions": questions, "gt": gt, "decisions": decisions,
        })
    return rows


def summarize(rows):
    out = {}
    for s in SYSTEMS:
        ds = [(r["decisions"][s], r["gt"]) for r in rows if r["decisions"][s] is not None]
        if not ds:
            out[s] = None
            continue
        errs = Counter(error_type(p, g) for p, g in ds)
        out[s] = {
            "n": len(ds),
            "decision_accuracy": sum(p.key() == g.key() for p, g in ds) / len(ds),
            "outcome_accuracy": sum(p.key()[0] == g.key()[0] for p, g in ds) / len(ds),
            "contamination_rate": errs["contamination"] / len(ds),
            "lost_recyclable_rate": errs["lost_recyclable"] / len(ds),
            "unnecessary_prep_rate": errs["unnecessary_prep"] / len(ds),
        }
    out["smartcycle_ask"]["questions_per_photo"] = float(np.mean([r["questions"] for r in rows])) if rows else 0
    return out


# ---------------------------------------------------------------- figures
def fig_decisions(res, path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, ds in zip(axes, ["own_photos", "psu_test"]):
        x = np.arange(len(SYSTEMS))
        for j, prog in enumerate(P.PROGRAMS):
            vals = [(res["decisions"][ds][prog][s] or {}).get("decision_accuracy", np.nan) for s in SYSTEMS]
            bars = ax.bar(x + (j - 0.5) * 0.38, np.array(vals) * 100, 0.38, label=P.PROGRAMS[prog].name, color=COLORS[prog])
            for b, v in zip(bars, vals):
                if v == v:
                    ax.text(b.get_x() + b.get_width() / 2, v * 100 + 1, f"{v*100:.0f}", ha="center", fontsize=8)
        ax.set_xticks(x, [SYSTEM_LABELS[s] for s in SYSTEMS], fontsize=8)
        n = res["decisions"][ds]["urbana"]["smartcycle"]["n"]
        title = "Our phone photos" if ds == "own_photos" else "PSU test set (assumed clean)"
        ax.set_title(f"{title} (n={n})")
        ax.set_ylim(0, 110)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("Correct recommendation (%)\n(right outcome AND right cleaning steps)")
    axes[0].legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_confusion(true, pred, labels, title, path):
    labels = [l for l in labels if l in set(true) | set(pred)]
    cm = confusion_matrix(true, pred, labels=labels)
    fig, ax = plt.subplots(figsize=(1 + 0.6 * len(labels), 0.8 + 0.55 * len(labels)))
    ax.imshow(cm, cmap="Blues")
    for i in range(len(labels)):
        for j in range(len(labels)):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
    short = [l.replace("_", " ") for l in labels]
    ax.set_xticks(range(len(labels)), short, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(labels)), short, fontsize=8)
    ax.set_xlabel("Predicted item type")
    ax.set_ylabel("True item type")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_program_matrix(path):
    """Same item, two programs: what each one says (clean item, and soiled item)."""
    short = {P.RECYCLING: "Recycle", P.BOTTLES_CANS: "Bottles &\ncans bin", P.CARDBOARD_DUMPSTER: "Cardboard\ndumpster",
             P.TRASH: "Trash", P.CHECK: "Not covered\n(ask provider)"}
    color = {P.RECYCLING: "#8ecae6", P.BOTTLES_CANS: "#8ecae6", P.CARDBOARD_DUMPSTER: "#8ecae6",
             P.TRASH: "#f4a261", P.CHECK: "#e9ecef"}
    cols = [("urbana", "clean"), ("uiuc", "clean"), ("urbana", "soiled"), ("uiuc", "soiled")]
    fig, ax = plt.subplots(figsize=(9, 6.2))
    for i, item in enumerate(ITEM_TYPES):
        for j, (prog, state) in enumerate(cols):
            cond = "clean" if state == "clean" else ("grease" if item in ("pizza_box", "cardboard_box", "paperboard_box") else "food_residue")
            d = P.PROGRAMS[prog].decide(item, cond, "none")
            txt = short[d.bin] + (f"\n(after: {', '.join(s for s in d.steps)})" if d.steps else "")
            ax.add_patch(plt.Rectangle((j, i), 1, 1, color=color[d.bin], ec="white"))
            ax.text(j + 0.5, i + 0.5, txt, ha="center", va="center", fontsize=6.5)
        if any(P.URBANA.decide(item, c).key() != P.UIUC.decide(item, c).key()
               for c in ("clean", "grease" if item in ("pizza_box", "cardboard_box", "paperboard_box") else "food_residue")):
            ax.text(4.08, i + 0.5, "programs\ndisagree", ha="left", va="center", fontsize=7, color="#c1121f", weight="bold")
    ax.set_xlim(0, 4.6)
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_visible(False)
    ax.set_ylim(len(ITEM_TYPES), 0)
    ax.set_xticks([0.5, 1.5, 2.5, 3.5], ["Urbana\nclean", "UIUC campus\nclean", "Urbana\nfood/grease", "UIUC campus\nfood/grease"], fontsize=8)
    ax.set_yticks([i + 0.5 for i in range(len(ITEM_TYPES))], [t.replace("_", " ") for t in ITEM_TYPES], fontsize=8)
    ax.tick_params(length=0)
    ax.set_title("Same item, different correct answer (official rules, read 2026-12-03)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_tradeoff(curve, path):
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for prog in P.PROGRAMS:
        q = [c[prog]["questions_per_photo"] for c in curve]
        a = [c[prog]["decision_accuracy"] * 100 for c in curve]
        ax.plot(q, a, "o-", color=COLORS[prog], label=P.PROGRAMS[prog].name)
        for c, x, y in zip(curve, q, a):
            if c["threshold"] in (0.0, 0.8, 1.01):
                ax.annotate("never ask" if c["threshold"] == 0 else ("always ask" if c["threshold"] > 1 else "τ=0.8"),
                            (x, y), textcoords="offset points", xytext=(4, -10), fontsize=7)
    ax.set_xlabel("Questions asked per photo (avg)")
    ax.set_ylabel("Correct recommendation (%)")
    ax.set_title("Accuracy vs. user effort (our phone photos)", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_recognition(rec_res, path):
    rows = [
        ("Item type: CLIP zero-shot", rec_res["item_zero_shot"]["psu_test"], rec_res["item_zero_shot"]["own_photos"]),
        ("Item type: CLIP + logistic reg.\n(trained on PSU)", rec_res["item_linear_probe"]["psu_test"],
         rec_res["item_linear_probe"]["own_photos_in_scope"]),
        ("Material: MobileNet\n(trained on TrashNet)", rec_res["material_mobilenet"]["psu_test"],
         rec_res["material_mobilenet"]["own_photos"]),
        ("Material: CLIP zero-shot", rec_res["material_zero_shot"]["psu_test"], rec_res["material_zero_shot"]["own_photos"]),
    ]
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(rows))
    for j, (lab, col, k) in enumerate([("PSU test (public)", "#adb5bd", 1), ("Our phone photos", "#2a6f97", 2)]):
        vals = [r[k] if r[k] is not None else np.nan for r in rows]
        bars = ax.bar(x + (j - 0.5) * 0.38, np.array(vals) * 100, 0.38, label=lab, color=col)
        for b, v in zip(bars, vals):
            if v == v:
                ax.text(b.get_x() + b.get_width() / 2, v * 100 + 1, f"{v*100:.0f}", ha="center", fontsize=8)
    ax.set_xticks(x, [r[0] for r in rows], fontsize=8)
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 110)
    ax.set_title("Recognition accuracy: public test set vs. our phone photos", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_by_phone(by_phone, path):
    phones = sorted(by_phone)
    fig, ax = plt.subplots(figsize=(7, 3.8))
    x = np.arange(len(phones))
    series = [("Item type (CLIP)", "item_accuracy", "#2a6f97"),
              ("Recommendation, Urbana", "decision_urbana", "#8ecae6"),
              ("Recommendation, UIUC", "decision_uiuc", "#e07a5f")]
    for j, (lab, key, col) in enumerate(series):
        vals = [by_phone[p][key] if by_phone[p][key] is not None else np.nan for p in phones]
        ax.bar(x + (j - 1) * 0.27, np.array(vals) * 100, 0.27, label=lab, color=col)
    ax.set_xticks(x, [f"{p}\n(n={by_phone[p]['n']})" for p in phones], fontsize=8)
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 110)
    ax.set_title("Performance by phone (SmartCycle + asks when unsure)", fontsize=10)
    ax.legend(fontsize=7, loc="lower right")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- main
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rec = load_recognizer()
    own, psu_train, psu_test, trashnet = load_data()
    print(f"photos: own={len(own)} psu_train={len(psu_train)} psu_test={len(psu_test)} trashnet={len(trashnet)}")
    V = {name: rec.embed_paths(list(d.path)) for name, d in
         [("own", own), ("psu_train", psu_train), ("psu_test", psu_test), ("trashnet", trashnet)]}
    res = {"data": {"own_photos": len(own), "own_items": own.filename.nunique(), "psu_train": len(psu_train),
                    "psu_test": len(psu_test), "trashnet": len(trashnet),
                    "own_by_phone": own.source.value_counts().to_dict()},
           "settings": {"clip": f"OpenCLIP {MODEL_NAME} {PRETRAINED}", "ask_threshold": ASK_THRESHOLD}}

    # ---- E1: recognition
    names, P_own = rec.item_probs(V["own"])
    names, P_psu = rec.item_probs(V["psu_test"])
    names, P_tn = rec.item_probs(V["trashnet"])
    zs_own, zs_psu, zs_tn = (np.array(names)[p.argmax(1)] for p in (P_own, P_psu, P_tn))
    probe = LogisticRegression(max_iter=3000, C=1.0)
    probe.fit(V["psu_train"], psu_train.item_type)
    in_scope = own.item_type.isin(probe.classes_).values
    mob_psu, mob_secs = mobilenet_materials(psu_test)
    mob_own, _ = mobilenet_materials(own)
    mat = lambda items: [ITEM_MATERIAL[i] for i in items]
    rec_res = {
        "item_zero_shot": {"own_photos": acc(zs_own, own.item_type), "psu_test": acc(zs_psu, psu_test.item_type)},
        "item_linear_probe": {
            "classes": list(probe.classes_),
            "psu_train": acc(probe.predict(V["psu_train"]), psu_train.item_type),
            "psu_test": acc(probe.predict(V["psu_test"]), psu_test.item_type),
            "own_photos_in_scope": acc(probe.predict(V["own"][in_scope]), own.item_type[in_scope]),
            "own_in_scope_n": int(in_scope.sum()),
        },
        "material_mobilenet": {
            "psu_test": acc(mob_psu, psu_test.material) if mob_psu else None,
            "own_photos": acc(mob_own, own.material) if mob_own else None,
            "trashnet_test_from_reports_metrics": json.load(open(OUT.parent / "metrics.json"))["axes"]["material"]["accuracy"]
            if (OUT.parent / "metrics.json").exists() else None,
        },
        "material_zero_shot": {"own_photos": acc(mat(zs_own), own.material), "psu_test": acc(mat(zs_psu), psu_test.material),
                               "trashnet_all": acc(mat(zs_tn), trashnet.material)},
    }
    # condition & component (only photos where they were labeled)
    preds_own = [rec.predict_vec(V["own"][i], item=t) for i, t in enumerate(own.item_type)]  # given true item
    c_mask = (own.condition != "").values
    k_mask = (own.component != "").values & own.item_type.isin(HAS_COMPONENTS).values
    rec_res["condition_zero_shot"] = {
        "n": int(c_mask.sum()),
        "accuracy": acc([p["condition"] for p, m in zip(preds_own, c_mask) if m], own.condition[c_mask]),
        "pairs": Counter(f"{t}->{p['condition']}" for t, p, m in zip(own.condition, preds_own, c_mask) if m),
    }
    rec_res["component_zero_shot"] = {
        "n": int(k_mask.sum()),
        "accuracy": acc([p["component"] for p, m in zip(preds_own, k_mask) if m], own.component[k_mask]),
        "pairs": Counter(f"{t}->{p['component']}" for t, p, m in zip(own.component, preds_own, k_mask) if m),
    }
    res["recognition"] = rec_res
    fig_confusion(own.item_type, zs_own, ITEM_TYPES, f"CLIP zero-shot item type, our photos (acc {rec_res['item_zero_shot']['own_photos']:.0%})", OUT / "confusion_items_own.png")
    fig_confusion(psu_test.item_type, zs_psu, ITEM_TYPES, f"CLIP zero-shot item type, PSU test (acc {rec_res['item_zero_shot']['psu_test']:.0%})", OUT / "confusion_items_psu.png")
    fig_recognition(rec_res, OUT / "recognition_accuracy.png")

    # ---- E2: decisions per program
    res["decisions"] = {"own_photos": {}, "psu_test": {}}
    per_photo = {}
    for prog in P.PROGRAMS.values():
        rows = run_systems(rec, V["own"], own, prog, mob_own)
        res["decisions"]["own_photos"][prog.key] = summarize(rows)
        per_photo[prog.key] = rows
        rows_psu = run_systems(rec, V["psu_test"], psu_test, prog, mob_psu, assume_clean=True)
        res["decisions"]["psu_test"][prog.key] = summarize(rows_psu)
    fig_decisions(res, OUT / "decision_accuracy.png")

    # ---- E3: accuracy vs number of questions (threshold sweep), own photos
    curve = []
    for t in THRESHOLDS:
        point = {"threshold": t}
        for prog in P.PROGRAMS.values():
            s = summarize(run_systems(rec, V["own"], own, prog, mob_own, threshold=t))["smartcycle_ask"]
            point[prog.key] = {"decision_accuracy": s["decision_accuracy"], "questions_per_photo": s["questions_per_photo"]}
        curve.append(point)
    res["ask_tradeoff"] = curve
    fig_tradeoff(curve, OUT / "ask_tradeoff.png")

    # ---- E4: do the programs disagree? (on our photos, with true labels)
    dis = []
    for r in own.itertuples():
        a = P.ground_truth(P.URBANA, r.item_type, r.condition, r.component or "none")
        b = P.ground_truth(P.UIUC, r.item_type, r.condition, r.component or "none")
        if a and b:
            dis.append((r.item_type, outcome(a), outcome(b)))
    res["program_disagreement"] = {
        "n_photos_with_both_known": len(dis),
        "share_different_outcome": sum(x[1] != x[2] for x in dis) / len(dis) if dis else None,
        "item_types_where_clean_outcome_differs": [t for t in ITEM_TYPES
                                                   if outcome(P.URBANA.decide(t)) != outcome(P.UIUC.decide(t))],
    }
    fig_program_matrix(OUT / "program_rules.png")

    # ---- E5: by phone
    by_phone = {}
    for phone in sorted(own.source.unique()):
        m = (own.source == phone).values
        d = {"n": int(m.sum()), "item_accuracy": acc(zs_own[m], own.item_type[m])}
        for prog in P.PROGRAMS:
            rows = [r for r in per_photo[prog] if r["source"] == phone]
            d[f"decision_{prog}"] = (sum(r["decisions"]["smartcycle_ask"].key() == r["gt"].key() for r in rows) / len(rows)) if rows else None
        by_phone[phone] = d
    res["by_phone"] = by_phone
    fig_by_phone(by_phone, OUT / "accuracy_by_phone.png")

    # ---- E6: response time (one photo end to end: load image -> CLIP -> rules)
    times = []
    for p in list(own.path)[:20]:
        img = open_image(p)
        t = time.perf_counter()
        out = rec.predict(img)
        P.URBANA.decide(out["item_type"], out["condition"], out["component"])
        times.append(time.perf_counter() - t)
    res["latency_seconds"] = {"smartcycle_mean": float(np.mean(times[1:])), "smartcycle_max": float(np.max(times[1:])),
                              "mobilenet_mean": mob_secs, "device": rec.device}

    # ---- E7: re-scan case study (sport bottle: with water, then emptied)
    case = []
    for fn, stage in [("IMG_0581.jpg", "before"), ("IMG_0578.jpg", "after")]:
        i = int(np.where(own.filename == fn)[0][0])
        p = rec.predict_vec(V["own"][i])
        for prog in P.PROGRAMS.values():
            d = prog.decide(p["item_type"], p["condition"], p["component"])
            conf = p["condition_probs"][p["condition"]]
            asks = conf < ASK_THRESHOLD
            truth = "liquid" if stage == "before" else "clean"
            final = prog.decide(p["item_type"], truth if asks else p["condition"], p["component"])
            case.append({"photo": fn, "stage": stage, "program": prog.key, "pred_item": p["item_type"],
                         "pred_condition": p["condition"], "condition_probs": p["condition_probs"],
                         "decision_without_asking": d.text(), "asks_user": asks,
                         "decision": final.text(), "ready": final.ready})
    res["rescan_case_study"] = case

    # ---- per-photo table for the appendix / debugging
    res["per_photo"] = {k: [{"filename": r["filename"], "source": r["source"], "item": r["item_type"],
                             "pred_item": r["pred_item"], "item_conf": round(r["item_conf"], 3),
                             "pred_condition": r["pred_condition"], "cond_conf": round(r["cond_conf"], 3),
                             "questions": r["questions"], "truth": r["gt"].text(),
                             "smartcycle_ask": r["decisions"]["smartcycle_ask"].text(),
                             "material_only": r["decisions"]["material_only"].text() if r["decisions"]["material_only"] else None,
                             "correct": r["decisions"]["smartcycle_ask"].key() == r["gt"].key()}
                            for r in rows] for k, rows in per_photo.items()}

    with open(OUT / "results.json", "w") as f:
        json.dump(res, f, indent=2, default=lambda o: dict(o) if isinstance(o, Counter) else str(o))
    write_markdown(res)
    print((OUT / "results.md").read_text())


def pct(x):
    return "n/a" if x is None else f"{x*100:.0f}%"


def write_markdown(res):
    r = res["recognition"]
    L = ["# SmartCycle results", "",
         f"Data: {res['data']['own_photos']} of our phone photos (test only), PSU {res['data']['psu_train']} train / "
         f"{res['data']['psu_test']} test, TrashNet {res['data']['trashnet']}. Model: {res['settings']['clip']}.", "",
         "## Recognition", "", "| Task | Model | PSU test | Our photos |", "|---|---|---|---|",
         f"| Item type (11 classes) | CLIP zero-shot | {pct(r['item_zero_shot']['psu_test'])} | {pct(r['item_zero_shot']['own_photos'])} |",
         f"| Item type (4 PSU classes) | CLIP + logistic regression (train {pct(r['item_linear_probe']['psu_train'])}) | "
         f"{pct(r['item_linear_probe']['psu_test'])} | {pct(r['item_linear_probe']['own_photos_in_scope'])} (n={r['item_linear_probe']['own_in_scope_n']}) |",
         f"| Material | MobileNetV2 trained on TrashNet (TrashNet test {pct(r['material_mobilenet']['trashnet_test_from_reports_metrics'])}) | "
         f"{pct(r['material_mobilenet']['psu_test'])} | {pct(r['material_mobilenet']['own_photos'])} |",
         f"| Material | CLIP zero-shot (TrashNet {pct(r['material_zero_shot']['trashnet_all'])}) | {pct(r['material_zero_shot']['psu_test'])} | {pct(r['material_zero_shot']['own_photos'])} |",
         f"| Condition (given item) | CLIP zero-shot | n/a | {pct(r['condition_zero_shot']['accuracy'])} (n={r['condition_zero_shot']['n']}) |",
         f"| Lid/straw (given item) | CLIP zero-shot | n/a | {pct(r['component_zero_shot']['accuracy'])} (n={r['component_zero_shot']['n']}) |",
         "", "## Recommendations (right outcome: recycle/trash/ask provider, AND right cleaning steps)", ""]
    for ds, title in [("own_photos", "Our phone photos"), ("psu_test", "PSU test set (items assumed clean, no straw)")]:
        L += [f"### {title}", "", "| System | " + " | ".join(P.PROGRAMS[p].name for p in P.PROGRAMS) + " |",
              "|---|" + "---|" * len(P.PROGRAMS)]
        for s in SYSTEMS:
            cells = []
            for p in P.PROGRAMS:
                m = res["decisions"][ds][p][s]
                cells.append("n/a" if m is None else f"{pct(m['decision_accuracy'])} (n={m['n']}; contamination {pct(m['contamination_rate'])}, "
                             f"lost recyclables {pct(m['lost_recyclable_rate'])})")
            L.append(f"| {SYSTEM_LABELS[s].replace(chr(10), ' ')} | " + " | ".join(cells) + " |")
        q = [res["decisions"][ds][p]["smartcycle_ask"]["questions_per_photo"] for p in P.PROGRAMS]
        L += ["", f"Questions asked per photo (threshold {ASK_THRESHOLD}): " + ", ".join(f"{P.PROGRAMS[p].name} {x:.2f}" for p, x in zip(P.PROGRAMS, q)), ""]
    d = res["program_disagreement"]
    L += ["## Do the two programs disagree?", "",
          f"On {d['n_photos_with_both_known']} of our photos with a known answer under both programs, the correct outcome differs for "
          f"{pct(d['share_different_outcome'])}. Item types whose clean-item answer differs: {', '.join(d['item_types_where_clean_outcome_differs'])}.", "",
          "## Response time", "",
          f"SmartCycle (CLIP + rules) {res['latency_seconds']['smartcycle_mean']:.3f} s/photo on {res['latency_seconds']['device']}"
          + (f"; MobileNet {res['latency_seconds']['mobilenet_mean']:.3f} s." if res['latency_seconds']['mobilenet_mean'] else "."), "",
          "## Re-scan case study (sport bottle)", ""]
    for c in res["rescan_case_study"]:
        probs = ", ".join(f"{k} {v:.0%}" for k, v in c["condition_probs"].items())
        L.append(f"- {c['stage']} ({c['photo']}), {P.PROGRAMS[c['program']].name}: CLIP sees {c['pred_item']}, condition [{probs}]"
                 + (f" → unsure, asks the user → {c['decision']}" if c["asks_user"] else f" → {c['decision']}"))
    (OUT / "results.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
