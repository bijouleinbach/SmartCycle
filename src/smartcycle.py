"""SmartCycle loop with CLIP recognition and a selected recycling program.

    photo -> CLIP (item type, condition, lid/straw) -> program rules -> ready?
      ready  -> final bin + the program's own wording as the reason
      not    -> preparation steps -> user prepares the item -> re-scan -> verify

The user is asked a one-tap question instead of the system guessing when:
- CLIP is unsure of the item type, or
- CLIP is unsure of the condition AND the condition would change the answer
  (e.g. a paper cup is trash either way in both programs, so no question).

Same interface as src.pipeline.Session, so the web app can use either.
Terminal demo:  python -m src.smartcycle --program urbana before.jpg after.jpg
"""

import argparse
import time
from dataclasses import asdict

from src import programs as P
from src.clip_model import conditions_for, load_recognizer
from src.data import open_image
from src.items import COMPONENT_PROMPTS, HAS_COMPONENTS, ITEM_NAMES, ITEM_TYPES
from src.pipeline import StepResult

ASK_THRESHOLD = 0.8
MAX_ATTEMPTS = 3
CONDITION_CHOICES = ["clean", "liquid", "food_residue", "grease", "mixed_materials"]
COMPONENT_CHOICES = list(COMPONENT_PROMPTS)
CLASSES = {"item_type": ITEM_TYPES, "condition": CONDITION_CHOICES, "component": COMPONENT_CHOICES}


def _axis(label, probs):
    return {"label": label, "confidence": float(probs.get(label, 1.0)), "probs": probs, "trained": True}


class SmartSession:
    def __init__(self, program: P.Program = P.URBANA, recognizer=None):
        self.program = program
        self.recognizer = recognizer or load_recognizer()
        self.history: list[StepResult] = []
        self._pending = None
        self.done = False
        self.trained_axes = list(CLASSES)

    @property
    def attempt(self):
        return len(self.history) + 1

    def scan(self, image, answers: dict | None = None) -> StepResult:
        start = time.perf_counter()
        vec = self.recognizer.embed([image])[0]
        self._pending = vec
        return self._resolve(vec, answers or {}, time.perf_counter() - start)

    def answer(self, answers: dict) -> StepResult:
        if self._pending is None:
            raise RuntimeError("Nothing is waiting for an answer.")
        return self._resolve(self._pending, answers, 0.0)

    def _resolve(self, vec, answers, seconds):
        for axis, value in answers.items():
            if axis in CLASSES and value not in CLASSES[axis]:
                raise ValueError(f"Unknown {axis} {value!r}")
        p = self.recognizer.predict_vec(vec)
        item_conf = p["item_probs"][p["item_type"]]
        item = answers.get("item_type") or (p["item_type"] if item_conf >= ASK_THRESHOLD else None)
        if item is None:
            return self._ask(p, ["item_type"], {}, seconds)
        if item != p["item_type"]:
            p = self.recognizer.predict_vec(vec, item=item)
        labels = {"item_type": item}

        allowed = conditions_for(item)
        cond = answers.get("condition")
        if cond is None:
            matters = len({self.program.decide(item, c).key() for c in allowed}) > 1
            if not matters:
                cond = "clean"
            elif p["condition_probs"][p["condition"]] >= ASK_THRESHOLD:
                cond = p["condition"]
            else:
                return self._ask(p, ["condition"], labels, seconds)
        labels["condition"] = cond

        comp = answers.get("component") or (p["component"] if item in HAS_COMPONENTS else "none")
        labels["component"] = comp

        decision = self.program.decide(item, cond, comp)
        if not decision.ready and self.attempt >= MAX_ATTEMPTS:
            decision = P.Decision(P.TRASH, (), f"Still not ready after {MAX_ATTEMPTS} scans. When in doubt, throw it "
                                               "out: one contaminated item can spoil a whole load.", decision.source)
        verification = self._verify(labels, decision)
        self._pending = None
        result = StepResult("final" if decision.ready else "prep", self.attempt, self._prediction(p), labels, [],
                            self._decision_dict(decision), verification, seconds)
        self.history.append(result)
        self.done = decision.ready
        return result

    def _ask(self, p, axes, labels, seconds):
        return StepResult("need_input", self.attempt, self._prediction(p), labels, axes, seconds=seconds)

    def _prediction(self, p):
        return {"item_type": _axis(p["item_type"], p["item_probs"]),
                "condition": _axis(p["condition"], p["condition_probs"]),
                "component": _axis(p["component"], p["component_probs"])}

    def _decision_dict(self, d: P.Decision):
        notes = [f"Source: {d.source}"] + list(self.program.notes)
        return {"ready": d.ready, "bin": d.bin, "reason": d.reason,
                "steps": [P.STEP_TEXT[s] for s in d.steps], "notes": notes, "program": self.program.name}

    def _verify(self, labels, decision):
        if not self.history:
            return []
        prev = self.history[-1]
        msgs = []
        if prev.labels["item_type"] != labels["item_type"]:
            msgs.append(f"Heads up: this looks like a {ITEM_NAMES[labels['item_type']]}, but the last scan looked like "
                        f"a {ITEM_NAMES[prev.labels['item_type']]}. Make sure it's the same item.")
        if decision.ready:
            msgs.append("Verified: the item is ready now.")
        else:
            done = [s for s in prev.decision["steps"] if s not in decision.steps]
            msgs += [f"Done: {s}" for s in done] + [f"Still needed: {s}" for s in decision.steps if s in prev.decision["steps"]]
        return msgs


def _cli():
    ap = argparse.ArgumentParser(description="Run the SmartCycle loop on photos (extra photos are re-scans).")
    ap.add_argument("--program", choices=list(P.PROGRAMS), default="urbana")
    ap.add_argument("photos", nargs="+")
    args = ap.parse_args()
    session = SmartSession(P.PROGRAMS[args.program])
    print(f"Program: {session.program.name}  ({session.program.url})")
    for path in args.photos:
        print(f"\n=== Scan {session.attempt}: {path}")
        r = session.scan(open_image(path))
        while r.status == "need_input":
            axis = r.ask[0]
            guess = r.prediction[axis]
            options = CLASSES[axis] if axis != "condition" else conditions_for(r.labels["item_type"])
            choice = input(f"{axis} (model guess: {guess['label']} {guess['confidence']:.0%})? {options}: ").strip()
            while choice not in options:
                choice = input(f"Please type one of {options}: ").strip()
            r = session.answer({**r.labels, axis: choice})
        pred = r.prediction
        print(f"  Saw: {pred['item_type']['label']} ({pred['item_type']['confidence']:.0%}), "
              f"{r.labels['condition']}, {r.labels['component']}  [{r.seconds:.2f}s]")
        for m in r.verification:
            print("  " + m)
        d = r.decision
        if r.status == "final":
            print(f"  FINAL: {d['bin'].upper()}. {d['reason']}")
            break
        print(f"  NOT READY. {d['reason']}")
        for s in d["steps"]:
            print(f"   - {s}")
    if not session.done:
        print("\nPrepare the item, take another photo, and pass it as the next argument.")


if __name__ == "__main__":
    _cli()
