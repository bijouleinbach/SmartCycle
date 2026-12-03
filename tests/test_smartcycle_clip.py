"""SmartSession (CLIP + program rules) with a fake recognizer: no model download needed."""

import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from src import programs as P
from src.clip_model import conditions_for
from src.items import ITEM_TYPES
from src.smartcycle import SmartSession


class FakeRecognizer:
    """Returns queued predictions, one per scanned photo."""

    def __init__(self, *preds):
        self.preds = list(preds)
        self.current = None

    def embed(self, images):
        self.current = self.preds.pop(0)
        return np.zeros((len(images), 4))

    def predict_vec(self, vec, item=None):
        item_name, item_conf, cond, cond_conf, comp = self.current
        item_probs = {t: (item_conf if t == item_name else (1 - item_conf) / (len(ITEM_TYPES) - 1)) for t in ITEM_TYPES}
        item = item or item_name
        allowed = conditions_for(item)
        cond = cond if cond in allowed else "clean"
        cond_probs = {c: (cond_conf if c == cond else (1 - cond_conf) / max(1, len(allowed) - 1)) for c in allowed}
        return {"item_type": item, "item_probs": item_probs, "condition": cond, "condition_probs": cond_probs,
                "component": comp, "component_probs": {comp: 0.9}, "material": ""}


IMG = Image.new("RGB", (8, 8))


def test_bottle_with_liquid_then_verified_empty():
    s = SmartSession(P.URBANA, FakeRecognizer(("plastic_bottle", 0.95, "liquid", 0.9, "lid"),
                                              ("plastic_bottle", 0.95, "clean", 0.9, "lid")))
    r1 = s.scan(IMG)
    assert r1.status == "prep" and r1.decision["steps"] == [P.STEP_TEXT[P.EMPTY]]
    r2 = s.scan(IMG)
    assert r2.status == "final" and r2.decision["bin"] == P.RECYCLING
    assert "Verified: the item is ready now." in r2.verification


def test_same_photo_different_program():
    glass = ("glass_bottle_jar", 0.95, "clean", 0.95, "none")
    assert SmartSession(P.URBANA, FakeRecognizer(glass)).scan(IMG).decision["bin"] == P.RECYCLING
    assert SmartSession(P.UIUC, FakeRecognizer(glass)).scan(IMG).decision["bin"] == P.TRASH


def test_asks_about_item_when_unsure():
    s = SmartSession(P.URBANA, FakeRecognizer(("plastic_bottle", 0.4, "clean", 0.95, "none")))
    r = s.scan(IMG)
    assert r.status == "need_input" and r.ask == ["item_type"]
    r = s.answer({"item_type": "paper_cup"})
    assert r.status == "final" and r.decision["bin"] == P.TRASH


def test_no_condition_question_when_it_cannot_change_the_answer():
    # A paper cup is trash in Urbana whatever is inside, so don't bother the user.
    s = SmartSession(P.URBANA, FakeRecognizer(("paper_cup", 0.95, "liquid", 0.4, "lid")))
    assert s.scan(IMG).status == "final"


def test_asks_about_condition_when_it_matters():
    s = SmartSession(P.URBANA, FakeRecognizer(("pizza_box", 0.95, "grease", 0.5, "none")))
    r = s.scan(IMG)
    assert r.ask == ["condition"]
    assert s.answer({**r.labels, "condition": "grease"}).decision["bin"] == P.TRASH


@pytest.fixture
def clip_client(monkeypatch):
    import app.server as server

    monkeypatch.setattr(server, "USE_CLIP", True)
    monkeypatch.setattr(server, "predictor", FakeRecognizer(*[("glass_bottle_jar", 0.95, "clean", 0.95, "none")] * 4))
    server.sessions.clear()
    return TestClient(server.app)


def test_web_app_program_switch(clip_client):
    sid = clip_client.post("/api/sessions").json()["id"]
    state = clip_client.get(f"/api/sessions/{sid}").json()
    assert state["program"] == "urbana" and set(state["programs"]) == set(P.PROGRAMS)
    buf = io.BytesIO()
    IMG.save(buf, "JPEG")
    up = lambda: clip_client.post(f"/api/sessions/{sid}/photo", files={"file": ("a.jpg", buf.getvalue(), "image/jpeg")}).json()
    assert up()["steps"][-1]["decision"]["bin"] == P.RECYCLING
    clip_client.post(f"/api/sessions/{sid}/program", json={"program": "uiuc"})
    assert up()["steps"][-1]["decision"]["bin"] == P.TRASH
    assert clip_client.post(f"/api/sessions/{sid}/program", json={"program": "nowhere"}).status_code == 400
