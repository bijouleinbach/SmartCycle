"""SmartCycle's recognition model: CLIP, a vision-language foundation model.

Why CLIP instead of training our own CNN: no public dataset labels the things
local rules depend on (item type, visible food/liquid, lids), and our own phone
photos are far too few to train on. CLIP was pre-trained with contrastive
learning on hundreds of millions of image-text pairs (Radford et al. 2021;
here the open LAION-2B ViT-L/14 weights from OpenCLIP), so it can match a
photo to a *text description* of a class it was never explicitly trained on
("zero-shot"). That lets us use every one of our photos for testing.

    photo --image encoder--> vector ─┐
                                     ├─ cosine similarity -> softmax -> class probabilities
    "a photo of a pizza box" --text encoder--> vector ─┘

We also fit a linear probe (logistic regression on CLIP image vectors) on
public data as the supervised comparison (see src/experiment.py).
"""

import hashlib
import os
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.data import open_image
from src.items import (CAN_HOLD_FILM, COMPONENT_PROMPTS, CONDITION_PROMPTS, GREASE_MATTERS, HAS_COMPONENTS,
                       HOLDS_LIQUID, ITEM_MATERIAL, ITEM_NAMES, ITEM_PROMPTS, ITEM_TYPES)

# Default: ViT-L/14 (~1.7 GB download). It beat ViT-B/32 on the public PSU
# test set (item type 89% vs 78%), so it's the default. Run the smaller model with
#   SMARTCYCLE_CLIP=ViT-B-32:laion2b_s34b_b79k python -m src.experiment
MODEL_NAME, PRETRAINED = os.environ.get("SMARTCYCLE_CLIP", "ViT-L-14:laion2b_s32b_b82k").split(":")
CACHE_DIR = Path(__file__).resolve().parent.parent / "cache"
LOGIT_SCALE = 100.0  # CLIP's learned temperature


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def conditions_for(item: str):
    """Conditions that are physically possible (and matter) for an item type."""
    out = ["clean"]
    if item in HOLDS_LIQUID:
        out.append("liquid")
    if item in HOLDS_LIQUID or item in GREASE_MATTERS:
        out.append("food_residue")
    if item in GREASE_MATTERS:
        out.append("grease")
    if item in CAN_HOLD_FILM:
        out.append("mixed_materials")
    return out


class ClipRecognizer:
    def __init__(self, device: str | None = None):
        import open_clip

        self.device = device or pick_device()
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(MODEL_NAME, pretrained=PRETRAINED)
        self.model = self.model.to(self.device).eval()
        self.tokenizer = open_clip.get_tokenizer(MODEL_NAME)
        self.item_text = self._class_vectors({k: ITEM_PROMPTS[k] for k in ITEM_TYPES})
        # Condition/component prompts mention the item: "a photo of a pizza box with grease stains".
        self.condition_text = {
            item: self._class_vectors({c: [p.format(ITEM_NAMES[item]) for p in CONDITION_PROMPTS[c]]
                                       for c in conditions_for(item)})
            for item in ITEM_TYPES
        }
        self.component_text = {
            item: self._class_vectors({c: [p.format(ITEM_NAMES[item]) for p in COMPONENT_PROMPTS[c]]
                                       for c in COMPONENT_PROMPTS})
            for item in HAS_COMPONENTS
        }

    # ---- encoders -------------------------------------------------------
    @torch.no_grad()
    def _text(self, prompts):
        v = self.model.encode_text(self.tokenizer(prompts).to(self.device)).float()
        return torch.nn.functional.normalize(v, dim=-1)

    def _class_vectors(self, prompts_by_class):
        """Average the prompt vectors per class (prompt ensembling)."""
        names = list(prompts_by_class)
        vecs = [torch.nn.functional.normalize(self._text(prompts_by_class[n]).mean(0), dim=-1) for n in names]
        return names, torch.stack(vecs).cpu().numpy()

    @torch.no_grad()
    def embed(self, images, batch_size=64):
        """PIL images -> L2-normalized CLIP image vectors (N x 768 for ViT-L/14)."""
        out = []
        for i in range(0, len(images), batch_size):
            batch = torch.stack([self.preprocess(im) for im in images[i:i + batch_size]]).to(self.device)
            v = self.model.encode_image(batch).float()
            out.append(torch.nn.functional.normalize(v, dim=-1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, self.model.visual.output_dim), np.float32)

    def embed_paths(self, paths, batch_size=64):
        """Like embed(), with an on-disk cache so experiments re-run in seconds."""
        CACHE_DIR.mkdir(exist_ok=True)
        key = hashlib.sha1(("|".join(paths) + MODEL_NAME + PRETRAINED).encode()).hexdigest()[:16]
        cache = CACHE_DIR / f"clip_{key}.npy"
        if cache.exists():
            return np.load(cache)
        vecs = []
        for i in range(0, len(paths), 512):
            vecs.append(self.embed([open_image(p) for p in paths[i:i + 512]], batch_size))
        vecs = np.concatenate(vecs)
        np.save(cache, vecs)
        return vecs

    # ---- zero-shot classification --------------------------------------
    @staticmethod
    def _probs(image_vecs, class_vectors):
        names, text = class_vectors
        logits = LOGIT_SCALE * image_vecs @ text.T
        logits -= logits.max(axis=1, keepdims=True)
        p = np.exp(logits)
        return names, p / p.sum(axis=1, keepdims=True)

    def item_probs(self, image_vecs):
        return self._probs(image_vecs, self.item_text)

    def predict_vec(self, vec, item: str | None = None) -> dict:
        """Full recognition for one image vector. Pass `item` to skip item recognition."""
        v = vec[None, :]
        names, p = self.item_probs(v)
        item_probs = dict(zip(names, p[0].round(4).tolist()))
        if item is None:
            item = names[int(p[0].argmax())]
        c_names, c_p = self._probs(v, self.condition_text[item])
        condition = c_names[int(c_p[0].argmax())]
        if item in HAS_COMPONENTS:
            k_names, k_p = self._probs(v, self.component_text[item])
            component, comp_probs = k_names[int(k_p[0].argmax())], dict(zip(k_names, k_p[0].round(4).tolist()))
        else:
            component, comp_probs = "none", {"none": 1.0}
        return {
            "item_type": item,
            "material": ITEM_MATERIAL[item],
            "item_probs": item_probs,
            "condition": condition,
            "condition_probs": dict(zip(c_names, c_p[0].round(4).tolist())),
            "component": component,
            "component_probs": comp_probs,
        }

    def predict(self, image: Image.Image) -> dict:
        t = time.perf_counter()
        out = self.predict_vec(self.embed([image])[0])
        out["seconds"] = round(time.perf_counter() - t, 3)
        return out


@lru_cache(maxsize=1)
def load_recognizer():
    return ClipRecognizer()
