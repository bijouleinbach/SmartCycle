"""Fetch the Portland State University recycling dataset into our CSV format.

11,500 photos (128x128 px) of single items on a plain background, 5 classes,
with the authors' own train/test split (9,200 / 2,300):
boxes (paperboard food boxes), glass bottles, soda cans, crushed soda cans,
plastic bottles. Classes are item types, so they map directly onto
src.items.ITEM_TYPES. No condition/lid labels.

Source: https://web.cecs.pdx.edu/~singh/rcyc-web/
Paper:  S. Singh, M. Luo, Y. Li. Generalized Anomaly Detection. arXiv:2110.15108.

Run:  python -m scripts.download_psu      (~174 MB download, ~1 min)
Writes data/psu/labeled/{train,test}/*.jpg and data/psu/labeled/labels.csv.
"""

import csv
import ssl
import tarfile
import urllib.request
from pathlib import Path

import certifi
import numpy as np
from PIL import Image

from src.data import DATA_DIR
from src.items import ITEM_MATERIAL
from src.labels import CSV_COLUMNS

URL = "https://web.cecs.pdx.edu/~singh/rcyc-web/recycle_data_shuffled.tar.gz"
# Class index -> item type. Checked by eye against sample images of each class.
CLASSES = {
    0: "paperboard_box",    # "Boxes": cereal/pasta/cracker boxes
    1: "glass_bottle_jar",  # "Glass Bottles"
    2: "metal_can",         # "Soda Cans"
    3: "metal_can",         # "Crushed Soda Cans"
    4: "plastic_bottle",    # "Plastic Bottles"
}
ORIGINAL = {0: "box", 1: "glass_bottle", 2: "soda_can", 3: "crushed_can", 4: "plastic_bottle"}


def main():
    cache = DATA_DIR / "psu_download"
    cache.mkdir(parents=True, exist_ok=True)
    archive, npz = cache / "recycle_data_shuffled.tar.gz", cache / "recycle_data_shuffled.npz"
    if not npz.exists():
        if not archive.exists():
            print(f"Downloading {URL} ...")
            ctx = ssl.create_default_context(cafile=certifi.where())
            with urllib.request.urlopen(URL, context=ctx) as r, open(archive, "wb") as f:
                f.write(r.read())
        with tarfile.open(archive) as t:
            t.extractall(cache, filter="data")

    out = DATA_DIR / "psu" / "labeled"
    data = np.load(npz)
    rows = []
    for split in ("train", "test"):
        (out / split).mkdir(parents=True, exist_ok=True)
        x, y = data[f"x_{split}"], data[f"y_{split}"].ravel()
        for i, (img, label) in enumerate(zip(x, y)):
            name = f"{split}/{split}_{i:05d}_{ORIGINAL[int(label)]}.jpg"
            path = out / name
            if not path.exists():
                Image.fromarray(img).save(path, quality=92)
            item = CLASSES[int(label)]
            rows.append({c: "" for c in CSV_COLUMNS} | {
                "filename": name, "item_type": item, "material": ITEM_MATERIAL[item]})
    with open(out / "labels.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {len(rows)} images to {out}")


if __name__ == "__main__":
    main()
