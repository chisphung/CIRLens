"""Write a small synthetic CIR dataset in CIRLens's JSONL format.

Each image shows two colored blocks, a top one and a bottom one. A query asks
to recolor one block ("make the top block red"). Two foils make the binding
test explicit:

* ``wrong_block``: the other block got the new color (the attribute was bound
  to the wrong object);
* ``no_edit``: the reference image, unchanged.

Usage::

    python examples/toy_dataset.py toy_data
    cirlens check --dataset jsonl --data-root toy_data
    cirlens run --dataset jsonl --data-root toy_data --model clip_sum \\
        --model-arg arch=ViT-B-32 --out runs/toy_clip
"""
from __future__ import annotations

import itertools
import json
import random
import sys
from pathlib import Path

COLORS = {
    "red": (220, 50, 47), "blue": (38, 139, 210), "green": (60, 170, 60), "yellow": (240, 200, 40),
    "purple": (140, 80, 190), "orange": (240, 130, 30), "black": (30, 30, 30), "white": (245, 245, 245),
}


def draw(top: str, bottom: str, size: int = 128):
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (size, size), (200, 200, 200))
    d = ImageDraw.Draw(img)
    m = size // 8
    d.rectangle([m, m, size - m, size // 2 - m // 2], fill=COLORS[top])
    d.rectangle([m, size // 2 + m // 2, size - m, size - m], fill=COLORS[bottom])
    return img


def make(out: Path, n_queries: int = 120, seed: int = 0) -> Path:
    out = Path(out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    names = list(COLORS)
    for top, bottom in itertools.product(names, names):
        p = out / "images" / f"{top}_{bottom}.png"
        if not p.exists():
            draw(top, bottom).save(p)
    rng = random.Random(seed)
    rows = []
    for i in range(n_queries):
        top, bottom = rng.sample(names, 2)
        new = rng.choice([c for c in names if c not in (top, bottom)])
        part = rng.choice(["top", "bottom"])
        target = (new, bottom) if part == "top" else (top, new)
        wrong = (top, new) if part == "top" else (new, bottom)
        rows.append({
            "id": f"q{i:04d}",
            "reference": f"images/{top}_{bottom}.png",
            "text": f"make the {part} block {new}",
            "targets": [f"images/{target[0]}_{target[1]}.png"],
            "meta": {"edited_block": part},
            "foils": {"wrong_block": f"images/{wrong[0]}_{wrong[1]}.png",
                      "no_edit": f"images/{top}_{bottom}.png"},
        })
    with (out / "queries.jsonl").open("w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    gallery = sorted(f"images/{p.name}" for p in (out / "images").glob("*.png"))
    (out / "dataset.json").write_text(json.dumps({
        "name": "toy-blocks", "metric": "recall", "ks": [1, 5, 10],
        "exclude_reference": False, "slice_fields": ["edited_block"], "gallery": gallery,
    }, indent=1))
    return out


if __name__ == "__main__":
    target = Path(sys.argv[1] if len(sys.argv) > 1 else "toy_data")
    make(target)
    print(f"wrote {target}/queries.jsonl, {target}/dataset.json and {len(COLORS) ** 2} images")
