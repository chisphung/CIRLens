"""FashionIQ (Wu et al., CVPR 2021).

Expected layout under ``root``::

    captions/cap.{dress,shirt,toptee}.{train,val,test}.json
    image_splits/split.{dress,shirt,toptee}.{train,val,test}.json
    images/<asin>.png

Each category is ranked against its own gallery, and the headline numbers are
the average over categories (the protocol of CLIP4Cir, BLIP4CIR and SPRC).
The two captions are joined as "<Cap1> and <cap2>", as in CLIP4Cir's evaluation.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import List

from ..registry import register_dataset
from .base import CIRDataset, Partition, Query, clean_caption


def join_captions(captions: List[str]) -> str:
    caps = [clean_caption(c) for c in captions if c and clean_caption(c)]
    if not caps:
        return ""
    if len(caps) == 1:
        return caps[0].capitalize()
    return f"{caps[0].capitalize()} and {caps[1]}"


@register_dataset("fashioniq")
class FashionIQ(CIRDataset):
    ks = (1, 5, 10, 50)
    slice_fields = ("category",)
    CATEGORIES = ("dress", "shirt", "toptee")

    def __init__(self, root, split: str = "val", categories=None, image_dir: str = "images"):
        super().__init__(root, split, categories=categories, image_dir=image_dir)
        if categories is None:
            categories = self.CATEGORIES
        if isinstance(categories, str):
            categories = [c.strip() for c in categories.split(",") if c.strip()]
        unknown = set(categories) - set(self.CATEGORIES)
        if unknown:
            raise ValueError(f"unknown FashionIQ categories {sorted(unknown)}")
        self.categories = list(categories)
        self.image_dir = self.root / image_dir
        self._queries = None
        self._partitions = None
        self._ext = None

    def _load(self) -> None:
        queries, partitions = [], []
        for cat in self.categories:
            cap_file = self.root / "captions" / f"cap.{cat}.{self.split}.json"
            split_file = self.root / "image_splits" / f"split.{cat}.{self.split}.json"
            for f in (cap_file, split_file):
                if not f.exists():
                    raise FileNotFoundError(f"FashionIQ file not found: {f}")
            rows = json.loads(cap_file.read_text())
            gallery = json.loads(split_file.read_text())
            for i, row in enumerate(rows):
                caps = list(row.get("captions", []))
                queries.append(
                    Query(
                        id=f"{cat}-{i}",
                        reference=row["candidate"],
                        text=join_captions(caps),
                        targets=[row["target"]] if row.get("target") else [],
                        partition=cat,
                        meta={"category": cat, "captions": caps},
                    )
                )
            partitions.append(Partition(cat, list(gallery)))
        self._queries, self._partitions = queries, partitions

    def queries(self) -> List[Query]:
        if self._queries is None:
            self._load()
        return self._queries

    def partitions(self) -> List[Partition]:
        if self._partitions is None:
            self._load()
        return self._partitions

    def image_path(self, image_id: str) -> Path:
        if self._ext is None:
            for ext in (".png", ".jpg", ".jpeg"):
                if (self.image_dir / f"{image_id}{ext}").exists():
                    self._ext = ext
                    break
        return self.image_dir / f"{image_id}{self._ext or '.png'}"
