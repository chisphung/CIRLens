"""CIRR (Liu et al., ICCV 2021).

Expected layout under ``root`` (the layout of the official repository)::

    cirr/captions/cap.rc2.{train,val,test1}.json
    cirr/image_splits/split.rc2.{train,val,test1}.json
    dev/  test1/  train/            (the NLVR2 images)

The reference image is removed from its own ranking, and Recall_subset ranks
the target among the other members of its image set, as in the official
evaluation.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import List

from ..registry import register_dataset
from .base import CIRDataset, Partition, Query

_SPLIT_TAGS = {"val": "val", "dev": "val", "test": "test1", "test1": "test1", "train": "train"}


@register_dataset("cirr")
class CIRR(CIRDataset):
    ks = (1, 5, 10, 50)
    exclude_reference = True

    def __init__(self, root, split: str = "val"):
        super().__init__(root, split)
        if split not in _SPLIT_TAGS:
            raise ValueError(f"unknown CIRR split {split!r}; use one of {sorted(_SPLIT_TAGS)}")
        self.tag = _SPLIT_TAGS[split]
        ann = self.root / "cirr"
        self.ann_dir = ann if ann.exists() else self.root
        self._queries = None
        self._partitions = None
        self._paths = None

    def _load(self) -> None:
        cap_file = self.ann_dir / "captions" / f"cap.rc2.{self.tag}.json"
        split_file = self.ann_dir / "image_splits" / f"split.rc2.{self.tag}.json"
        for f in (cap_file, split_file):
            if not f.exists():
                raise FileNotFoundError(f"CIRR file not found: {f}")
        rows = json.loads(cap_file.read_text())
        split_map = json.loads(split_file.read_text())
        self._paths = {name: rel for name, rel in split_map.items()}
        queries = []
        for row in rows:
            target = row.get("target_hard")
            meta = {"img_set": str(row["img_set"]["id"])}
            soft = row.get("target_soft")
            if soft:
                meta["target_soft"] = soft
            queries.append(
                Query(
                    id=str(row["pairid"]),
                    reference=row["reference"],
                    text=row["caption"],
                    targets=[target] if target else [],
                    partition="all",
                    meta=meta,
                    group=list(row["img_set"]["members"]),
                )
            )
        self._queries = queries
        self._partitions = [Partition("all", list(split_map.keys()))]

    def queries(self) -> List[Query]:
        if self._queries is None:
            self._load()
        return self._queries

    def partitions(self) -> List[Partition]:
        if self._partitions is None:
            self._load()
        return self._partitions

    def image_path(self, image_id: str) -> Path:
        if self._paths is None:
            self._load()
        rel = self._paths.get(image_id)
        if rel is None:
            return self.root / f"{image_id}.png"
        return (self.root / rel).resolve()
