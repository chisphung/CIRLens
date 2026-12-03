"""CIRCO (Baldrati et al., ICCV 2023).

Expected layout under ``root`` (the layout used by SEARLE)::

    annotations/{val,test}.json
    COCO2017_unlabeled/annotations/image_info_unlabeled2017.json
    COCO2017_unlabeled/unlabeled2017/<12-digit id>.jpg

The gallery is the whole COCO 2017 unlabeled set (123,403 images). Each query
has several ground truths, so the metric is mAP@K. ``image_dir`` can point to
the ``unlabeled2017`` folder if it lives elsewhere.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional

from ..registry import register_dataset
from .base import CIRDataset, Partition, Query


@register_dataset("circo")
class CIRCO(CIRDataset):
    metric = "map"
    ks = (5, 10, 25, 50)
    slice_fields = ("semantic_aspects",)

    def __init__(self, root, split: str = "val", image_dir: Optional[str] = None):
        super().__init__(root, split, image_dir=image_dir)
        if split not in ("val", "test"):
            raise ValueError("CIRCO splits are 'val' and 'test'")
        self.image_dir = Path(image_dir).expanduser() if image_dir else self._find_image_dir()
        self._queries = None
        self._partitions = None

    def _find_image_dir(self) -> Path:
        for cand in (
            self.root / "COCO2017_unlabeled" / "unlabeled2017",
            self.root / "unlabeled2017",
            self.root / "images",
        ):
            if cand.is_dir():
                return cand
        return self.root / "COCO2017_unlabeled" / "unlabeled2017"

    def _gallery_ids(self) -> List[str]:
        info = self.root / "COCO2017_unlabeled" / "annotations" / "image_info_unlabeled2017.json"
        if info.exists():
            return [str(img["id"]) for img in json.loads(info.read_text())["images"]]
        if self.image_dir.is_dir():
            return sorted(str(int(p.stem)) for p in self.image_dir.glob("*.jpg") if p.stem.isdigit())
        raise FileNotFoundError(
            "CIRCO needs the COCO 2017 unlabeled images as its gallery. Download "
            "http://images.cocodataset.org/zips/unlabeled2017.zip and "
            "http://images.cocodataset.org/annotations/image_info_unlabeled2017.zip into "
            f"{self.root / 'COCO2017_unlabeled'} (or pass image_dir=...)."
        )

    def _load(self) -> None:
        ann_file = self.root / "annotations" / f"{self.split}.json"
        if not ann_file.exists():
            raise FileNotFoundError(f"CIRCO file not found: {ann_file}")
        rows = json.loads(ann_file.read_text())
        queries = []
        for row in rows:
            queries.append(
                Query(
                    id=str(row["id"]),
                    reference=str(row["reference_img_id"]),
                    text=row["relative_caption"],
                    targets=[str(t) for t in row.get("gt_img_ids", [])],
                    partition="all",
                    meta={
                        "shared_concept": row.get("shared_concept", ""),
                        "semantic_aspects": list(row.get("semantic_aspects", [])),
                    },
                )
            )
        self._queries = queries
        self._partitions = [Partition("all", self._gallery_ids())]

    def queries(self) -> List[Query]:
        if self._queries is None:
            self._load()
        return self._queries

    def partitions(self) -> List[Partition]:
        if self._partitions is None:
            self._load()
        return self._partitions

    def image_path(self, image_id: str) -> Path:
        return self.image_dir / f"{int(image_id):012d}.jpg"
