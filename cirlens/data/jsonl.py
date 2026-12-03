"""Your own dataset as a folder of images plus one JSONL file.

Layout::

    my_dataset/
      queries.jsonl        one query per line (format below)
      dataset.json         optional settings
      images/...           any layout; ids are paths relative to the folder

A line of ``queries.jsonl``::

    {"id": "q1", "reference": "images/12.jpg", "text": "make the shirt red",
     "targets": ["images/45.jpg"], "partition": "shirts",
     "meta": {"category": "shirt"}, "foils": {"swap": "images/46.jpg"},
     "split": "val"}

Only ``reference`` and ``text`` are required. ``target`` (a single id) is
accepted in place of ``targets``. Without targets, the queries can be browsed
but no metric is computed. ``foils`` are optional named hard negatives whose
scores are compared with the target's.

``dataset.json`` (all keys optional)::

    {"name": "my_dataset", "metric": "recall", "ks": [1, 5, 10, 50],
     "exclude_reference": false, "slice_fields": ["category"],
     "gallery": "gallery.txt"}

``gallery`` is a list of ids, a file with one id per line (or a JSON list),
or a mapping from partition name to either. Without it, each partition's
gallery is every image that its queries mention.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

from ..registry import register_dataset
from .base import CIRDataset, Partition, Query


def _read_id_list(value, base: Path) -> List[str]:
    if isinstance(value, list):
        return [str(v) for v in value]
    path = (base / str(value)).expanduser()
    text = path.read_text()
    if path.suffix == ".json":
        return [str(v) for v in json.loads(text)]
    return [line.strip() for line in text.splitlines() if line.strip()]


@register_dataset("jsonl")
class JSONLDataset(CIRDataset):
    def __init__(self, root, split: str = "all", file: Optional[str] = None):
        path = Path(root).expanduser().resolve()
        if path.is_file():
            file, path = path.name, path.parent
        super().__init__(path, split, file=file)
        self.file = self.root / (file or "queries.jsonl")
        if not self.file.exists():
            raise FileNotFoundError(f"no {self.file.name} in {self.root}")
        cfg_file = self.root / "dataset.json"
        self.config: Dict = json.loads(cfg_file.read_text()) if cfg_file.exists() else {}
        self.metric = self.config.get("metric", "recall")
        if self.metric not in ("recall", "map"):
            raise ValueError("dataset.json: metric must be 'recall' or 'map'")
        self.ks = tuple(self.config.get("ks", (1, 5, 10, 50)))
        self.exclude_reference = bool(self.config.get("exclude_reference", False))
        self.slice_fields = tuple(self.config.get("slice_fields", ()))
        self.display_name = self.config.get("name", self.root.name)
        self._queries: Optional[List[Query]] = None
        self._partitions: Optional[List[Partition]] = None

    def describe(self) -> dict:
        d = super().describe()
        d["display_name"] = self.display_name
        return d

    def _load(self) -> None:
        queries: List[Query] = []
        with self.file.open() as fh:
            for line_no, line in enumerate(fh, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as err:
                    raise ValueError(f"{self.file}:{line_no}: invalid JSON ({err})") from None
                if self.split != "all" and row.get("split", self.split) != self.split:
                    continue
                for key in ("reference", "text"):
                    if key not in row:
                        raise ValueError(f"{self.file}:{line_no}: missing {key!r}")
                targets = row.get("targets")
                if targets is None:
                    targets = [row["target"]] if row.get("target") else []
                if isinstance(targets, str):
                    targets = [targets]
                group = row.get("group")
                queries.append(
                    Query(
                        id=str(row.get("id", line_no)),
                        reference=str(row["reference"]),
                        text=str(row["text"]),
                        targets=[str(t) for t in targets],
                        partition=str(row.get("partition", "all")),
                        meta=dict(row.get("meta", {})),
                        foils={str(k): str(v) for k, v in row.get("foils", {}).items()},
                        group=[str(g) for g in group] if group else None,
                    )
                )
        if not queries:
            raise ValueError(f"{self.file}: no queries for split {self.split!r}")
        names = list(dict.fromkeys(q.partition for q in queries))
        gallery_cfg = self.config.get("gallery")
        partitions = []
        for name in names:
            if isinstance(gallery_cfg, dict):
                gallery = _read_id_list(gallery_cfg[name], self.root) if name in gallery_cfg else None
            elif gallery_cfg is not None:
                gallery = _read_id_list(gallery_cfg, self.root)
            else:
                gallery = None
            if gallery is None:
                seen: Dict[str, None] = {}
                for q in queries:
                    if q.partition != name:
                        continue
                    for img in [q.reference, *q.targets, *q.foils.values(), *(q.group or [])]:
                        seen.setdefault(img, None)
                gallery = list(seen)
            partitions.append(Partition(name, gallery))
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
        p = Path(image_id)
        if p.is_absolute():
            return p
        base = self.config.get("image_root")
        return (self.root / base / p) if base else (self.root / p)
