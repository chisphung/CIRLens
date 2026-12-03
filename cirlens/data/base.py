"""Dataset abstractions shared by the built-in loaders and custom datasets."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence


@dataclass
class Query:
    """One composed query.

    Attributes:
        id: unique id within the dataset split.
        reference: image id of the reference image.
        text: the modification text, exactly as the model receives it.
        targets: image ids of the correct answers (empty when hidden, as on test splits).
        partition: name of the gallery this query is ranked against.
        meta: free-form metadata; string and list-of-string fields become slices in the UI.
        foils: optional named hard negatives (name -> image id), for example
            ``{"swap": ..., "no_edit": ...}``. Their scores are compared with the target's.
        group: optional candidate subset (as in CIRR's Recall_subset).
    """

    id: str
    reference: str
    text: str
    targets: List[str] = field(default_factory=list)
    partition: str = "all"
    meta: Dict = field(default_factory=dict)
    foils: Dict[str, str] = field(default_factory=dict)
    group: Optional[List[str]] = None

    def to_dict(self) -> dict:
        d = asdict(self)
        if d["group"] is None:
            d.pop("group")
        return d


@dataclass
class Partition:
    """A gallery that some of the queries are ranked against."""

    name: str
    gallery: List[str]


class CIRDataset:
    """Base class for datasets.

    Subclasses implement :meth:`queries`, :meth:`partitions` and :meth:`image_path`.
    Image ids are strings; :meth:`image_path` maps them to files.
    """

    name: str = "dataset"
    #: "recall" (Recall@K) or "map" (mAP@K, for several ground truths per query)
    metric: str = "recall"
    ks: Sequence[int] = (1, 5, 10, 50)
    #: remove the reference image from its own ranking (the CIRR protocol)
    exclude_reference: bool = False
    #: metadata fields shown as slices in the UI
    slice_fields: Sequence[str] = ()

    def __init__(self, root, split: str = "val", **options):
        self.root = Path(root).expanduser().resolve()
        self.split = split
        self.options = {k: v for k, v in options.items() if v is not None}

    # -- to implement -------------------------------------------------------
    def queries(self) -> List[Query]:
        raise NotImplementedError

    def partitions(self) -> List[Partition]:
        raise NotImplementedError

    def image_path(self, image_id: str) -> Path:
        raise NotImplementedError

    # -- provided -----------------------------------------------------------
    def describe(self) -> dict:
        """JSON-serializable description stored in the results bundle."""
        return {
            "name": self.name,
            "split": self.split,
            "root": str(self.root),
            "metric": self.metric,
            "ks": list(self.ks),
            "exclude_reference": bool(self.exclude_reference),
            "slice_fields": list(self.slice_fields),
            "options": self.options,
        }

    def check(self) -> List[str]:
        """Return a list of problems found in the annotations (empty if none)."""
        problems = []
        parts = {p.name: set(p.gallery) for p in self.partitions()}
        seen = set()
        for q in self.queries():
            if q.id in seen:
                problems.append(f"duplicate query id {q.id}")
            seen.add(q.id)
            if q.partition not in parts:
                problems.append(f"query {q.id}: unknown partition {q.partition!r}")
                continue
            missing = [t for t in q.targets if t not in parts[q.partition]]
            if missing:
                problems.append(f"query {q.id}: targets not in the gallery: {missing[:3]}")
            if len(problems) > 50:
                problems.append("...")
                break
        return problems


def clean_caption(text: str) -> str:
    return text.strip().strip(".?, ").strip()
