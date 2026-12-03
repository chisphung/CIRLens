"""Runs (bundles) loaded by the viewer, and the reviews people leave on queries."""
from __future__ import annotations

import json
import re
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from ..analysis import stats, textops
from ..analysis.bundle import Bundle, find_bundles


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", text).strip("-") or "run"


class Run:
    """One bundle plus the derived per-query data the viewer needs."""

    def __init__(self, rid: str, path: Path, data_roots: Dict[str, str]):
        self.id = rid
        self.bundle = Bundle(path)
        self.meta = self.bundle.meta
        self.data_roots = data_roots
        self._lock = threading.Lock()
        self._ready = False

    # -- identity --------------------------------------------------------------
    @property
    def dataset(self) -> str:
        return self.meta["dataset"]["name"]

    @property
    def split(self) -> str:
        return self.meta["dataset"]["split"]

    @property
    def group_key(self) -> str:
        """Runs with the same key rank the same queries and can be compared."""
        d = self.meta["dataset"]
        name = d.get("display_name") or d["name"]
        return f"{name}/{d['split']}"

    def summary_row(self) -> dict:
        m = self.meta.get("metrics", {})
        return {
            "id": self.id,
            "name": self.meta.get("name", self.id),
            "group": self.group_key,
            "dataset": self.dataset,
            "split": self.split,
            "model": self.meta["model"]["name"],
            "n_queries": self.meta["n_queries"],
            "metric": m.get("metric"),
            "headline": m.get("macro", {}),
            "probes": self.meta.get("probes", []),
            "created": self.meta.get("created"),
        }

    # -- lazy loading -------------------------------------------------------------
    def ensure(self) -> "Run":
        if self._ready:
            return self
        with self._lock:
            if self._ready:
                return self
            b = self.bundle
            self.queries = b.queries
            self.A = b.arrays
            self.images = b.images
            self.part_names = b.partitions["names"]
            self.gallery = [np.asarray(g, dtype=np.int64) for g in b.partitions["gallery"]]
            self.qindex = {q["id"]: i for i, q in enumerate(self.queries)}
            self.image_index = {img["id"]: i for i, img in enumerate(self.images)}
            self.tags = self._compute_tags()
            self.text_lower = [q["text"].lower() for q in self.queries]
            self._ready = True
        return self

    def _compute_tags(self) -> List[List[str]]:
        d = self.meta["dataset"]
        fields = list(d.get("slice_fields", []))
        # also any string metadata field with few distinct values
        candidates = Counter()
        for q in self.queries[:2000]:
            for k, v in q.get("meta", {}).items():
                if isinstance(v, str) and len(v) <= 40:
                    candidates[k] += 1
        for k in candidates:
            vals = {q.get("meta", {}).get(k) for q in self.queries}
            if k not in fields and 1 < len(vals) <= 50:
                fields.append(k)
        many_parts = len(self.part_names) > 1
        out = []
        for q in self.queries:
            ts = [f"text:{t}" for t in textops.tags(q["text"])]
            meta = q.get("meta", {})
            for f in fields:
                v = meta.get(f)
                if isinstance(v, list):
                    ts += [f"{f}:{x}" for x in v]
                elif v is not None and v != "":
                    ts.append(f"{f}:{v}")
            if many_parts and "category" not in fields:
                ts.append(f"partition:{q.get('partition')}")
            out.append(ts)
        return out

    # -- images ---------------------------------------------------------------
    @property
    def data_root(self) -> Path:
        override = self.data_roots.get(self.dataset) or self.data_roots.get(self.group_key)
        return Path(override or self.meta["dataset"]["root"]).expanduser()

    def image_path(self, idx: int) -> Path:
        p = Path(self.images[idx]["path"])
        return p if p.is_absolute() else self.data_root / p

    def has_images(self) -> bool:
        self.ensure()
        return self.image_path(0).exists() if self.images else False


class RunStore:
    def __init__(self, roots: List[str], data_roots: Optional[Dict[str, str]] = None):
        self.roots = [Path(r).expanduser() for r in roots]
        self.data_roots = data_roots or {}
        self.runs: Dict[str, Run] = {}
        self.refresh()

    def refresh(self) -> None:
        found: Dict[str, Run] = {}
        for root in self.roots:
            if not root.exists():
                continue
            for path in find_bundles(root):
                existing = next((r for r in self.runs.values() if r.bundle.path == path), None)
                if existing is not None:
                    found[existing.id] = existing
                    continue
                rid = _slug(path.name)
                base, k = rid, 2
                while rid in found:
                    rid, k = f"{base}-{k}", k + 1
                found[rid] = Run(rid, path, self.data_roots)
        self.runs = found

    def get(self, rid: str) -> Run:
        if rid not in self.runs:
            self.refresh()
        if rid not in self.runs:
            raise KeyError(rid)
        return self.runs[rid].ensure()

    def siblings(self, run: Run) -> List[Run]:
        return [r for r in self.runs.values() if r.group_key == run.group_key]


class Reviews:
    """Append-only JSONL of review marks; the last mark per query wins."""

    LABELS = ("ok", "unsure", "bad", "clear")

    def __init__(self, path: Path):
        self.path = Path(path)
        self._lock = threading.Lock()
        self.marks: Dict[str, dict] = {}
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                try:
                    e = json.loads(line)
                except ValueError:
                    continue
                self._apply(e)

    def _apply(self, e: dict) -> None:
        if e.get("label") == "clear":
            self.marks.pop(e["key"], None)
        else:
            self.marks[e["key"]] = e

    @staticmethod
    def key(run: Run, qid: str) -> str:
        return f"{run.group_key}/{qid}"

    def get(self, run: Run, qid: str) -> Optional[dict]:
        return self.marks.get(self.key(run, qid))

    def set(self, run: Run, qid: str, label: str, note: str = "") -> dict:
        if label not in self.LABELS:
            raise ValueError(f"label must be one of {self.LABELS}")
        e = {"key": self.key(run, qid), "group": run.group_key, "query": qid,
             "label": label, "note": note, "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a") as fh:
                fh.write(json.dumps(e) + "\n")
            self._apply(e)
        return e

    def for_group(self, group: str) -> List[dict]:
        return [e for e in self.marks.values() if e["group"] == group]
