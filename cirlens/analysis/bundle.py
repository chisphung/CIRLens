"""Reading and writing results bundles.

A bundle is a folder::

    meta.json          dataset, model, settings, metrics
    images.json        [{"id": image id, "path": path relative to the dataset root}, ...]
    partitions.json    {"names": [...], "gallery": [[image index, ...], ...]}
    queries.jsonl      one query per line, with the texts used by the probes
    results.npz        per-query arrays: ranks, scores, top-K, probe results
    embeddings.npz     optional: gallery and query embeddings (float16)

Bundles hold no images, so they can be shared without the dataset; the viewer
reads images from the user's own copy of the dataset.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

FORMAT = "cirlens-bundle"
VERSION = 1


def write_bundle(out_dir, meta: dict, images: List[dict], partitions: dict,
                 queries: List[dict], arrays: Dict[str, np.ndarray],
                 embeddings: Optional[Dict[str, np.ndarray]] = None) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    meta = dict(meta, format=FORMAT, version=VERSION)
    (out / "images.json").write_text(json.dumps(images))
    (out / "partitions.json").write_text(json.dumps(partitions))
    with (out / "queries.jsonl").open("w") as fh:
        for q in queries:
            fh.write(json.dumps(q, ensure_ascii=False) + "\n")
    np.savez_compressed(out / "results.npz", **arrays)
    if embeddings:
        np.savez(out / "embeddings.npz", **embeddings)
    # meta.json last: its presence marks a complete bundle
    (out / "meta.json").write_text(json.dumps(meta, indent=1, default=_json_default))
    return out


def _json_default(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return None if np.isnan(obj) else float(obj)
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"not JSON serializable: {type(obj)}")


def is_bundle(path) -> bool:
    p = Path(path) / "meta.json"
    if not p.exists():
        return False
    try:
        return json.loads(p.read_text()).get("format") == FORMAT
    except (OSError, ValueError):
        return False


def find_bundles(root) -> List[Path]:
    root = Path(root)
    if is_bundle(root):
        return [root]
    return sorted(p.parent for p in root.rglob("meta.json") if is_bundle(p.parent))


class Bundle:
    """Read access to a bundle; arrays are loaded on first use."""

    def __init__(self, path):
        self.path = Path(path)
        self.meta = json.loads((self.path / "meta.json").read_text())
        self._images = self._partitions = self._queries = self._arrays = None
        self._embeddings = None

    @property
    def images(self) -> List[dict]:
        if self._images is None:
            self._images = json.loads((self.path / "images.json").read_text())
        return self._images

    @property
    def partitions(self) -> dict:
        if self._partitions is None:
            self._partitions = json.loads((self.path / "partitions.json").read_text())
        return self._partitions

    @property
    def queries(self) -> List[dict]:
        if self._queries is None:
            with (self.path / "queries.jsonl").open() as fh:
                self._queries = [json.loads(line) for line in fh if line.strip()]
        return self._queries

    @property
    def arrays(self) -> Dict[str, np.ndarray]:
        if self._arrays is None:
            with np.load(self.path / "results.npz", allow_pickle=False) as z:
                self._arrays = {k: z[k] for k in z.files}
        return self._arrays

    @property
    def has_embeddings(self) -> bool:
        return (self.path / "embeddings.npz").exists()

    @property
    def embeddings(self) -> Dict[str, np.ndarray]:
        if self._embeddings is None:
            if not self.has_embeddings:
                raise FileNotFoundError(f"{self.path} has no embeddings.npz")
            with np.load(self.path / "embeddings.npz", allow_pickle=False) as z:
                self._embeddings = {k: z[k] for k in z.files}
        return self._embeddings
