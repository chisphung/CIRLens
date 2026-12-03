"""Retrieval metrics from target ranks (1-based; 0 or less means "no target")."""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np


def recall_at(ranks: np.ndarray, k: int) -> float:
    ranks = np.asarray(ranks)
    valid = ranks > 0
    if not valid.any():
        return float("nan")
    return float(100.0 * np.mean(ranks[valid] <= k))


def ap_at(target_ranks: Sequence[int], k: int) -> float:
    """Average precision at k with several ground truths (the CIRCO definition)."""
    ranks = [r for r in target_ranks if r > 0]
    if not ranks:
        return float("nan")
    hits = sorted(r for r in ranks if r <= k)
    total = sum((h + 1) / r for h, r in enumerate(hits))
    return total / min(k, len(ranks))


def map_at(target_rank_lists: Sequence[Sequence[int]], k: int) -> float:
    vals = [ap_at(r, k) for r in target_rank_lists if any(x > 0 for x in r)]
    return float(100.0 * np.mean(vals)) if vals else float("nan")


def metric_values(metric: str, ks: Sequence[int], best_ranks: np.ndarray,
                  rank_lists: Optional[List[List[int]]] = None) -> Dict[str, float]:
    out = {}
    for k in ks:
        if metric == "map":
            out[f"mAP@{k}"] = map_at(rank_lists or [[int(r)] for r in best_ranks], k)
        else:
            out[f"R@{k}"] = recall_at(best_ranks, k)
    return out


def summarize(metric: str, ks: Sequence[int], best_ranks: np.ndarray, rank_lists: List[List[int]],
              part_ids: np.ndarray, part_names: Sequence[str],
              subset_ranks: Optional[np.ndarray] = None) -> dict:
    """Per-partition, micro (all queries) and macro (mean over partitions) metrics."""
    best_ranks = np.asarray(best_ranks)
    part_ids = np.asarray(part_ids)
    out: dict = {"metric": metric, "ks": list(ks), "partitions": {}, "n_with_targets": int((best_ranks > 0).sum())}
    if out["n_with_targets"] == 0:
        return out
    per_part = []
    for p, name in enumerate(part_names):
        rows = np.where(part_ids == p)[0]
        if not (best_ranks[rows] > 0).any():
            continue
        vals = metric_values(metric, ks, best_ranks[rows], [rank_lists[i] for i in rows])
        vals["n"] = int(len(rows))
        out["partitions"][name] = vals
        per_part.append(vals)
    out["micro"] = metric_values(metric, ks, best_ranks, rank_lists)
    keys = [k for k in out["micro"]]
    out["macro"] = {k: float(np.nanmean([v[k] for v in per_part])) for k in keys}
    if subset_ranks is not None and (np.asarray(subset_ranks) > 0).any():
        out["subset"] = {f"Rs@{k}": recall_at(subset_ranks, k) for k in (1, 2, 3)}
    return out
