"""Summaries of a results bundle, computed on request (all numpy, no torch).

Every function takes the bundle's per-query arrays ``A`` and returns plain
JSON-ready values, so the viewer can change K or a threshold without
recomputing anything on the GPU.
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Dict, List, Optional, Sequence

import numpy as np

MODALITY_LABELS = {
    "needs_both": "needs image and text",
    "text_alone": "text alone suffices",
    "image_alone": "image alone suffices",
    "either_alone": "either alone suffices",
    "miss_ablation_hits": "missed, but one input alone hits",
    "miss": "missed",
}
EDIT_PROBES = {
    "shuffle": "words shuffled",
    "swap": "attribute words swapped",
    "replace": "attribute word replaced",
}


def hits(rank: np.ndarray, k: int) -> np.ndarray:
    rank = np.asarray(rank)
    return (rank > 0) & (rank <= k)


def _f(x) -> Optional[float]:
    x = float(x)
    return None if math.isnan(x) or math.isinf(x) else x


def modality(A: Dict[str, np.ndarray], k: int) -> Optional[np.ndarray]:
    """Category of each query from the drop_text / blank_image probes (None if absent)."""
    if "probe_drop_text_rank" not in A or "probe_blank_image_rank" not in A:
        return None
    composed = hits(A["target_rank"], k)
    img = hits(A["probe_drop_text_rank"], k)
    txt = hits(A["probe_blank_image_rank"], k)
    has = A["target_rank"] > 0
    cat = np.full(len(composed), "", dtype=object)
    cat[composed & img & txt] = "either_alone"
    cat[composed & txt & ~img] = "text_alone"
    cat[composed & img & ~txt] = "image_alone"
    cat[composed & ~img & ~txt] = "needs_both"
    cat[~composed & (img | txt)] = "miss_ablation_hits"
    cat[~composed & ~img & ~txt] = "miss"
    cat[~has] = ""
    return cat


def modality_summary(A, k: int) -> Optional[dict]:
    cat = modality(A, k)
    if cat is None:
        return None
    valid = cat != ""
    n = int(valid.sum())
    counts = {key: int((cat == key).sum()) for key in MODALITY_LABELS}
    return {"k": k, "n": n, "counts": counts, "labels": MODALITY_LABELS,
            "text_alone_recall": _f(100 * hits(A["probe_blank_image_rank"], k)[valid].mean()) if n else None,
            "image_alone_recall": _f(100 * hits(A["probe_drop_text_rank"], k)[valid].mean()) if n else None}


def edit_insensitive(A, probe: str) -> Optional[np.ndarray]:
    """The edit did not push the target down (rank after <= rank before)."""
    key = f"probe_{probe}_rank"
    if key not in A:
        return None
    r = A[key]
    return (r > 0) & (A["target_rank"] > 0) & (r <= A["target_rank"])


def edit_summary(A, k: int) -> List[dict]:
    out = []
    for probe, label in EDIT_PROBES.items():
        key = f"probe_{probe}_rank"
        if key not in A:
            continue
        r, t = A[key], A["target_rank"]
        elig = (r > 0) & (t > 0)
        n = int(elig.sum())
        row = {"probe": probe, "label": label, "eligible": n}
        if n:
            hit = hits(t, k) & elig
            kept = hits(r, k) & hit
            delta = np.log2(r[elig].astype(float)) - np.log2(t[elig].astype(float))
            ds = A[f"probe_{probe}_score"][elig] - A["target_score"][elig]
            row.update({
                "hits": int(hit.sum()),
                "hits_kept": int(kept.sum()),
                "kept_frac": _f(kept.sum() / hit.sum()) if hit.sum() else None,
                "not_lowered_frac": _f(np.mean(r[elig] <= t[elig])),
                "median_log2_rank_change": _f(np.median(delta)),
                "median_score_change": _f(np.median(ds)),
            })
        out.append(row)
    return out


def histogram(values: np.ndarray, lo: float, hi: float, bins: int = 30) -> dict:
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    counts, edges = np.histogram(np.clip(v, lo, hi), bins=bins, range=(lo, hi))
    return {"edges": [float(e) for e in edges], "counts": counts.tolist(), "n": int(len(v))}


def additivity_summary(A) -> Optional[dict]:
    if "add_share_int" not in A:
        return None
    s = A["add_share_int"]
    ok = np.isfinite(s)
    if not ok.any():
        return None
    hi = float(min(1.0, max(0.01, np.percentile(s[ok], 99) * 1.25)))
    return {
        "n_pairs": int(ok.sum() // 2),
        "interaction_mean": _f(s[ok].mean()),
        "interaction_median": _f(np.median(s[ok])),
        "reference_mean": _f(np.nanmean(A["add_share_ref"])),
        "text_mean": _f(np.nanmean(A["add_share_text"])),
        "hist": histogram(s, 0.0, hi, 25),
    }


def margin_summary(A, tau: float) -> Optional[dict]:
    m = A.get("margin")
    if m is None or not np.isfinite(m).any():
        return None
    ok = np.isfinite(m)
    lo, hi = np.percentile(m[ok], [1, 99])
    span = max(abs(lo), abs(hi), tau * 3)
    return {"tau": tau, "n": int(ok.sum()), "tie_frac": _f(np.mean(np.abs(m[ok]) < tau)),
            "won_frac": _f(np.mean(m[ok] > 0)), "hist": histogram(m, -span, span, 40)}


def reference_summary(A, exclude_reference: bool) -> Optional[dict]:
    r = A.get("ref_rank")
    if r is None or not (r > 0).any():
        return None
    ok = r > 0
    return {"n": int(ok.sum()), "top1_frac": _f(np.mean(r[ok] == 1)),
            "top10_frac": _f(np.mean(r[ok] <= 10)), "excluded": bool(exclude_reference)}


def neighbor_summary(A, dup: float) -> Optional[dict]:
    if "target_nn_sim" not in A:
        return None
    t1, nn = A["top1_target_sim"], A["target_nn_sim"]
    return {"threshold": dup,
            "top1_near_duplicate": int(np.sum(t1 >= dup)),
            "target_has_near_duplicate": int(np.sum(nn >= dup)),
            "n_wrong_top1": int(np.isfinite(t1).sum()),
            "hist_top1": histogram(t1, 0.5, 1.0, 25),
            "hist_nn": histogram(nn, 0.5, 1.0, 25)}


def foil_summary(A, foils: Sequence[str]) -> List[dict]:
    out = []
    for f in foils:
        s = A.get(f"foil_{f}_score")
        if s is None:
            continue
        ok = np.isfinite(s) & np.isfinite(A["target_score"])
        if not ok.any():
            continue
        out.append({"foil": f, "n": int(ok.sum()),
                    "beats_target_frac": _f(np.mean(s[ok] > A["target_score"][ok])),
                    "median_gap": _f(np.median(A["target_score"][ok] - s[ok]))})
    return out


def flags(A, tau: float, dup: float, foils: Sequence[str] = ()) -> Dict[str, np.ndarray]:
    """Boolean per-query flags used as filters."""
    n = len(A["target_rank"])
    out: Dict[str, np.ndarray] = {}
    m = A.get("margin")
    if m is not None:
        out["tie"] = np.isfinite(m) & (np.abs(m) < tau)
    if "ref_rank" in A:
        out["reference_first"] = A["ref_rank"] == 1
    if "top1_target_sim" in A:
        out["top1_near_duplicate"] = A["top1_target_sim"] >= dup
        out["target_near_duplicate"] = A["target_nn_sim"] >= dup
    for probe in EDIT_PROBES:
        ins = edit_insensitive(A, probe)
        if ins is not None:
            out[f"{probe}_insensitive"] = ins
    beats = np.zeros(n, bool)
    for f in foils:
        s = A.get(f"foil_{f}_score")
        if s is not None:
            b = np.isfinite(s) & (s > A["target_score"])
            out[f"foil_{f}_wins"] = b
            beats |= b
    if foils:
        out["any_foil_wins"] = beats
    return out


def slice_table(A, tags: List[List[str]], ks: Sequence[int], min_n: int = 10) -> List[dict]:
    """Recall at each K for every tag with at least ``min_n`` queries."""
    has = A["target_rank"] > 0
    members: Dict[str, List[int]] = defaultdict(list)
    for i, ts in enumerate(tags):
        if has[i]:
            for t in ts:
                members[t].append(i)
    overall = {k: hits(A["target_rank"], k)[has].mean() * 100 if has.any() else float("nan") for k in ks}
    rows = []
    for tag, idx in members.items():
        if len(idx) < min_n:
            continue
        idx_a = np.array(idx)
        r = A["target_rank"][idx_a]
        row = {"tag": tag, "n": len(idx), "median_rank": _f(np.median(r))}
        for k in ks:
            v = hits(r, k).mean() * 100
            row[f"R@{k}"] = _f(v)
            row[f"gap@{k}"] = _f(v - overall[k])
        rows.append(row)
    return rows


def agreement(rank_a: np.ndarray, rank_b: np.ndarray, k: int) -> dict:
    ha, hb = hits(rank_a, k), hits(rank_b, k)
    valid = (rank_a > 0) & (rank_b > 0)
    ha, hb = ha[valid], hb[valid]
    n = int(valid.sum())
    both, a_only = int((ha & hb).sum()), int((ha & ~hb).sum())
    b_only, neither = int((~ha & hb).sum()), int((~ha & ~hb).sum())
    po = (both + neither) / n if n else float("nan")
    pa, pb = (ha.mean(), hb.mean()) if n else (float("nan"), float("nan"))
    pe = pa * pb + (1 - pa) * (1 - pb)
    kappa = (po - pe) / (1 - pe) if n and pe < 1 else float("nan")
    return {"k": k, "n": n, "both": both, "a_only": a_only, "b_only": b_only, "neither": neither,
            "kappa": _f(kappa)}
