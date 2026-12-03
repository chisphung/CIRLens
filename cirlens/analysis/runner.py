"""Compute a results bundle: rankings and probes for one model on one dataset split.

Every probe uses only the model's own ``encode_gallery``, ``encode_reference``
and ``compose``, so it works for any architecture:

* ``drop_text``    the reference image with an empty text ("image alone");
* ``blank_image``  the text with a blank gray reference ("text alone");
* ``shuffle``      the text with its words in random order;
* ``swap``         two attribute words of the same kind trade places;
* ``replace``      one attribute word becomes a contrasting one;
* ``additivity``   pairs of queries (R_a, m_a), (R_b, m_b) are crossed into
                   (R_a, m_b) and (R_b, m_a); the four composed queries form a
                   2x2 design whose interaction share says how far the model
                   is from adding an image part and a text part;
* ``neighbors``    how similar the target is to the top-ranked wrong image and
                   to its nearest gallery image (near-duplicates are likely
                   false negatives);
* ``foils``        scores of named hard negatives, when the dataset has them.
"""
from __future__ import annotations

import datetime as _dt
import os
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from .. import __version__
from ..data.base import CIRDataset, Query
from ..models.base import CIRModel, feats_cat, feats_expand, feats_index, feats_to
from . import metrics as M
from . import textops
from .bundle import write_bundle

PROBES = {
    "drop_text": "reference image with an empty text",
    "blank_image": "text with a blank gray reference image",
    "shuffle": "words of the text in random order",
    "swap": "two attribute words of the same kind swapped",
    "replace": "one attribute word replaced by a contrasting one",
    "additivity": "2x2 crossing of two queries' images and texts",
    "neighbors": "similarity of the target to wrong top results and gallery neighbors",
    "foils": "scores of named hard negatives",
}
DEFAULT_PROBES = tuple(PROBES)
TEXT_PROBES = ("shuffle", "swap", "replace")
NO_RANK = -1


class _Images:
    """torch Dataset over image files; unreadable files become gray images."""

    def __init__(self, paths: Sequence[Path], transform: Callable):
        self.paths = list(paths)
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        from PIL import Image

        ok = True
        try:
            with Image.open(self.paths[i]) as im:
                im.load()
                img = im.copy()
        except Exception:  # missing or corrupt file
            img = Image.new("RGB", (256, 256), (128, 128, 128))
            ok = False
        try:
            x = self.transform(img)
        except Exception:
            x = self.transform(img.convert("RGB"))
        return x, i, ok


def _log_every(n_batches: int) -> int:
    return max(1, n_batches // 10)


def encode_images(model: CIRModel, paths: Sequence[Path], fn: Callable, batch_size: int,
                  num_workers: int, log: Callable, what: str):
    """Run ``fn`` (encode_gallery or encode_reference) over image files."""
    import torch
    from torch.utils.data import DataLoader

    if model.transform is None:
        raise ValueError(f"{type(model).__name__} has no .transform")
    loader = DataLoader(_Images(paths, model.transform), batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, pin_memory=model.device.type == "cuda")
    chunks, missing = [], []
    t0 = time.time()
    every = _log_every(len(loader))
    with torch.inference_mode(), model.autocast():
        for b, (x, idx, ok) in enumerate(loader):
            out = fn(x.to(model.device, non_blocking=True))
            chunks.append(feats_to(out, "cpu", torch.float32))
            missing += idx[~ok].tolist()
            if (b + 1) % every == 0 or b + 1 == len(loader):
                log(f"  {what}: {min((b + 1) * batch_size, len(paths))}/{len(paths)} images "
                    f"({time.time() - t0:.0f}s)")
    return feats_cat(chunks), missing


def _compose(model: CIRModel, feats_for: Callable, texts: Sequence[str], batch_size: int) -> np.ndarray:
    """Composed, L2-normalized queries; ``feats_for(start, end)`` gives reference features."""
    import torch
    import torch.nn.functional as F

    out = []
    with torch.inference_mode(), model.autocast():
        for s in range(0, len(texts), batch_size):
            e = min(s + batch_size, len(texts))
            feats = feats_to(feats_for(s, e), model.device)
            q = model.compose(feats, list(texts[s:e]))
            out.append(F.normalize(q.float(), dim=-1).cpu())
    if not out:
        return np.zeros((0, 0), np.float32)
    return torch.cat(out).numpy()


class _Ranker:
    """Scores queries against their partition's gallery on the model's device."""

    def __init__(self, G: np.ndarray, gallery_idx: List[np.ndarray], device):
        import torch

        self.torch = torch
        self.device = device
        self.G = G
        self.parts = []
        for gi in gallery_idx:
            local = np.full(len(G), -1, dtype=np.int64)
            local[gi] = np.arange(len(gi))
            self.parts.append((torch.from_numpy(G[gi]).to(device), gi, local))

    def scores(self, p: int, Q: np.ndarray):
        Gp = self.parts[p][0]
        return self.torch.from_numpy(np.ascontiguousarray(Q)).to(self.device) @ Gp.T

    def local(self, p: int, global_idx: np.ndarray) -> np.ndarray:
        g = np.asarray(global_idx)
        out = np.full(g.shape, -1, dtype=np.int64)
        ok = g >= 0
        out[ok] = self.parts[p][2][g[ok]]
        return out


def _pad(lists: List[List[int]], fill: int = -1) -> np.ndarray:
    width = max([len(x) for x in lists] + [1])
    out = np.full((len(lists), width), fill, dtype=np.int64)
    for i, x in enumerate(lists):
        out[i, :len(x)] = x
    return out


def _target_stats(torch, S, tgt_local):
    """Rank (1-based) and score of each target column; -1 / nan where absent."""
    c, T = tgt_local.shape
    t = torch.from_numpy(tgt_local).to(S.device)
    ranks = torch.full((c, T), NO_RANK, dtype=torch.long, device=S.device)
    scores = torch.full((c, T), float("nan"), device=S.device)
    for j in range(T):
        valid = t[:, j] >= 0
        if not valid.any():
            continue
        idx = t[:, j].clamp(min=0)
        st = S.gather(1, idx[:, None])
        r = 1 + (S > st).sum(1)
        ranks[:, j] = torch.where(valid, r, ranks[:, j])
        scores[:, j] = torch.where(valid, st[:, 0], scores[:, j])
    return ranks, scores


def _best(torch, ranks, scores):
    big = torch.where(ranks > 0, ranks, torch.full_like(ranks, 2 ** 62))
    j = big.argmin(1)
    best_rank = ranks.gather(1, j[:, None])[:, 0]
    best_score = scores.gather(1, j[:, None])[:, 0]
    return j, best_rank, best_score


def run(dataset: CIRDataset, model: CIRModel, out_dir, *, model_spec: Optional[dict] = None,
        topk: int = 50, batch_size: int = 64, num_workers: int = 4,
        probes: Sequence[str] = DEFAULT_PROBES, seed: int = 0, save_embeddings: bool = True,
        name: Optional[str] = None, max_queries: Optional[int] = None,
        log: Callable[[str], None] = print) -> Path:
    """Rank every query, run the probes and write a bundle to ``out_dir``.

    ``model_spec`` ({"name": ..., "args": {...}}) lets the viewer rebuild the
    model for Grad-CAM and live text edits; without it those features are off.
    """
    import torch

    unknown = set(probes) - set(PROBES)
    if unknown:
        raise ValueError(f"unknown probes {sorted(unknown)}; known: {list(PROBES)}")
    t_start = time.time()
    timings: Dict[str, float] = {}
    queries: List[Query] = list(dataset.queries())
    if max_queries:
        queries = queries[:max_queries]
    parts = dataset.partitions()
    part_names = [p.name for p in parts]
    part_of = {n: i for i, n in enumerate(part_names)}
    log(f"{dataset.name}/{dataset.split}: {len(queries)} queries, "
        f"{len(parts)} partition(s), model {model.name} on {model.device}")

    # -- image table ---------------------------------------------------------
    images: List[str] = []
    index: Dict[str, int] = {}

    def add(img: str) -> int:
        if img not in index:
            index[img] = len(images)
            images.append(img)
        return index[img]

    gallery_idx = [np.array([add(g) for g in p.gallery], dtype=np.int64) for p in parts]
    for q in queries:
        add(q.reference)
        for img in [*q.targets, *q.foils.values(), *(q.group or [])]:
            add(img)
    unknown_parts = {q.partition for q in queries} - set(part_of)
    if unknown_parts:
        raise ValueError(f"queries use unknown partitions {sorted(unknown_parts)}")
    n = len(queries)
    qpart = np.array([part_of[q.partition] for q in queries], dtype=np.int64)
    ref_global = np.array([index[q.reference] for q in queries], dtype=np.int64)
    paths = [dataset.image_path(i) for i in images]

    # -- embeddings ----------------------------------------------------------
    t0 = time.time()
    log(f"encoding {len(images)} images")
    G, missing = encode_images(model, paths, model.encode_gallery, batch_size, num_workers, log, "gallery")
    G = torch.nn.functional.normalize(G.float(), dim=-1).numpy()
    bad = ~np.isfinite(G).all(1) | (np.abs(G).sum(1) < 1e-6)
    if bad.any():
        log(f"  warning: {int(bad.sum())} gallery embedding(s) are zero or not finite, "
            f"e.g. {paths[int(np.where(bad)[0][0])]}")
    if missing:
        log(f"  warning: {len(missing)} image(s) missing or unreadable, e.g. {paths[missing[0]]}")
    ref_list = list(dict.fromkeys(q.reference for q in queries))
    ref_row = {r: i for i, r in enumerate(ref_list)}
    R, _ = encode_images(model, [paths[index[r]] for r in ref_list], model.encode_reference,
                         batch_size, num_workers, log, "references")
    q_ref = np.array([ref_row[q.reference] for q in queries], dtype=np.int64)
    timings["encode_images"] = time.time() - t0

    def ref_feats(rows: np.ndarray):
        return feats_index(R, torch.as_tensor(rows))

    texts = [q.text for q in queries]
    t0 = time.time()
    Q = _compose(model, lambda s, e: ref_feats(q_ref[s:e]), texts, batch_size)
    timings["compose"] = time.time() - t0

    # -- main ranking ----------------------------------------------------------
    t0 = time.time()
    ranker = _Ranker(G, gallery_idx, model.device)
    K = int(min(topk, max(len(g) for g in gallery_idx)))
    A: Dict[str, np.ndarray] = {
        "topk_idx": np.full((n, K), -1, np.int32),
        "topk_score": np.full((n, K), np.nan, np.float32),
        "target_rank": np.full(n, NO_RANK, np.int32),
        "target_score": np.full(n, np.nan, np.float32),
        "best_target_idx": np.full(n, -1, np.int32),
        "best_neg_idx": np.full(n, -1, np.int32),
        "best_neg_score": np.full(n, np.nan, np.float32),
        "margin": np.full(n, np.nan, np.float32),
        "ref_rank": np.full(n, NO_RANK, np.int32),
        "subset_rank": np.full(n, NO_RANK, np.int32),
        "partition": qpart.astype(np.int32),
    }
    rank_lists: List[List[int]] = [[] for _ in range(n)]
    tgt_global = [[index[t] for t in q.targets] for q in queries]
    has_targets = any(tgt_global)

    def excluded_scores(p, rows, S):
        if dataset.exclude_reference:
            loc = torch.from_numpy(ranker.local(p, ref_global[rows])).to(S.device)
            ok = loc >= 0
            if ok.any():
                S[ok.nonzero()[:, 0], loc[ok]] = float("-inf")
        return S

    chunk = 256
    for p in range(len(parts)):
        gi = gallery_idx[p]
        for s in range(0, n, chunk):
            rows = np.where(qpart[s:s + chunk] == p)[0] + s
            if len(rows) == 0:
                continue
            raw = ranker.scores(p, Q[rows])
            # reference rank without exclusion
            ref_loc = torch.from_numpy(ranker.local(p, ref_global[rows])).to(raw.device)
            has_ref = ref_loc >= 0
            if has_ref.any():
                s_ref = raw.gather(1, ref_loc.clamp(min=0)[:, None])
                rr = 1 + (raw > s_ref).sum(1)
                A["ref_rank"][rows] = torch.where(has_ref, rr, torch.full_like(rr, NO_RANK)).cpu().numpy()
            S = excluded_scores(p, rows, raw.clone())
            vals, idx = S.topk(K, dim=1)
            A["topk_idx"][rows] = gi[idx.cpu().numpy()]
            A["topk_score"][rows] = vals.cpu().numpy()
            if not has_targets:
                continue
            tl = _pad([ranker.local(p, np.array(tgt_global[i], dtype=np.int64)).tolist() for i in rows])
            ranks, scores = _target_stats(torch, S, tl)
            j, best_rank, best_score = _best(torch, ranks, scores)
            A["target_rank"][rows] = best_rank.cpu().numpy()
            A["target_score"][rows] = best_score.cpu().numpy()
            jn = j.cpu().numpy()
            ranks_np = ranks.cpu().numpy()
            for r_i, i in enumerate(rows):
                rank_lists[i] = [int(x) for x in ranks_np[r_i] if x > 0]
                if tgt_global[i]:
                    A["best_target_idx"][i] = tgt_global[i][jn[r_i]]
            # best wrong answer
            Sn = S.clone()
            tt = torch.from_numpy(tl).to(S.device)
            for c in range(tl.shape[1]):
                ok = tt[:, c] >= 0
                if ok.any():
                    Sn[ok.nonzero()[:, 0], tt[ok, c]] = float("-inf")
            nv, ni = Sn.max(1)
            A["best_neg_score"][rows] = nv.cpu().numpy()
            A["best_neg_idx"][rows] = gi[ni.cpu().numpy()]
            A["margin"][rows] = (best_score - nv).cpu().numpy()
            # Recall_subset: rank among the other members of the query's group
            groups = [queries[i].group for i in rows]
            if any(groups):
                ml = _pad([ranker.local(p, np.array([index[m] for m in (g or [])], dtype=np.int64)).tolist()
                           for g in groups])
                mt = torch.from_numpy(ml).to(S.device)
                ms = S.gather(1, mt.clamp(min=0))
                ms = torch.where(mt >= 0, ms, torch.full_like(ms, float("-inf")))
                sr = 1 + (ms > best_score[:, None]).sum(1)
                in_group = torch.tensor([bool(g) for g in groups], device=S.device) & (best_rank > 0)
                A["subset_rank"][rows] = torch.where(in_group, sr, torch.full_like(sr, NO_RANK)).cpu().numpy()
    timings["rank"] = time.time() - t0

    def target_ranks_for(rows: np.ndarray, Qv: np.ndarray):
        """Best target rank and score for a variant of the queries in ``rows``."""
        out_r = np.full(len(rows), NO_RANK, np.int32)
        out_s = np.full(len(rows), np.nan, np.float32)
        for p in range(len(parts)):
            sel = np.where(qpart[rows] == p)[0]
            for s in range(0, len(sel), chunk):
                sub = sel[s:s + chunk]
                if len(sub) == 0:
                    continue
                S = excluded_scores(p, rows[sub], ranker.scores(p, Qv[sub]))
                tl = _pad([ranker.local(p, np.array(tgt_global[i], dtype=np.int64)).tolist() for i in rows[sub]])
                ranks, scores = _target_stats(torch, S, tl)
                _, br, bs = _best(torch, ranks, scores)
                out_r[sub] = br.cpu().numpy()
                out_s[sub] = bs.cpu().numpy()
        return out_r, out_s

    # -- probes ----------------------------------------------------------------
    probe_texts: List[Dict] = [{} for _ in range(n)]
    ran: List[str] = []
    all_rows = np.arange(n)
    if has_targets and "drop_text" in probes:
        t0 = time.time()
        Qv = _compose(model, lambda s, e: ref_feats(q_ref[s:e]), [""] * n, batch_size)
        A["probe_drop_text_rank"], A["probe_drop_text_score"] = target_ranks_for(all_rows, Qv)
        ran.append("drop_text")
        timings["drop_text"] = time.time() - t0
    if has_targets and "blank_image" in probes:
        t0 = time.time()
        from PIL import Image

        blank = model.transform(Image.new("RGB", (512, 512), (124, 116, 104)))[None]
        with torch.inference_mode(), model.autocast():
            bf = feats_to(model.encode_reference(blank.to(model.device)), "cpu", torch.float32)
        Qv = _compose(model, lambda s, e: feats_expand(bf, e - s), texts, batch_size)
        A["probe_blank_image_rank"], A["probe_blank_image_score"] = target_ranks_for(all_rows, Qv)
        ran.append("blank_image")
        timings["blank_image"] = time.time() - t0
    for probe in TEXT_PROBES:
        if not has_targets or probe not in probes:
            continue
        t0 = time.time()
        rows, vtexts = [], []
        for i, q in enumerate(queries):
            if probe == "shuffle":
                new = textops.shuffle_words(q.text, key=q.id, seed=seed)
                words = None
            else:
                res = textops.swap_attributes(q.text) if probe == "swap" else textops.replace_attribute(q.text)
                new, words = (res if res else (None, None))
            if new is None or not tgt_global[i]:
                continue
            rows.append(i)
            vtexts.append(new)
            probe_texts[i][probe] = new
            if words:
                probe_texts[i][probe + "_words"] = list(words)
        r = np.full(n, NO_RANK, np.int32)
        sc = np.full(n, np.nan, np.float32)
        if rows:
            rows_a = np.array(rows, dtype=np.int64)
            Qv = _compose(model, lambda s, e: ref_feats(q_ref[rows_a[s:e]]), vtexts, batch_size)
            r[rows_a], sc[rows_a] = target_ranks_for(rows_a, Qv)
        A[f"probe_{probe}_rank"], A[f"probe_{probe}_score"] = r, sc
        ran.append(probe)
        timings[probe] = time.time() - t0
        log(f"  probe {probe}: {len(rows)} eligible queries")
    rng = np.random.default_rng(seed)
    pairs = []
    for p in range(len(parts)):
        members = rng.permutation(np.where(qpart == p)[0])
        pairs += members[: len(members) // 2 * 2].reshape(-1, 2).tolist()
    if "additivity" in probes and pairs:
        t0 = time.time()
        pairs_a = np.array(pairs, dtype=np.int64).reshape(-1, 2)
        a, b = pairs_a[:, 0], pairs_a[:, 1]
        f_ab = _compose(model, lambda s, e: ref_feats(q_ref[a[s:e]]), [texts[i] for i in b], batch_size)
        f_ba = _compose(model, lambda s, e: ref_feats(q_ref[b[s:e]]), [texts[i] for i in a], batch_size)
        f_aa, f_bb = Q[a], Q[b]
        mean = (f_aa + f_ab + f_ba + f_bb) / 4
        row_a, row_b = (f_aa + f_ab) / 2, (f_ba + f_bb) / 2
        col_a, col_b = (f_aa + f_ba) / 2, (f_ab + f_bb) / 2
        sq = lambda x: (x ** 2).sum(1)  # noqa: E731
        ss_ref = 2 * (sq(row_a - mean) + sq(row_b - mean))
        ss_txt = 2 * (sq(col_a - mean) + sq(col_b - mean))
        ss_int = sq(f_aa - f_ab - f_ba + f_bb) / 4
        ss_tot = sq(f_aa - mean) + sq(f_ab - mean) + sq(f_ba - mean) + sq(f_bb - mean)
        partner = np.full(n, -1, np.int32)
        share = {k: np.full(n, np.nan, np.float32) for k in ("ref", "text", "int")}
        with np.errstate(invalid="ignore", divide="ignore"):
            for name_, ss in (("ref", ss_ref), ("text", ss_txt), ("int", ss_int)):
                v = np.where(ss_tot > 1e-12, ss / ss_tot, np.nan)
                share[name_][a] = v
                share[name_][b] = v
        partner[a], partner[b] = b, a
        A["add_partner"] = partner
        A["add_share_ref"], A["add_share_text"], A["add_share_int"] = share["ref"], share["text"], share["int"]
        ran.append("additivity")
        timings["additivity"] = time.time() - t0
    if has_targets and "neighbors" in probes:
        t0 = time.time()
        nn_sim = np.full(n, np.nan, np.float32)
        nn_idx = np.full(n, -1, np.int32)
        top1_sim = np.full(n, np.nan, np.float32)
        for p in range(len(parts)):
            Gp, gi, _ = ranker.parts[p]
            rows = np.where((qpart == p) & (A["best_target_idx"] >= 0))[0]
            for s in range(0, len(rows), chunk):
                sub = rows[s:s + chunk]
                bt = A["best_target_idx"][sub].astype(np.int64)
                T = torch.from_numpy(G[bt]).to(model.device)
                sims = T @ Gp.T
                loc = torch.from_numpy(ranker.local(p, bt)).to(sims.device)
                ok = loc >= 0
                if ok.any():
                    sims[ok.nonzero()[:, 0], loc[ok]] = float("-inf")
                v, ix = sims.max(1)
                nn_sim[sub] = v.cpu().numpy()
                nn_idx[sub] = gi[ix.cpu().numpy()]
                top1 = A["topk_idx"][sub, 0].astype(np.int64)
                sim1 = (G[top1] * G[bt]).sum(1)
                wrong = np.array([top1[k] not in tgt_global[i] for k, i in enumerate(sub)])
                top1_sim[sub] = np.where(wrong, sim1, np.nan)
        A["target_nn_sim"], A["target_nn_idx"], A["top1_target_sim"] = nn_sim, nn_idx, top1_sim
        ran.append("neighbors")
        timings["neighbors"] = time.time() - t0
    foil_names = sorted({k for q in queries for k in q.foils})
    if foil_names and "foils" in probes:
        for fname in foil_names:
            sc = np.full(n, np.nan, np.float32)
            for i, q in enumerate(queries):
                if fname in q.foils:
                    sc[i] = float(Q[i] @ G[index[q.foils[fname]]])
            A[f"foil_{fname}_score"] = sc
        ran.append("foils")

    # -- write -------------------------------------------------------------------
    summary = M.summarize(dataset.metric, list(dataset.ks), A["target_rank"], rank_lists, qpart,
                          part_names, A["subset_rank"] if (A["subset_rank"] > 0).any() else None)
    root = Path(dataset.root)
    image_rows = []
    for img, path in zip(images, paths):
        try:
            rel = Path(os.path.relpath(Path(path).resolve(), root)).as_posix()
        except ValueError:  # another drive on Windows
            rel = str(path)
        image_rows.append({"id": img, "path": rel})
    qrows = []
    for i, q in enumerate(queries):
        d = q.to_dict()
        d["target_ranks"] = rank_lists[i]
        if probe_texts[i]:
            d["probe_texts"] = probe_texts[i]
        qrows.append(d)
    spec = model_spec or {"name": model.name, "args": None}
    meta = {
        "name": name or f"{dataset.name}-{dataset.split}-{spec['name']}",
        "created": _dt.datetime.now().isoformat(timespec="seconds"),
        "cirlens_version": __version__,
        "dataset": dataset.describe(),
        "model": {"name": spec["name"], "args": spec.get("args"), "info": model.describe()},
        "n_queries": n,
        "n_images": len(images),
        "embedding_dim": int(G.shape[1]),
        "topk": K,
        "partitions": [{"name": nm, "size": int(len(g))} for nm, g in zip(part_names, gallery_idx)],
        "probes": ran,
        "foils": foil_names,
        "has_targets": bool(has_targets),
        "missing_images": len(missing),
        "seed": seed,
        "metrics": summary,
        "timings": {k: round(v, 2) for k, v in timings.items()},
    }
    meta["timings"]["total"] = round(time.time() - t_start, 2)
    embeddings = None
    if save_embeddings:
        embeddings = {"gallery": G.astype(np.float16), "queries": Q.astype(np.float16)}
    out = write_bundle(out_dir, meta, image_rows,
                       {"names": part_names, "gallery": [g.tolist() for g in gallery_idx]},
                       qrows, A, embeddings)
    log(f"wrote {out} in {time.time() - t_start:.0f}s")
    _print_summary(summary, log)
    return out


def _print_summary(summary: dict, log: Callable) -> None:
    if "macro" not in summary:
        log("no targets: metrics skipped")
        return
    parts = summary["partitions"]
    if len(parts) > 1:
        for name, vals in parts.items():
            log(f"  {name:>12}: " + "  ".join(f"{k} {v:.2f}" for k, v in vals.items() if k != "n"))
    log("  " + ("average" if len(parts) > 1 else "all").rjust(12) + ": "
        + "  ".join(f"{k} {v:.2f}" for k, v in summary["macro"].items()))
    if "subset" in summary:
        log("  " + "subset".rjust(12) + ": " + "  ".join(f"{k} {v:.2f}" for k, v in summary["subset"].items()))
