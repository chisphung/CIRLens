"""The viewer: a FastAPI app serving a JSON API and a static single-page front end."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from ..analysis import stats, textops
from ..analysis.runner import PROBES
from . import imaging
from .live import LiveModels
from .store import Reviews, Run, RunStore

STATIC = Path(__file__).parent / "static"


def _f(x):
    if x is None:
        return None
    x = float(x)
    return None if math.isnan(x) or math.isinf(x) else x


def _i(x) -> int:
    return int(x)


def create_app(run_dirs: List[str], data_roots: Optional[Dict[str, str]] = None,
               plugins: Optional[List[str]] = None, allow_models: bool = True,
               device: Optional[str] = None, reviews_path: Optional[str] = None):
    from fastapi import Body, FastAPI, HTTPException, Query
    from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, Response
    from fastapi.staticfiles import StaticFiles

    from .. import __version__

    store = RunStore(run_dirs, data_roots)
    first = Path(run_dirs[0]).expanduser() if run_dirs else Path(".")
    base = first if first.is_dir() else first.parent
    reviews = Reviews(Path(reviews_path) if reviews_path else base / ".cirlens" / "reviews.jsonl")
    live = LiveModels(plugins=plugins, device=device, allow=allow_models)
    app = FastAPI(title="CIRLens", version=__version__, docs_url="/api/docs", redoc_url=None)
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    def get_run(rid: str) -> Run:
        try:
            return store.get(rid)
        except KeyError:
            raise HTTPException(404, f"no run {rid!r}") from None

    def get_query(run: Run, qid: str) -> int:
        i = run.qindex.get(qid)
        if i is None:
            raise HTTPException(404, f"no query {qid!r} in {run.id}")
        return i

    def default_k(run: Run) -> int:
        ks = run.meta["dataset"]["ks"]
        return 10 if 10 in ks else ks[len(ks) // 2]

    # -- pages -----------------------------------------------------------------
    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/api/runs")
    def list_runs():
        store.refresh()
        rows = [r.summary_row() for r in store.runs.values()]
        rows.sort(key=lambda r: (r["group"], r["name"]))
        return {"runs": rows, "version": __version__}

    # -- run overview ------------------------------------------------------------
    @app.get("/api/run/{rid}/summary")
    def summary(rid: str, k: Optional[int] = None, tau: float = 0.01, dup: float = 0.95):
        run = get_run(rid)
        A = run.A
        k = k or default_k(run)
        foils = run.meta.get("foils", [])
        fl = stats.flags(A, tau, dup, foils)
        n_valid = int((A["target_rank"] > 0).sum())
        min_n = max(20, n_valid // 100)
        slices = stats.slice_table(A, run.tags, [k], min_n=min_n)
        slices.sort(key=lambda r: (r[f"gap@{k}"] if r[f"gap@{k}"] is not None else 0))
        return {
            "id": run.id,
            "name": run.meta.get("name"),
            "group": run.group_key,
            "dataset": run.meta["dataset"],
            "model": run.meta["model"],
            "n_queries": run.meta["n_queries"],
            "n_images": run.meta["n_images"],
            "partitions": run.meta["partitions"],
            "metrics": run.meta.get("metrics", {}),
            "probes": run.meta.get("probes", []),
            "probe_descriptions": PROBES,
            "foils": foils,
            "k": k,
            "ks": run.meta["dataset"]["ks"],
            "modality": stats.modality_summary(A, k),
            "edits": stats.edit_summary(A, k),
            "additivity": stats.additivity_summary(A),
            "margins": stats.margin_summary(A, tau),
            "reference": stats.reference_summary(A, run.meta["dataset"].get("exclude_reference", False)),
            "neighbors": stats.neighbor_summary(A, dup),
            "foil_stats": stats.foil_summary(A, foils),
            "flags": {name: int(v.sum()) for name, v in fl.items()},
            "weak_slices": slices[:8],
            "siblings": [{"id": r.id, "name": r.meta.get("name")} for r in store.siblings(run) if r.id != run.id],
            "live": live.status(run),
            "images_found": run.has_images(),
            "data_root": str(run.data_root),
            "missing_images": run.meta.get("missing_images", 0),
        }

    @app.get("/api/run/{rid}/facets")
    def facets(rid: str, tau: float = 0.01, dup: float = 0.95):
        """Filter options for the query browser."""
        run = get_run(rid)
        counts: Dict[str, int] = {}
        for ts in run.tags:
            for t in ts:
                counts[t] = counts.get(t, 0) + 1
        fl = stats.flags(run.A, tau, dup, run.meta.get("foils", []))
        return {
            "id": run.id, "name": run.meta.get("name"), "group": run.group_key,
            "ks": run.meta["dataset"]["ks"], "k": default_k(run),
            "tags": sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])),
            "flags": {name: int(v.sum()) for name, v in fl.items()},
            "partitions": run.part_names,
            "modality": stats.MODALITY_LABELS if stats.modality(run.A, 1) is not None else None,
            "edits": [p for p in stats.EDIT_PROBES if f"probe_{p}_rank" in run.A],
            "has_margin": "margin" in run.A, "has_additivity": "add_share_int" in run.A,
            "has_neighbors": "top1_target_sim" in run.A,
            "siblings": [{"id": r.id, "name": r.meta.get("name")} for r in store.siblings(run) if r.id != run.id],
        }

    @app.get("/api/run/{rid}/slices")
    def slices(rid: str, min_n: int = 10):
        run = get_run(rid)
        ks = run.meta["dataset"]["ks"]
        rows = stats.slice_table(run.A, run.tags, ks, min_n=min_n)
        has = run.A["target_rank"] > 0
        overall = {f"R@{k}": _f(stats.hits(run.A["target_rank"], k)[has].mean() * 100) if has.any() else None
                   for k in ks}
        return {"ks": ks, "overall": overall, "n": int(has.sum()), "rows": rows,
                "descriptions": {f"text:{k}": v for k, v in textops.TAG_DESCRIPTIONS.items()}}

    # -- query lists ----------------------------------------------------------------
    def filtered(run: Run, k: int, outcome: str, modality: str, tag: str, flag: str, partition: str,
                 review: str, q: str, sort: str, tau: float, dup: float, vs: str, agree: str) -> np.ndarray:
        A = run.A
        n = len(run.queries)
        keep = np.ones(n, bool)
        rank = A["target_rank"]
        if outcome == "hit1":
            keep &= stats.hits(rank, 1)
        elif outcome == "hitk":
            keep &= stats.hits(rank, k)
        elif outcome == "miss":
            keep &= (rank > 0) & ~stats.hits(rank, k)
        if modality:
            cat = stats.modality(A, k)
            if cat is not None:
                keep &= cat == modality
        if tag:
            keep &= np.array([tag in ts for ts in run.tags])
        if flag:
            fl = stats.flags(A, tau, dup, run.meta.get("foils", []))
            if flag in fl:
                keep &= fl[flag]
            else:
                keep &= False
        if partition:
            names = run.part_names
            keep &= A["partition"] == (names.index(partition) if partition in names else -1)
        if review:
            labels = [((reviews.get(run, qq["id"]) or {}).get("label") or "none") for qq in run.queries]
            keep &= np.array([lab == review if review != "any" else lab != "none" for lab in labels])
        if q:
            ql = q.lower()
            keep &= np.array([ql in t or ql == qq["id"].lower() for t, qq in zip(run.text_lower, run.queries)])
        if agree:
            others = [store.get(vs)] if vs else [r.ensure() for r in store.siblings(run) if r.id != run.id]
            mine = stats.hits(rank, k)
            other_hits = []
            for o in others:
                if o.group_key != run.group_key:
                    raise HTTPException(400, "runs rank different queries")
                rows = np.array([o.qindex.get(qq["id"], -1) for qq in run.queries])
                orank = np.where(rows >= 0, o.A["target_rank"][np.maximum(rows, 0)], -1)
                other_hits.append(stats.hits(orank, k))
            if agree == "a_only" and other_hits:
                keep &= mine & ~other_hits[0]
            elif agree == "b_only" and other_hits:
                keep &= ~mine & other_hits[0] & (rank > 0)
            elif agree == "both" and other_hits:
                keep &= mine & other_hits[0]
            elif agree == "neither" and other_hits:
                keep &= ~mine & ~other_hits[0] & (rank > 0)
            elif agree == "all_miss":
                miss = (rank > 0) & ~mine
                for h in other_hits:
                    miss &= ~h
                keep &= miss
        idx = np.where(keep)[0]
        key = None
        if sort == "rank_desc":
            key = -rank[idx].astype(float)
        elif sort == "rank_asc":
            key = np.where(rank[idx] > 0, rank[idx], 1e12).astype(float)
        elif sort in ("margin_asc", "margin_desc") and "margin" in A:
            m = np.nan_to_num(A["margin"][idx], nan=1e9 if sort == "margin_asc" else -1e9)
            key = m if sort == "margin_asc" else -m
        elif sort == "tie":
            key = np.nan_to_num(np.abs(A["margin"][idx]), nan=1e9)
        elif sort.startswith("interaction") and "add_share_int" in A:
            s = np.nan_to_num(A["add_share_int"][idx], nan=-1 if sort.endswith("desc") else 2)
            key = -s if sort.endswith("desc") else s
        elif sort.startswith("edit_"):
            probe = sort[5:]
            r = A.get(f"probe_{probe}_rank")
            if r is not None:
                d = np.where((r[idx] > 0) & (rank[idx] > 0),
                             np.log2(np.maximum(r[idx], 1)) - np.log2(np.maximum(rank[idx], 1)), 1e9)
                key = d
        elif sort == "dup" and "top1_target_sim" in A:
            key = -np.nan_to_num(A["top1_target_sim"][idx], nan=-1)
        if key is not None:
            idx = idx[np.argsort(key, kind="stable")]
        return idx

    @app.get("/api/run/{rid}/queries")
    def queries(rid: str, k: Optional[int] = None, outcome: str = "", modality: str = "", tag: str = "",
                flag: str = "", partition: str = "", review: str = "", q: str = "", sort: str = "",
                tau: float = 0.01, dup: float = 0.95, vs: str = "", agree: str = "",
                offset: int = 0, limit: int = Query(48, le=500), ids_only: bool = False):
        run = get_run(rid)
        k = k or default_k(run)
        idx = filtered(run, k, outcome, modality, tag, flag, partition, review, q, sort, tau, dup, vs, agree)
        if ids_only:
            return {"total": int(len(idx)), "ids": [run.queries[i]["id"] for i in idx]}
        A = run.A
        items = []
        for i in idx[offset:offset + limit]:
            qq = run.queries[i]
            tgt = int(A["best_target_idx"][i])
            if tgt < 0 and qq.get("targets"):
                tgt = run.image_index.get(qq["targets"][0], -1)
            targets = {run.image_index[t] for t in qq.get("targets", []) if t in run.image_index}
            review_mark = reviews.get(run, qq["id"])
            items.append({
                "i": int(i), "id": qq["id"], "text": qq["text"],
                "ref": run.image_index[qq["reference"]], "target": tgt,
                "rank": _i(A["target_rank"][i]), "margin": _f(A["margin"][i]) if "margin" in A else None,
                "top": [[int(t), int(t) in targets] for t in A["topk_idx"][i, :5] if t >= 0],
                "partition": run.part_names[int(A["partition"][i])],
                "review": review_mark["label"] if review_mark else None,
            })
        return {"total": int(len(idx)), "offset": offset, "k": k, "items": items}

    # -- one query ---------------------------------------------------------------------
    @app.get("/api/run/{rid}/query")
    def query_detail(rid: str, qid: str, k: Optional[int] = None, dup: float = 0.95):
        run = get_run(rid)
        i = get_query(run, qid)
        A = run.A
        qq = run.queries[i]
        k = k or default_k(run)
        targets = [run.image_index[t] for t in qq.get("targets", []) if t in run.image_index]
        tset = set(targets)
        G = run.bundle.embeddings["gallery"] if run.bundle.has_embeddings else None
        best_t = int(A["best_target_idx"][i])
        sims = None
        if G is not None and best_t >= 0:
            sims = G[A["topk_idx"][i]].astype(np.float32) @ G[best_t].astype(np.float32)
        top = []
        for j, (t, s) in enumerate(zip(A["topk_idx"][i], A["topk_score"][i])):
            if t < 0:
                continue
            top.append({"rank": j + 1, "idx": int(t), "id": run.images[t]["id"], "score": _f(s),
                        "is_target": int(t) in tset,
                        "sim_to_target": _f(sims[j]) if sims is not None else None})
        tinfo = []
        part = int(A["partition"][i])
        qv = run.bundle.embeddings["queries"][i].astype(np.float32) if G is not None else None
        rank_list = qq.get("target_ranks", [])
        for t in targets:
            score = _f(G[t].astype(np.float32) @ qv) if qv is not None else None
            tinfo.append({"idx": t, "id": run.images[t]["id"], "score": score})
        if rank_list and len(rank_list) == len(tinfo):
            for t, r in zip(tinfo, rank_list):
                t["rank"] = r
        elif tinfo:
            for t in tinfo:
                if t["idx"] == best_t:
                    t["rank"] = _i(A["target_rank"][i])
        probes = []
        pt = qq.get("probe_texts", {})
        labels = {"drop_text": "image alone (empty text)", "blank_image": "text alone (blank image)",
                  "shuffle": "words shuffled", "swap": "attribute words swapped",
                  "replace": "attribute word replaced"}
        for name, label in labels.items():
            key = f"probe_{name}_rank"
            if key not in A or A[key][i] <= 0:
                continue
            text = {"drop_text": "", "blank_image": qq["text"]}.get(name, pt.get(name))
            probes.append({"probe": name, "label": label, "text": text, "words": pt.get(f"{name}_words"),
                           "rank": _i(A[key][i]), "score": _f(A[f"probe_{name}_score"][i])})
        add = None
        if "add_share_int" in A and A["add_partner"][i] >= 0:
            p = int(A["add_partner"][i])
            add = {"partner": run.queries[p]["id"], "partner_text": run.queries[p]["text"],
                   "partner_ref": run.image_index[run.queries[p]["reference"]],
                   "share_int": _f(A["add_share_int"][i]), "share_ref": _f(A["add_share_ref"][i]),
                   "share_text": _f(A["add_share_text"][i])}
        neighbors = None
        if "target_nn_sim" in A and A["target_nn_idx"][i] >= 0:
            nn = int(A["target_nn_idx"][i])
            neighbors = {"idx": nn, "id": run.images[nn]["id"], "sim": _f(A["target_nn_sim"][i]),
                         "top1_sim": _f(A["top1_target_sim"][i])}
        foils = []
        for f in run.meta.get("foils", []):
            if f in qq.get("foils", {}):
                fi = run.image_index[qq["foils"][f]]
                sc = A[f"foil_{f}_score"][i]
                foils.append({"name": f, "idx": fi, "score": _f(sc),
                              "beats_target": bool(np.isfinite(sc) and sc > A["target_score"][i])})
        group = [run.image_index[m] for m in qq.get("group", []) if m in run.image_index]
        others = []
        for o in store.siblings(run):
            o.ensure()
            j = o.qindex.get(qid)
            if j is not None:
                others.append({"id": o.id, "name": o.meta.get("name"), "rank": _i(o.A["target_rank"][j]),
                               "self": o.id == run.id})
        cat = stats.modality(A, k)
        return {
            "run": {"id": run.id, "name": run.meta.get("name"), "group": run.group_key},
            "i": i, "id": qq["id"], "text": qq["text"], "meta": qq.get("meta", {}),
            "partition": run.part_names[part], "tags": run.tags[i],
            "reference": {"idx": run.image_index[qq["reference"]], "id": qq["reference"]},
            "targets": tinfo, "rank": _i(A["target_rank"][i]), "score": _f(A["target_score"][i]),
            "margin": _f(A["margin"][i]) if "margin" in A else None,
            "best_neg": {"idx": int(A["best_neg_idx"][i]), "score": _f(A["best_neg_score"][i])}
            if A["best_neg_idx"][i] >= 0 else None,
            "reference_rank": _i(A["ref_rank"][i]), "subset_rank": _i(A["subset_rank"][i]),
            "exclude_reference": run.meta["dataset"].get("exclude_reference", False),
            "modality": cat[i] if cat is not None else None, "k": k,
            "top": top, "probes": probes, "additivity": add, "neighbors": neighbors, "foils": foils,
            "group": group, "other_runs": others, "review": reviews.get(run, qid),
            "live": live.status(run),
        }

    # -- images -----------------------------------------------------------------------
    @app.get("/api/run/{rid}/image/{idx}")
    def image(rid: str, idx: int, s: str = "thumb"):
        run = get_run(rid)
        if not 0 <= idx < len(run.images):
            raise HTTPException(404, "no such image")
        data = imaging.resized(run.image_path(idx), s)
        headers = {"Cache-Control": "max-age=86400"}
        if data is None:
            return Response(imaging.placeholder(), media_type="image/jpeg", headers={"X-Missing": "1"})
        return Response(data, media_type="image/jpeg", headers=headers)

    # -- live model features ------------------------------------------------------------
    def live_call(fn, *args, **kw):
        try:
            return fn(*args, **kw)
        except RuntimeError as err:
            return JSONResponse({"error": str(err)}, status_code=409)
        except FileNotFoundError as err:
            return JSONResponse({"error": f"image not found: {err.filename}"}, status_code=409)
        except ImportError as err:
            return JSONResponse({"error": f"{err}; install the model extras: pip install 'cirlens[models]'"},
                                status_code=409)

    @app.post("/api/run/{rid}/whatif")
    def what_if(rid: str, body: dict = Body(...)):
        run = get_run(rid)
        i = get_query(run, str(body.get("qid")))
        text = str(body.get("text", ""))[:1000]
        return live_call(live.what_if, run, i, text, int(body.get("k", 20)))

    @app.post("/api/run/{rid}/explain")
    def explain(rid: str, body: dict = Body(...)):
        run = get_run(rid)
        i = get_query(run, str(body.get("qid")))
        side = body.get("side", "reference")
        method = body.get("method", "gradcam")
        if side not in ("reference", "target") or method not in ("gradcam", "occlusion"):
            raise HTTPException(400, "side must be reference/target and method gradcam/occlusion")
        img = body.get("image_idx")
        return live_call(live.explain, run, i, side, method, int(img) if img is not None else None)

    @app.post("/api/run/{rid}/words")
    def words(rid: str, body: dict = Body(...)):
        run = get_run(rid)
        i = get_query(run, str(body.get("qid")))
        img = body.get("image_idx")
        return live_call(live.words, run, i, int(img) if img is not None else None)

    # -- reviews ---------------------------------------------------------------------------
    @app.post("/api/run/{rid}/review")
    def review(rid: str, body: dict = Body(...)):
        run = get_run(rid)
        qid = str(body.get("qid"))
        get_query(run, qid)
        try:
            return reviews.set(run, qid, str(body.get("label")), str(body.get("note", ""))[:2000])
        except ValueError as err:
            raise HTTPException(400, str(err)) from None

    @app.get("/api/run/{rid}/reviews.jsonl")
    def export_reviews(rid: str):
        run = get_run(rid)
        lines = [json.dumps(e) for e in reviews.for_group(run.group_key)]
        return PlainTextResponse("\n".join(lines) + ("\n" if lines else ""), media_type="application/x-ndjson",
                                 headers={"Content-Disposition": f'attachment; filename="{run.id}-reviews.jsonl"'})

    # -- comparison -------------------------------------------------------------------------
    @app.get("/api/compare")
    def compare(a: str, b: str, k: Optional[int] = None):
        ra, rb = get_run(a), get_run(b)
        if ra.group_key != rb.group_key:
            raise HTTPException(400, f"{a} and {b} rank different queries ({ra.group_key} vs {rb.group_key})")
        k = k or default_k(ra)
        rows_b = np.array([rb.qindex.get(q["id"], -1) for q in ra.queries])
        rank_b = np.where(rows_b >= 0, rb.A["target_rank"][np.maximum(rows_b, 0)], -1)
        ag = stats.agreement(ra.A["target_rank"], rank_b, k)
        ks = ra.meta["dataset"]["ks"]
        sa = {r["tag"]: r for r in stats.slice_table(ra.A, ra.tags, [k], min_n=20)}
        B_aligned = {"target_rank": rank_b}
        sb = {r["tag"]: r for r in stats.slice_table(B_aligned, ra.tags, [k], min_n=20)}
        slice_rows = []
        for tag, r in sa.items():
            if tag in sb:
                va, vb = r[f"R@{k}"], sb[tag][f"R@{k}"]
                slice_rows.append({"tag": tag, "n": r["n"], "a": va, "b": vb,
                                   "delta": _f(vb - va) if va is not None and vb is not None else None})
        slice_rows.sort(key=lambda r: -(abs(r["delta"]) if r["delta"] is not None else 0))
        all_miss = (ra.A["target_rank"] > 0) & ~stats.hits(ra.A["target_rank"], k)
        siblings = [r.ensure() for r in store.siblings(ra)]
        for o in siblings:
            if o.id == ra.id:
                continue
            rows = np.array([o.qindex.get(q["id"], -1) for q in ra.queries])
            orank = np.where(rows >= 0, o.A["target_rank"][np.maximum(rows, 0)], -1)
            all_miss &= ~stats.hits(orank, k)
        mod_a, mod_b = stats.modality_summary(ra.A, k), stats.modality_summary(rb.A, k)
        return {
            "a": {"id": ra.id, "name": ra.meta.get("name"), "metrics": ra.meta.get("metrics", {}),
                  "modality": mod_a, "edits": stats.edit_summary(ra.A, k),
                  "additivity": stats.additivity_summary(ra.A)},
            "b": {"id": rb.id, "name": rb.meta.get("name"), "metrics": rb.meta.get("metrics", {}),
                  "modality": mod_b, "edits": stats.edit_summary(rb.A, k),
                  "additivity": stats.additivity_summary(rb.A)},
            "k": k, "ks": ks, "agreement": ag, "slices": slice_rows[:40],
            "all_miss": int(all_miss.sum()), "n_runs_in_group": len(siblings),
        }

    return app
