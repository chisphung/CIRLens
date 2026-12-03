"""Models loaded on demand by the viewer, for Grad-CAM, occlusion maps, word attributions and live text edits."""
from __future__ import annotations

import base64
import io
import json
import threading
from collections import OrderedDict
from typing import List, Optional

import numpy as np

from ..analysis import explain
from ..registry import get_model, load_plugins
from .store import Run


def _png_data_url(img) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


class LiveModels:
    def __init__(self, plugins: Optional[List[str]] = None, device: Optional[str] = None,
                 allow: bool = True, max_models: int = 1):
        self.plugins = list(plugins or [])
        self.device = device
        self.allow = allow
        self.max_models = max_models
        self._models: "OrderedDict[str, object]" = OrderedDict()
        self._lock = threading.Lock()  # one model computation at a time
        self._gallery_cache: "OrderedDict[tuple, object]" = OrderedDict()

    def status(self, run: Run) -> dict:
        spec = run.meta.get("model", {})
        if not self.allow:
            return {"available": False, "reason": "the viewer was started with --no-models"}
        if spec.get("args") is None:
            return {"available": False, "reason": "this bundle does not record how to load its model"}
        try:
            import torch  # noqa: F401
        except ImportError:
            return {"available": False, "reason": "torch is not installed (pip install 'cirlens[models]')"}
        key = self._key(run)
        return {"available": True, "loaded": key in self._models}

    @staticmethod
    def _key(run: Run) -> str:
        spec = run.meta["model"]
        return json.dumps({"name": spec["name"], "args": spec["args"]}, sort_keys=True)

    def _get(self, run: Run):
        st = self.status(run)
        if not st["available"]:
            raise RuntimeError(st["reason"])
        key = self._key(run)
        if key in self._models:
            self._models.move_to_end(key)
            return self._models[key]
        spec = run.meta["model"]
        load_plugins(self.plugins + list(spec.get("plugins") or []))
        while len(self._models) >= self.max_models:
            _, old = self._models.popitem(last=False)
            del old
            self._gallery_cache.clear()
            try:
                import torch

                torch.cuda.empty_cache()
            except Exception:
                pass
        model = get_model(spec["name"])(**spec["args"], device=self.device)
        self._models[key] = model
        return model

    # -- helpers ---------------------------------------------------------------
    def _pixels(self, model, run: Run, idx: int):
        from PIL import Image

        with Image.open(run.image_path(idx)) as im:
            im.load()
            img = im.copy()
        try:
            x = model.transform(img)
        except Exception:
            x = model.transform(img.convert("RGB"))
        return x[None].to(model.device)

    def _gallery(self, model, run: Run, part: int):
        """Stored gallery embeddings of a partition, on the model's device."""
        import torch

        key = (run.id, part)
        if key not in self._gallery_cache:
            if not run.bundle.has_embeddings:
                raise RuntimeError("this bundle has no stored embeddings (run without --no-embeddings)")
            G = run.bundle.embeddings["gallery"]
            gi = run.gallery[part]
            self._gallery_cache[key] = torch.from_numpy(G[gi].astype(np.float32)).to(model.device)
            while len(self._gallery_cache) > 4:
                self._gallery_cache.popitem(last=False)
        return self._gallery_cache[key]

    # -- endpoints ---------------------------------------------------------------
    def what_if(self, run: Run, i: int, text: str, k: int = 20) -> dict:
        import torch

        q = run.queries[i]
        part = int(run.A["partition"][i])
        with self._lock:
            model = self._get(run)
            ref_idx = run.image_index[q["reference"]]
            qv = explain.query_vector(model, self._pixels(model, run, ref_idx), text)
            G = self._gallery(model, run, part)
            with torch.inference_mode():
                s = G @ qv.to(G.dtype)
                gi = run.gallery[part]
                if run.meta["dataset"].get("exclude_reference"):
                    loc = np.where(gi == ref_idx)[0]
                    if len(loc):
                        s[int(loc[0])] = float("-inf")
                vals, idx = s.topk(min(k, len(gi)))
                top = [{"idx": int(gi[j]), "score": float(v)} for v, j in zip(vals.cpu().numpy(), idx.cpu().numpy())]
                targets = [run.image_index[t] for t in q.get("targets", []) if t in run.image_index]
                best = None
                for t in targets:
                    loc = np.where(gi == t)[0]
                    if not len(loc):
                        continue
                    st = s[int(loc[0])]
                    rank = int((s > st).sum()) + 1
                    if best is None or rank < best["rank"]:
                        best = {"idx": t, "rank": rank, "score": float(st)}
        return {"text": text, "top": top, "target": best}

    def explain(self, run: Run, i: int, side: str, method: str, image_idx: Optional[int] = None) -> dict:
        q = run.queries[i]
        ref_idx = run.image_index[q["reference"]]
        if image_idx is None:
            image_idx = int(run.A["best_target_idx"][i]) if run.A["best_target_idx"][i] >= 0 else int(run.A["topk_idx"][i, 0])
        with self._lock:
            model = self._get(run)
            ref_px = self._pixels(model, run, ref_idx)
            img_px = self._pixels(model, run, image_idx)
            g = explain.gallery_vector(model, img_px)
            qv = explain.query_vector(model, ref_px, q["text"])
            used = method
            note = ""
            if method == "gradcam":
                try:
                    if side == "reference":
                        heat, score = explain.gradcam(model, "reference", ref_px, text=q["text"], other=g)
                    else:
                        heat, score = explain.gradcam(model, "target", img_px, other=qv)
                except NotImplementedError:
                    used, note = "occlusion", "this model has no Grad-CAM layer, so an occlusion map is shown"
            if used == "occlusion":
                if side == "reference":
                    heat, score = explain.occlusion_reference(model, ref_px, q["text"], g)
                else:
                    heat, score = explain.occlusion_target(model, img_px, qv)
            view = explain.input_view(model, ref_px if side == "reference" else img_px)
            over, top = explain.overlay(view, heat)
        return {"side": side, "method": used, "note": note, "image_idx": image_idx,
                "score": score, "scale": top, "view": _png_data_url(view), "overlay": _png_data_url(over)}

    def words(self, run: Run, i: int, image_idx: Optional[int] = None) -> dict:
        q = run.queries[i]
        ref_idx = run.image_index[q["reference"]]
        if image_idx is None:
            image_idx = int(run.A["best_target_idx"][i]) if run.A["best_target_idx"][i] >= 0 else int(run.A["topk_idx"][i, 0])
        with self._lock:
            model = self._get(run)
            g = explain.gallery_vector(model, self._pixels(model, run, image_idx))
            words = explain.word_attribution(model, self._pixels(model, run, ref_idx), q["text"], g)
        return {"image_idx": image_idx, "words": words}
